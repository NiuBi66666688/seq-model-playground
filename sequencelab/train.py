"""Entry point: python -m sequencelab.train --config configs/demo.yaml

Runs the full loop on (a) the synthetic promoter-grammar dataset and (b) a tiny
real splice-junction sample, then writes reports/metrics.json and
reports/report.md.  Every number in the report comes from this run; nothing in
the markdown is typed by hand.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

from . import __version__
from .config import load_config
from .cv import stratified_folds
from .experiments import ExperimentSpec, FeatureBundle, run_cross_validation
from .metrics import bootstrap_ci, paired_bootstrap_delta, roc_auc
from .parsers import read_csv_records
from .report import render_report
from .synth import SynthConfig, annotate, generate_synthetic

#: anything that legitimately changes between two runs is excluded from the
#: reproducibility digest; everything else must match bit for bit.
TIMING_KEYS = {"seconds", "wall_seconds", "total_seconds", "generated_utc", "per_experiment_seconds"}


# --------------------------------------------------------------------- specs
def build_specs(raw: list[dict]) -> list[ExperimentSpec]:
    specs = []
    for item in raw:
        item = dict(item)
        item.pop("note_", None)
        specs.append(ExperimentSpec(**item))
    return specs


def _pick(specs: list[ExperimentSpec], only: list[str] | None) -> list[ExperimentSpec]:
    if not only:
        return specs
    wanted = {s.strip() for s in only if s.strip()}
    keep = [s for s in specs if s.id in wanted]
    missing = wanted - {s.id for s in keep}
    if missing:
        raise SystemExit("unknown experiment id(s): %s" % sorted(missing))
    return keep


# ------------------------------------------------------------------ datasets
def load_synthetic(cfg: dict) -> tuple[list, dict]:
    sc = SynthConfig(**cfg["synthetic"])
    records = generate_synthetic(sc)
    lengths = np.array([len(r.seq) for r in records])
    info = {
        "synthetic": True,
        "generator": "sequencelab.synth.v1",
        "config": sc.describe(),
        "n": len(records),
        "n_pos": int(sum(r.label for r in records)),
        "len_min": int(lengths.min()),
        "len_max": int(lengths.max()),
        "len_mean": round(float(lengths.mean()), 2),
        "note": "实验室构造数据，不可与任何真实基准比较",
    }
    return records, info


def load_real(cfg: dict, root: str) -> tuple[list, dict] | tuple[None, None]:
    rc = cfg.get("real") or {}
    path = rc.get("path")
    if not path:
        return None, None
    full = path if os.path.isabs(path) else os.path.join(root, path)
    if not os.path.exists(full):
        print("[warn] real sample %s not found, skipping real-data section" % path)
        return None, None
    records = read_csv_records(full)
    lengths = np.array([len(r.seq) for r in records])
    info = {
        "synthetic": False,
        "path": path,
        "n": len(records),
        "n_pos": int(sum(int(r.label or 0) for r in records)),
        "len_min": int(lengths.min()),
        "len_max": int(lengths.max()),
        "len_mean": round(float(lengths.mean()), 2),
        "source": "UCI ML Repository #69 'Molecular Biology (Splice-junction Gene Sequences)'; "
                  "original sequences from GenBank 64.1 (primate). 200-record subset.",
        "note": "真实但极小（n=200），只用于验证解析器与端到端流程，不构成基准结论",
    }
    return records, info


# ------------------------------------------------------------------- running
def run_block(specs, records, y, folds, cv_seed) -> list[dict]:
    bundle = FeatureBundle([r.seq for r in records])
    # build every feature matrix up front so the first experiment is not charged
    # for work shared by all of them
    for spec in specs:
        if spec.feature == "kmer":
            bundle.kmer(spec.k, spec.kmer_mode)
        else:
            bundle.onehot()
    out = []
    for spec in specs:
        t0 = time.perf_counter()
        res = run_cross_validation(spec, bundle, y, folds, cv_seed=cv_seed)
        res["wall_seconds"] = round(time.perf_counter() - t0, 2)
        a = res["agg"]["auroc"]
        print(
            "  %-24s AUROC %.4f +- %.4f  AUPRC %.4f  ECE %.4f->%.4f  [%ss]"
            % (
                spec.id,
                a["mean"],
                a["std"],
                res["agg"]["auprc"]["mean"],
                res["agg"]["ece_raw"]["mean"],
                res["agg"]["ece"]["mean"],
                res["wall_seconds"],
            )
        )
        out.append(res)
    return out


def failure_cases(records, y, oof, k: int = 3) -> dict:
    """High-confidence mistakes with a motif-level explanation."""
    y = np.asarray(y).ravel().astype(int)
    oof = np.asarray(oof, dtype=float)
    fp_idx = np.where(y == 0)[0]
    fn_idx = np.where(y == 1)[0]
    fp_order = fp_idx[np.argsort(-oof[fp_idx])][:k]
    fn_order = fn_idx[np.argsort(oof[fn_idx])][:k]

    def pack(idx, kind):
        rows = []
        for i in idx:
            rec = records[int(i)]
            rows.append(
                {
                    "seq_id": rec.seq_id,
                    "kind": kind,
                    "prob": round(float(oof[int(i)]), 4),
                    "true_label": int(y[int(i)]),
                    "len": len(rec.seq),
                    "seq_head": rec.seq[:60],
                    "annotation": annotate(rec.seq),
                }
            )
        return rows

    return {"false_positive": pack(fp_order, "FP"), "false_negative": pack(fn_order, "FN")}


def strip_timing(obj):
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def digest_of(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def environment() -> dict:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sequencelab": __version__,
    }
    for mod in ("sklearn", "pandas", "yaml"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            env[mod] = None
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SequenceLab: train + evaluate + ablate")
    ap.add_argument("--config", required=True, help="path to a YAML config")
    ap.add_argument("--out-dir", default=None, help="override config out_dir")
    ap.add_argument("--only", default=None, help="comma separated experiment ids")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    cfg_path = os.path.abspath(args.config)
    root = os.path.dirname(os.path.dirname(cfg_path))  # <project>/configs/x.yaml -> <project>
    cfg = load_config(cfg_path)
    out_dir = args.out_dir or cfg.get("out_dir", "reports")
    out_dir = out_dir if os.path.isabs(out_dir) else os.path.join(root, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    only = args.only.split(",") if args.only else None
    specs = _pick(build_specs(cfg["experiments"]), only)

    print("[data] synthetic promoter-grammar set (SYNTHETIC)")
    records, syn_info = load_synthetic(cfg)
    y = np.array([int(r.label) for r in records], dtype=int)
    cv_seed = int(cfg.get("cv", {}).get("seed", 0))
    n_folds = int(cfg.get("cv", {}).get("n_folds", 5))
    folds = stratified_folds(y, n_splits=n_folds, seed=cv_seed)
    print("       n=%d pos=%d folds=%d (seed %d)" % (y.size, y.sum(), n_folds, cv_seed))

    print("[run] synthetic experiments")
    main_results = run_block(specs, records, y, folds, cv_seed)

    best = max(main_results, key=lambda r: r["agg"]["auroc"]["mean"])
    best_oof = best["oof"]

    # paired comparison against the reference model, same resampled indices
    ref_id = cfg.get("reference_experiment")
    paired = {}
    ref_res = next((r for r in main_results if r["spec"]["id"] == ref_id), None)
    if ref_res is not None:
        for r in main_results:
            if r["spec"]["id"] == ref_id:
                continue
            paired[r["spec"]["id"]] = paired_bootstrap_delta(y, r["oof"], ref_res["oof"], seed=11)
            print("  [paired] %-24s dAUROC %+.4f  95%% CI [%+.4f, %+.4f]"
                  % (r["spec"]["id"], paired[r["spec"]["id"]]["delta"],
                     paired[r["spec"]["id"]]["lo"], paired[r["spec"]["id"]]["hi"]))

    contrasts = []
    for pair in cfg.get("contrast_pairs") or []:
        a_id, b_id = pair[0], pair[1]
        ra = next((r for r in main_results if r["spec"]["id"] == a_id), None)
        rb = next((r for r in main_results if r["spec"]["id"] == b_id), None)
        if ra is None or rb is None:
            continue
        c = paired_bootstrap_delta(y, ra["oof"], rb["oof"], seed=11)
        c.update({"a": a_id, "b": b_id})
        contrasts.append(c)
        print("  [contrast] %-22s - %-22s dAUROC %+.4f  95%% CI [%+.4f, %+.4f]"
              % (a_id, b_id, c["delta"], c["lo"], c["hi"]))

    fail = failure_cases(records, y, best_oof)
    best_ci = bootstrap_ci(y, best_oof, metric=roc_auc, n_boot=1000, seed=0)
    del best_oof

    real_results = None
    real_info = None
    real_ci = None
    records_real, real_info = load_real(cfg, root)
    if records_real is not None:
        real_specs = _pick(specs, (cfg.get("real") or {}).get("experiments"))
        y_real = np.array([int(r.label or 0) for r in records_real], dtype=int)
        real_folds = stratified_folds(y_real, n_splits=n_folds, seed=cv_seed)
        print("[run] real splice-junction sample (n=%d)" % y_real.size)
        real_results = run_block(real_specs, records_real, y_real, real_folds, cv_seed)
        best_real = max(real_results, key=lambda r: r["agg"]["auroc"]["mean"])
        real_ci = bootstrap_ci(y_real, best_real["oof"], metric=roc_auc, n_boot=1000, seed=0)
        for r in real_results:
            r.pop("oof", None)
    for r in main_results:
        r.pop("oof", None)

    payload = {
        "schema_version": "1.0",
        "project": "B1-sequencelab",
        "sequencelab_version": __version__,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": "python -m sequencelab.train --config configs/%s" % os.path.basename(cfg_path),
        "environment": environment(),
        "config": cfg,
        "datasets": {"synthetic": syn_info, "real": real_info},
        "protocol": {
            "n_folds": n_folds,
            "cv_seed": cv_seed,
            "inner_calibration_fraction": 0.2,
            "model_fit_fraction_of_train_fold": 0.8,
            "note": "每个外层折内再切 80/20：80% 训练模型，20% 只拟合温度 T。"
                    "AUROC/AUPRC 与 T 无关；ECE/Brier/Acc 同时给原始与校准后两列。",
            "folds_fixed_across_seeds": True,
        },
        "main": {
            "experiments": main_results,
            "best_by_auroc": best["spec"]["id"],
            "best_auroc_ci": best_ci,
            "reference": ref_id,
            "paired_delta_vs_reference": paired,
            "contrasts": contrasts,
        },
        "real": {"experiments": real_results, "best_auroc_ci": real_ci} if real_results else None,
        "failure_cases": {"experiment": best["spec"]["id"], "cases": fail},
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    payload["reproducibility"] = {"digest": digest_of(strip_timing(payload))}

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    md = render_report(payload)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    print("[done] %ss -> %s" % (payload["total_seconds"], out_dir))
    print("       best=%s AUROC=%.4f  95%% CI=[%.4f, %.4f]"
          % (best["spec"]["id"], best["agg"]["auroc"]["mean"], best_ci["lo"], best_ci["hi"]))
    print("       digest=%s" % payload["reproducibility"]["digest"][:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
