"""Experiment orchestration: features -> model -> CV -> calibrated OOF scores.

One protocol for every experiment, so that the ablation table is honest:

    for each seed:
        for each outer fold (train, test):
            (fit_idx, cal_idx) = stratified 80/20 split of train
            model.fit(fit_idx)
            T = fit_temperature(model.decision(cal_idx), y[cal_idx])
            oof[test] = sigmoid(model.decision(test) / T)
        metrics = all metrics on the concatenated oof vector

Consequences that must be stated in the report:
  * every model is trained on 80% of an 80% split -> absolute numbers are lower
    than a "fit on 100% and report on a separate test set" setup.  The ranking
    between models is what we claim, not the absolute value.
  * AUROC/AUPRC are rank-based and therefore unaffected by T; ECE/Brier/accuracy
    are reported both raw and calibrated.
  * folds are FIXED across seeds (cv.seed); varying the model seed varies init
    and batch order only.  So the seed std measures optimiser noise, not
    data-split noise - a distinction that changes how you read the table.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .calibration import fit_temperature
from .cv import inner_split
from .encoding import kmer_features, one_hot_encode
from .metrics import roc_auc, sigmoid, summary_metrics
from .models import Conv1dClassifier, LinearScorer

__all__ = ["ExperimentSpec", "FeatureBundle", "build_features", "run_cross_validation"]


@dataclass
class ExperimentSpec:
    id: str
    feature: str  # "kmer" | "onehot"
    model: str  # "ridge" | "logistic" | "cnn"
    k: int = 4
    kmer_mode: str = "freq"
    pool: str = "max"
    use_mask: bool = True
    alpha: float = 1.0
    C: float = 1.0
    epochs: int = 12
    lr: float = 0.01
    l2: float = 1e-4
    batch_size: int = 96
    filters: int = 16
    kernel: int = 9
    hidden: int = 16
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    shuffle_labels: bool = False
    note: str = ""

    def describe(self) -> dict:
        return {
            "id": self.id,
            "feature": self.feature,
            "model": self.model,
            "k": self.k if self.feature == "kmer" else None,
            "kmer_mode": self.kmer_mode if self.feature == "kmer" else None,
            "pool": self.pool if self.model == "cnn" else None,
            "use_mask": self.use_mask if self.model == "cnn" else None,
            "alpha": self.alpha if self.model == "ridge" else None,
            "C": self.C if self.model == "logistic" else None,
            "filters": self.filters if self.model == "cnn" else None,
            "kernel": self.kernel if self.model == "cnn" else None,
            "hidden": self.hidden if self.model == "cnn" else None,
            "epochs": self.epochs if self.model == "cnn" else None,
            "lr": self.lr if self.model == "cnn" else None,
            "l2": self.l2 if self.model == "cnn" else None,
            "seeds": list(self.seeds),
            "shuffle_labels": self.shuffle_labels,
            "note": self.note,
        }


class FeatureBundle:
    """Lazily built, cached feature matrices for one dataset."""

    def __init__(self, sequences: list[str]):
        self.sequences = list(sequences)
        self._kmer: dict[tuple[int, str], np.ndarray] = {}
        self._onehot: tuple[np.ndarray, np.ndarray] | None = None

    def kmer(self, k: int, mode: str) -> np.ndarray:
        key = (k, mode)
        if key not in self._kmer:
            X, _vocab = kmer_features(self.sequences, k=k, mode=mode)
            self._kmer[key] = X
        return self._kmer[key]

    def onehot(self) -> tuple[np.ndarray, np.ndarray]:
        if self._onehot is None:
            self._onehot = one_hot_encode(self.sequences)
        return self._onehot

    @property
    def n_features(self) -> dict:
        return {"kmer_dims": {f"{k}-mer/{m}": int(v.shape[1]) for (k, m), v in self._kmer.items()}}


def build_features(sequences: list[str]) -> FeatureBundle:
    return FeatureBundle(sequences)


def _make_model(spec: ExperimentSpec, seed: int):
    if spec.model == "cnn":
        return Conv1dClassifier(
            in_ch=5,
            n_filters=spec.filters,
            kernel=spec.kernel,
            hidden=spec.hidden,
            pool=spec.pool,
            use_mask=spec.use_mask,
            lr=spec.lr,
            l2=spec.l2,
            epochs=spec.epochs,
            batch_size=spec.batch_size,
            seed=seed,
        )
    return LinearScorer(kind=spec.model, alpha=spec.alpha, C=spec.C, seed=seed)


def _fit_predict(spec: ExperimentSpec, bundle: FeatureBundle, y: np.ndarray,
                 fit_idx: np.ndarray, cal_idx: np.ndarray, test_idx: np.ndarray, seed: int):
    """Fit on fit_idx, calibrate on cal_idx, score test_idx.  Returns (prob, T)."""
    if spec.feature == "kmer":
        X = bundle.kmer(spec.k, spec.kmer_mode)
        model = _make_model(spec, seed)
        model.fit(X[fit_idx], y[fit_idx])
        T = fit_temperature(model.decision_function(X[cal_idx]), y[cal_idx])
        score = model.decision_function(X[test_idx])
    else:
        X, mask = bundle.onehot()
        model = _make_model(spec, seed)
        model.fit(X[fit_idx], mask[fit_idx], y[fit_idx])
        T = fit_temperature(model.decision_function(X[cal_idx], mask[cal_idx]), y[cal_idx])
        score = model.decision_function(X[test_idx], mask[test_idx])
    score = np.asarray(score, dtype=np.float64)
    return sigmoid(score), sigmoid(score / T), T


def run_cross_validation(
    spec: ExperimentSpec,
    bundle: FeatureBundle,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    cv_seed: int = 0,
) -> dict:
    """Returns per-seed metrics + OOF predictions for the first seed."""
    y = np.asarray(y).ravel().astype(int)
    per_seed = []
    first_oof = None
    started = time.perf_counter()
    for seed in spec.seeds:
        yy = y
        if spec.shuffle_labels:
            yy = np.random.default_rng(1000 + seed).permutation(y)
        cal = np.full(y.size, np.nan)
        raw = np.full(y.size, np.nan)
        temps = []
        for fold_i, (train_idx, test_idx) in enumerate(folds):
            # inner split seed depends on the FOLD, not on the model seed: the
            # 80/20 data split is identical for every seed, so a deterministic
            # model returns bit-identical numbers across seeds (std exactly 0)
            # and any spread we see belongs to the model, not to the data.
            fit_idx, cal_idx = inner_split(yy[train_idx], frac=0.2, seed=cv_seed * 101 + fold_i)
            p_raw, p_cal, T = _fit_predict(
                spec, bundle, yy, train_idx[fit_idx], train_idx[cal_idx], test_idx, seed
            )
            cal[test_idx] = p_cal
            raw[test_idx] = p_raw
            temps.append(T)
        if np.isnan(cal).any() or np.isnan(raw).any():
            raise RuntimeError("OOF vector has unfilled entries - fold coverage bug")
        m_cal = summary_metrics(yy, cal)
        m_raw = summary_metrics(yy, raw)
        per_seed.append(
            {
                "seed": int(seed),
                "auroc": m_cal["auroc"],
                "auprc": m_cal["auprc"],
                "accuracy": m_cal["accuracy"],
                "brier": m_cal["brier"],
                "log_loss": m_cal["log_loss"],
                "ece": m_cal["ece"],
                "ece_raw": m_raw["ece"],
                "brier_raw": m_raw["brier"],
                "log_loss_raw": m_raw["log_loss"],
                "mean_temperature": float(np.mean(temps)),
                "temperature_spread": float(np.std(temps)),
            }
        )
        if first_oof is None:
            first_oof = cal
    elapsed = time.perf_counter() - started
    return {
        "spec": spec.describe(),
        "n_seeds": len(spec.seeds),
        "seconds": round(elapsed, 2),
        "per_seed": per_seed,
        "agg": _aggregate(per_seed),
        "oof": first_oof,
    }


AGG_KEYS = (
    "auroc",
    "auprc",
    "accuracy",
    "brier",
    "log_loss",
    "ece",
    "ece_raw",
    "brier_raw",
    "log_loss_raw",
    "mean_temperature",
)


def _aggregate(per_seed: list[dict]) -> dict:
    out = {}
    for key in AGG_KEYS:
        vals = np.array([r[key] for r in per_seed], dtype=float)
        out[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "values": [float(v) for v in vals],
        }
    return out
