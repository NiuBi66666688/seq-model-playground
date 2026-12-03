"""Compare two metrics.json files produced by sequencelab.train.

    python tools/compare_runs.py reports_a/metrics.json reports_b/metrics.json

Prints, for every experiment: the per-seed AUROC of both runs, the maximum
absolute difference, and whether the reproducibility digest matches.  The
project claim is "two runs differ by <1%"; this script is how that claim is
checked instead of asserted.
"""
from __future__ import annotations

import json
import sys


def flatten(payload: dict) -> dict:
    out = {}
    for block in ("main", "real"):
        b = payload.get(block) or {}
        for exp in b.get("experiments") or []:
            eid = exp["spec"]["id"]
            out[f"{block}/{eid}/auroc"] = exp["agg"]["auroc"]["mean"]
            out[f"{block}/{eid}/auprc"] = exp["agg"]["auprc"]["mean"]
            out[f"{block}/{eid}/ece"] = exp["agg"]["ece"]["mean"]
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    a = json.load(open(argv[1], encoding="utf-8"))
    b = json.load(open(argv[2], encoding="utf-8"))
    fa, fb = flatten(a), flatten(b)
    keys = sorted(set(fa) & set(fb))
    worst = 0.0
    print("%-46s %10s %10s %12s" % ("metric", "run A", "run B", "abs diff"))
    for k in keys:
        d = abs(fa[k] - fb[k])
        worst = max(worst, d)
        print("%-46s %10.6f %10.6f %12.2e" % (k, fa[k], fb[k], d))
    missing = sorted(set(fa) ^ set(fb))
    if missing:
        print("metric keys present in only one run: %s" % missing)
    da = a["reproducibility"]["digest"]
    db = b["reproducibility"]["digest"]
    print("")
    print("digest A: %s" % da)
    print("digest B: %s" % db)
    print("digest identical: %s" % (da == db))
    print("max abs difference over %d metrics: %.3e" % (len(keys), worst))
    ok = (da == db) and worst == 0.0
    print("RESULT: %s" % ("IDENTICAL" if ok else "DIFFERENT"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
