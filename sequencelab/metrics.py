"""Ranking / probability metrics written by hand.

sklearn.metrics exists and is battle-tested, so why re-implement AUROC and
average precision?  Because (a) they are 15 lines each once you know they are
just Mann-Whitney U and a step-wise integral, (b) the project must keep working
if sklearn is not installed, and (c) test_metrics.py asserts our numbers equal
sklearn's to 1e-9 on random data - which is the only honest way to claim "I
implemented it correctly".

Conventions
-----------
* y in {0,1}, score = higher means "more likely positive".
* ECE is computed on probabilities with equal-width bins by default; the
  quantile variant is exposed because equal-width bins are empty when the model
  is confident, which silently halves the effective sample size.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "sigmoid",
    "logit",
    "roc_auc",
    "average_precision",
    "accuracy_at",
    "brier_score",
    "log_loss",
    "ece",
    "reliability_curve",
    "bootstrap_ci",
    "paired_bootstrap_delta",
    "summary_metrics",
]

_EPS = 1e-7


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, 1-based, ties share the mean rank (Mann-Whitney form).

    Vectorised on purpose: this runs 1000 times per bootstrap CI and a Python
    loop over 1200 elements was measurably the slowest part of the pipeline.
    """
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    new_group = np.r_[True, xs[1:] != xs[:-1]]
    group_id = np.cumsum(new_group) - 1                 # dense rank of each run
    counts = np.bincount(group_id)
    bounds = np.concatenate(([0], np.cumsum(counts)))   # 0-based run boundaries
    avg_rank = (bounds[:-1] + bounds[1:] + 1) / 2.0     # mean 1-based rank
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = avg_rank[group_id]
    return ranks


def roc_auc(y, score) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic."""
    y = np.asarray(y).ravel().astype(int)
    score = np.asarray(score, dtype=np.float64).ravel()
    if y.size != score.size:
        raise ValueError("y and score length mismatch")
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC undefined with a single class")
    ranks = _rankdata(score)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y, score) -> float:
    """Average precision = area under the precision-recall curve (step-wise).

    Implemented the way sklearn's precision_recall_curve does it: thresholds are
    the distinct score values, precision is made monotone-non-increasing by a
    reverse cumulative maximum, then AP = sum over thresholds of
    (dRecall * precision_at_previous_threshold).
    """
    y = np.asarray(y).ravel().astype(int)
    score = np.asarray(score, dtype=np.float64).ravel()
    if y.sum() == 0:
        raise ValueError("AP undefined with no positives")
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    s = score[order]
    distinct = np.where(np.diff(s))[0]
    threshold_idxs = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y)[threshold_idxs].astype(np.float64)
    fps = 1.0 + threshold_idxs - tps
    precision = tps / np.maximum(tps + fps, 1e-12)
    recall = tps / tps[-1]
    # NOTE: no cumulative-max "fix-up" here - sklearn's precision_recall_curve
    # does not apply one, and doing it anyway inflates AP (that bug is exactly
    # what test_average_precision_matches_sklearn caught).
    precision = np.r_[precision[::-1], 1.0]
    recall = np.r_[recall[::-1], 0.0]
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def accuracy_at(y, prob, threshold: float = 0.5) -> float:
    y = np.asarray(y).ravel().astype(int)
    pred = (np.asarray(prob, dtype=np.float64).ravel() >= threshold).astype(int)
    return float((pred == y).mean())


def brier_score(y, prob) -> float:
    y = np.asarray(y).ravel().astype(np.float64)
    p = np.asarray(prob, dtype=np.float64).ravel()
    return float(np.mean((p - y) ** 2))


def log_loss(y, prob) -> float:
    y = np.asarray(y).ravel().astype(np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64).ravel(), _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _bin_edges(prob: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(prob, qs))
        if edges.size < 2:  # degenerate: all probabilities identical
            return np.array([0.0, 1.0])
        edges[0], edges[-1] = 0.0, 1.0
        return edges
    raise ValueError("unknown binning strategy %r" % (strategy,))


def reliability_curve(y, prob, n_bins: int = 10, strategy: str = "uniform"):
    """Per-bin (mean_confidence, mean_accuracy, count) for the report table."""
    y = np.asarray(y).ravel().astype(float)
    p = np.asarray(prob, dtype=np.float64).ravel()
    edges = _bin_edges(p, n_bins, strategy)
    rows = []
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        sel = (p >= lo) & (p < hi) if b < len(edges) - 2 else (p >= lo) & (p <= hi)
        if not np.any(sel):
            continue
        rows.append(
            {
                "bin": b,
                "lo": float(lo),
                "hi": float(hi),
                "n": int(sel.sum()),
                "confidence": float(p[sel].mean()),
                "accuracy": float(y[sel].mean()),
            }
        )
    return rows


def ece(y, prob, n_bins: int = 10, strategy: str = "uniform") -> float:
    """Expected Calibration Error: weighted |accuracy - confidence| per bin."""
    y = np.asarray(y).ravel().astype(float)
    p = np.asarray(prob, dtype=np.float64).ravel()
    rows = reliability_curve(y, p, n_bins=n_bins, strategy=strategy)
    if not rows:
        return float("nan")
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] / total * abs(r["accuracy"] - r["confidence"]) for r in rows))


def bootstrap_ci(y, prob, metric=roc_auc, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI.  Resamples indices, so it needs both classes."""
    y = np.asarray(y).ravel().astype(int)
    p = np.asarray(prob, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        yy = y[idx]
        if yy.min() == yy.max():
            continue  # degenerate resample, skip rather than return nan
        vals.append(metric(yy, p[idx]))
    if not vals:
        return {"lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    vals = np.asarray(vals)
    return {
        "lo": float(np.quantile(vals, alpha / 2)),
        "hi": float(np.quantile(vals, 1 - alpha / 2)),
        "n_boot": int(vals.size),
    }


def paired_bootstrap_delta(y, prob_a, prob_b, metric=roc_auc, n_boot: int = 1000,
                           seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap CI of metric(a) - metric(b) using the SAME resampled indices.

    Pairing matters: two models scored on the same 900 sequences are correlated,
    so an unpaired CI would be far too wide.  This is the difference between
    "0.09 +- 0.05" and "0.09 +- 0.02".
    """
    y = np.asarray(y).ravel().astype(int)
    pa = np.asarray(prob_a, dtype=np.float64).ravel()
    pb = np.asarray(prob_b, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        deltas.append(metric(yy, pa[idx]) - metric(yy, pb[idx]))
    if not deltas:
        return {"delta": float(metric(y, pa) - metric(y, pb)), "lo": float("nan"),
                "hi": float("nan"), "n_boot": 0}
    d = np.asarray(deltas)
    return {
        "delta": float(metric(y, pa) - metric(y, pb)),
        "lo": float(np.quantile(d, alpha / 2)),
        "hi": float(np.quantile(d, 1 - alpha / 2)),
        "n_boot": int(d.size),
    }


def summary_metrics(y, prob, n_bins: int = 10) -> dict:
    """One dict per (experiment, seed, split) - the unit stored in metrics.json."""
    y = np.asarray(y).ravel().astype(int)
    p = np.asarray(prob, dtype=np.float64).ravel()
    return {
        "n": int(y.size),
        "n_pos": int(y.sum()),
        "auroc": roc_auc(y, p),
        "auprc": average_precision(y, p),
        "accuracy": accuracy_at(y, p),
        "brier": brier_score(y, p),
        "log_loss": log_loss(y, p),
        "ece": ece(y, p, n_bins=n_bins),
        "prevalence": float(y.mean()),
    }
