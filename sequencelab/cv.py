"""Stratified k-fold splitting and the anti-leakage rules this project enforces.

The only two ways a CV number lies to you in a project like this:
  1. the same sequence (or its near-duplicate) appears in train and test;
  2. a preprocessing step (standardisation, k-mer vocabulary, temperature) is
     fitted on the full dataset before splitting.

We cannot fix (1) properly without clustering near-duplicates, which is a real
limitation documented in docs/03. What we CAN guarantee mechanically:
  * every sample is in exactly one test fold, and train/test are disjoint;
  * the standardiser, the label encoder and the temperature are fitted inside
    the fold, on training data only;
  * test_stratified_folds_partition and test_scaler_fit_on_train_only enforce it.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "stratified_folds",
    "fit_standardiser",
    "apply_standardiser",
    "inner_split",
]


def stratified_folds(y, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified k-fold.  Returns [(train_idx, test_idx), ...].

    Implementation: shuffle each class separately, deal its indices round-robin
    into n_splits buckets, then fold k is (everything not in bucket k, bucket k).
    This keeps the class ratio constant to within one sample per fold.
    """
    y = np.asarray(y).ravel().astype(int)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for pos, sample_idx in enumerate(idx):
            buckets[pos % n_splits].append(int(sample_idx))
    folds = []
    all_idx = np.arange(y.size)
    for k in range(n_splits):
        test = np.array(sorted(buckets[k]), dtype=int)
        if test.size == 0:
            raise ValueError("empty test fold; n_splits too large for the data")
        mask = np.ones(y.size, dtype=bool)
        mask[test] = False
        folds.append((all_idx[mask], test))
    return folds


def fit_standardiser(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column mean/std from TRAINING data only."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0  # constant column: do not divide by zero
    return mean, std


def apply_standardiser(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) - mean) / std


def inner_split(y, frac: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Stratified single split of the training fold, used for calibration only."""
    y = np.asarray(y).ravel().astype(int)
    rng = np.random.default_rng(seed)
    hold = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_hold = max(1, int(round(idx.size * frac)))
        hold.append(idx[:n_hold])
    hold_idx = np.sort(np.concatenate(hold))
    mask = np.ones(y.size, dtype=bool)
    mask[hold_idx] = False
    return np.flatnonzero(mask), hold_idx
