"""Temperature scaling, fitted on a held-out slice of the training fold.

Why this exists: a Ridge regression trained on 0/1 targets outputs a number in
[0,1] that looks like a probability but is not calibrated (it is squeezed
towards the base rate).  A logistic regression is calibrated *on its training
distribution* only; after k-fold refits the scores drift.  Since we report ECE,
we must be explicit about which probability we are scoring.

Protocol (no leakage):
  outer-train fold  -> split 80/20 (stratified)
    80%  fit the model
    20%  fit the single temperature parameter T
  outer-test fold   -> score with the model, divide the logit by T, sigmoid

Only one parameter is fitted on the calibration slice, which is why it works
with a 200-sample dataset; anything richer (isotonic, Platt with slope+offset)
needs more data and we say so in docs/03.
"""
from __future__ import annotations

import numpy as np

from .metrics import log_loss, sigmoid

__all__ = ["fit_temperature", "temperature_probs", "DEFAULT_GRID"]


DEFAULT_GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), 49))


def temperature_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    return sigmoid(np.asarray(logits, dtype=np.float64) / float(temperature))


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None) -> float:
    """Grid-search the scalar T minimising NLL.  Deterministic, no scipy."""
    grid = DEFAULT_GRID if grid is None else grid
    logits = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(y).ravel().astype(int)
    best_t, best_loss = 1.0, np.inf
    for t in grid:
        loss = log_loss(y, temperature_probs(logits, t))
        if loss < best_loss - 1e-12:
            best_t, best_loss = float(t), loss
    return best_t
