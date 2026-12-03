"""Ridge / Logistic baselines via scikit-learn.

scikit-learn is used here for exactly one thing: fitting a linear model.  It is
not used for metrics, CV splitting, calibration or the CNN - those are written
by hand so that the numbers cannot hide behind a library call.

Both wrappers expose the same interface as the CNN:

    fit(X, y)
    decision_function(X) -> real-valued score in logit space

Ridge is trained on the 0/1 target, so its output is an estimate of P(y=1) in
[0, 1]; to put it in the same "logit space" as Logistic/CNN we take
logit(clip(score)).  That matters for the calibration table: it makes the
temperature comparison apples-to-apples instead of comparing a squashed
regression output with a real logit.
"""
from __future__ import annotations

import numpy as np

from ..metrics import logit
from ..cv import apply_standardiser, fit_standardiser

try:  # imported at module level so the cost is paid once, not inside a timed fold
    from sklearn.linear_model import LogisticRegression, Ridge
except ImportError as exc:  # pragma: no cover - sklearn is in requirements.txt
    raise ImportError("scikit-learn is required for the linear baselines") from exc

__all__ = ["LinearScorer"]


class LinearScorer:
    def __init__(self, kind: str = "logistic", alpha: float = 1.0, C: float = 1.0, seed: int = 0):
        if kind not in ("ridge", "logistic"):
            raise ValueError("kind must be 'ridge' or 'logistic'")
        self.kind = kind
        self.alpha = alpha
        self.C = C
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearScorer":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).ravel().astype(int)
        # standardiser is fitted HERE, on the array it is given; the caller only
        # ever passes training rows (see cv.py and tests/test_cv.py).
        self.mean_, self.std_ = fit_standardiser(X)
        Z = apply_standardiser(X, self.mean_, self.std_)
        if self.kind == "ridge":
            self.model_ = Ridge(alpha=self.alpha, random_state=self.seed)
            self.model_.fit(Z, y.astype(np.float64))
        else:
            self.model_ = LogisticRegression(
                C=self.C,
                max_iter=2000,
                solver="lbfgs",
                random_state=self.seed,
            )
            self.model_.fit(Z, y)
        return self

    def _raw(self, X: np.ndarray) -> np.ndarray:
        Z = apply_standardiser(np.asarray(X, dtype=np.float64), self.mean_, self.std_)
        if self.kind == "ridge":
            return np.asarray(self.model_.predict(Z), dtype=np.float64)
        return np.asarray(self.model_.decision_function(Z), dtype=np.float64)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        raw = self._raw(X)
        if self.kind == "ridge":
            return logit(raw)  # raw is an estimate of P(y=1)
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.decision_function(X)
        return 1.0 / (1.0 + np.exp(-z))
