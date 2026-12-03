"""A 1-D CNN written from scratch in numpy: forward AND backward by hand.

Architecture (deliberately small, ~1k parameters):

    one-hot (N, L, 5)
      -> Conv1d(5 -> F filters, width k, valid padding)     [im2col matmul]
      -> ReLU
      -> masked global pool (max or mean) over positions     [mask kills padding]
      -> Linear(F -> H) -> ReLU
      -> Linear(H -> 1)                                      [logit]

Why from scratch instead of PyTorch, when torch 2.12+cpu is installed here?
  1. The interview question is "explain backprop through a conv/pool layer".
     Writing it once is the only way to answer it without hand-waving.
  2. It removes a 2 GB dependency from a portfolio project that must run
     offline on any laptop.
  3. It is 200 lines. A torch version of the identical model is given in
     docs/02_设计.md for the reader who wants the GPU path.

The gradient is verified against central finite differences in
tests/test_cnn.py (float64, max abs error asserted < 1e-6), so "by hand" does
not mean "unchecked".
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import as_strided

__all__ = ["Conv1dClassifier", "im2col"]


def im2col(X: np.ndarray, kernel: int) -> np.ndarray:
    """(B, L, C) -> (B*(L-k+1), C*k), row (b, l), column index c*k + j."""
    B, L, C = X.shape
    Lout = L - kernel + 1
    if Lout <= 0:
        raise ValueError("sequence shorter than the convolution kernel")
    s = X.strides
    view = as_strided(
        X, shape=(B, Lout, C, kernel), strides=(s[0], s[1], s[2], s[1]), writeable=False
    )
    return view.reshape(B * Lout, C * kernel)


def _window_all(mask: np.ndarray, kernel: int) -> np.ndarray:
    """(B, L) bool -> (B, L-k+1) bool: True iff the whole window is real data."""
    B, L = mask.shape
    Lout = L - kernel + 1
    m = mask.astype(np.int32)
    s = m.strides
    view = as_strided(m, shape=(B, Lout, kernel), strides=(s[0], s[1], s[1]), writeable=False)
    return view.sum(axis=2) == kernel


class Conv1dClassifier:
    """Binary classifier, trained with Adam on BCE-with-logits."""

    def __init__(
        self,
        in_ch: int = 5,
        n_filters: int = 16,
        kernel: int = 9,
        hidden: int = 16,
        pool: str = "max",
        use_mask: bool = True,
        lr: float = 0.01,
        l2: float = 1e-4,
        epochs: int = 12,
        batch_size: int = 96,
        seed: int = 0,
        dtype=np.float32,
    ) -> None:
        if pool not in ("max", "mean"):
            raise ValueError("pool must be 'max' or 'mean'")
        self.in_ch = in_ch
        self.n_filters = n_filters
        self.kernel = kernel
        self.hidden = hidden
        self.pool = pool
        self.use_mask = use_mask
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.dtype = dtype
        self.history: list[float] = []
        self._init_params()

    # ---------------------------------------------------------------- params
    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        fan1 = self.in_ch * self.kernel
        self.W1 = (rng.standard_normal((fan1, self.n_filters)) * np.sqrt(2.0 / fan1)).astype(self.dtype)
        self.b1 = np.zeros(self.n_filters, dtype=self.dtype)
        self.W2 = (rng.standard_normal((self.n_filters, self.hidden)) * np.sqrt(2.0 / self.n_filters)).astype(self.dtype)
        self.b2 = np.zeros(self.hidden, dtype=self.dtype)
        self.W3 = (rng.standard_normal((self.hidden, 1)) * np.sqrt(1.0 / self.hidden)).astype(self.dtype)
        self.b3 = np.zeros(1, dtype=self.dtype)
        self._adam = {
            name: (np.zeros_like(getattr(self, name)), np.zeros_like(getattr(self, name)))
            for name in ("W1", "b1", "W2", "b2", "W3", "b3")
        }
        self._t = 0

    def params(self) -> dict[str, np.ndarray]:
        return {n: getattr(self, n) for n in ("W1", "b1", "W2", "b2", "W3", "b3")}

    def n_parameters(self) -> int:
        return int(sum(v.size for v in self.params().values()))

    # --------------------------------------------------------------- forward
    def _forward(self, X: np.ndarray, mask: np.ndarray | None):
        X = np.ascontiguousarray(X, dtype=self.dtype)
        B, L, C = X.shape
        k = self.kernel
        Lout = L - k + 1
        if mask is None:
            mask = np.ones((B, L), dtype=bool)
        cols = im2col(X, k)                                   # (B*Lout, C*k)
        Z = (cols @ self.W1 + self.b1).reshape(B, Lout, self.n_filters)
        A = np.maximum(Z, 0.0)
        valid = _window_all(mask, k) if self.use_mask else np.ones((B, Lout), dtype=bool)
        A2 = A * valid[:, :, None]
        if self.pool == "max":
            idx = A2.argmax(axis=1)                           # (B, F)
            pooled = np.take_along_axis(A2, idx[:, None, :], axis=1)[:, 0, :]
        else:
            denom = np.maximum(valid.sum(axis=1, keepdims=True), 1).astype(self.dtype)
            pooled = A2.sum(axis=1) / denom
            idx = None
        pre2 = pooled @ self.W2 + self.b2
        H = np.maximum(pre2, 0.0)
        logit = (H @ self.W3 + self.b3).reshape(B)
        cache = dict(X=X, cols=cols, Z=Z, valid=valid, A2=A2, idx=idx, pooled=pooled,
                     pre2=pre2, H=H, logit=logit, Lout=Lout, shape=(B, L, C))
        return logit, cache

    @staticmethod
    def _bce(logit: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        z = logit.astype(np.float64)
        yy = y.astype(np.float64)
        loss = np.mean(np.maximum(z, 0) - z * yy + np.log1p(np.exp(-np.abs(z))))
        p = 1.0 / (1.0 + np.exp(-z))
        return float(loss), (p - yy)

    # -------------------------------------------------------------- backward
    def loss_and_grads(self, X, mask, y) -> tuple[float, dict[str, np.ndarray]]:
        """Exposed for the finite-difference gradient check in the test suite."""
        logit, c = self._forward(X, mask)
        loss, dlogit = self._bce(logit, y)
        B = logit.shape[0]
        # the L2 penalty is part of the objective, so it must be part of the
        # reported loss as well - otherwise loss and gradient disagree and the
        # finite-difference check fails by exactly l2*|W|
        l2_loss = 0.5 * self.l2 * float(
            (self.W1.astype(np.float64) ** 2).sum()
            + (self.W2.astype(np.float64) ** 2).sum()
            + (self.W3.astype(np.float64) ** 2).sum()
        )
        logit_loss = loss + l2_loss
        dlogit = (dlogit / B).astype(self.dtype).reshape(B, 1)

        dW3 = c["H"].T @ dlogit + self.l2 * self.W3
        db3 = dlogit.sum(axis=0)
        dH = (dlogit @ self.W3.T).astype(self.dtype)
        dH[c["pre2"] <= 0] = 0.0
        dW2 = c["pooled"].T @ dH + self.l2 * self.W2
        db2 = dH.sum(axis=0)
        dpooled = (dH @ self.W2.T).astype(self.dtype)

        if self.pool == "max":
            dA2 = np.zeros_like(c["A2"])
            np.put_along_axis(dA2, c["idx"][:, None, :], dpooled[:, None, :], axis=1)
        else:
            denom = np.maximum(c["valid"].sum(axis=1, keepdims=True), 1).astype(self.dtype)
            dA2 = np.broadcast_to(dpooled[:, None, :] / denom[:, :, None], c["A2"].shape).copy()
            dA2[~c["valid"]] = 0.0
        if self.use_mask:
            dA2 = dA2 * c["valid"][:, :, None]

        dZ = (dA2 * (c["Z"] > 0)).reshape(-1, self.n_filters)
        dW1 = c["cols"].T @ dZ + self.l2 * self.W1
        db1 = dZ.sum(axis=0)
        dcols = (dZ @ self.W1.T).reshape(B, c["Lout"], self.in_ch, self.kernel)
        dX = np.zeros(c["shape"], dtype=self.dtype)
        for j in range(self.kernel):
            dX[:, j : j + c["Lout"], :] += dcols[:, :, :, j]

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        # dX is returned for completeness; nothing upstream of the input is trained
        grads["_dX"] = dX
        return logit_loss, grads

    def _adam_step(self, grads: dict[str, np.ndarray], beta1: float = 0.9, beta2: float = 0.999) -> None:
        self._t += 1
        for name, (m, v) in self._adam.items():
            g = grads[name]
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * (g * g)
            m_hat = m / (1 - beta1 ** self._t)
            v_hat = v / (1 - beta2 ** self._t)
            param = getattr(self, name)
            param -= (self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(self.dtype)

    # ------------------------------------------------------------------- API
    def fit(self, X, mask, y, verbose: bool = False) -> "Conv1dClassifier":
        y = np.asarray(y).ravel().astype(np.float64)
        X = np.asarray(X)
        mask = np.asarray(mask)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed + 1)
        self.history = []
        for epoch in range(self.epochs):
            perm = rng.permutation(n)
            total = 0.0
            for start in range(0, n, self.batch_size):
                sel = perm[start : start + self.batch_size]
                loss, grads = self.loss_and_grads(X[sel], mask[sel], y[sel])
                self._adam_step(grads)
                total += loss * sel.size
            self.history.append(total / n)
            if verbose:
                print("  epoch %02d loss %.4f" % (epoch, self.history[-1]))
        return self

    def decision_function(self, X, mask) -> np.ndarray:
        logit, _ = self._forward(X, mask)
        return np.asarray(logit, dtype=np.float64)

    def predict_proba(self, X, mask) -> np.ndarray:
        z = self.decision_function(X, mask)
        return 1.0 / (1.0 + np.exp(-z))
