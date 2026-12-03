"""Manual gradient check for the hand-written CNN.

    python tools/gradcheck.py            # float64, max error should be < 1e-8

The same check runs inside tests/test_cnn.py; this script exists so that you can
run it quickly while editing the backward pass, and so an interviewer can see
the number without installing pytest.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sequencelab.models.cnn import Conv1dClassifier  # noqa: E402  (path bootstrap above)


def check(dtype=np.float64, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    B, L, C = 4, 14, 5
    X = rng.random((B, L, C)).astype(dtype)
    mask = np.ones((B, L), dtype=bool)
    mask[0, 10:] = False  # a padded row, so the mask path is exercised
    y = np.array([1, 0, 1, 0], dtype=np.float64)

    net = Conv1dClassifier(
        in_ch=C, n_filters=3, kernel=4, hidden=4, pool="max", use_mask=True,
        l2=1e-3, seed=seed, dtype=dtype,
    )
    # non-zero biases: a zero bias makes ReLU kinks land exactly on 0
    net.b1 = rng.normal(0, 0.01, net.b1.shape).astype(dtype)
    net.b2 = rng.normal(0, 0.01, net.b2.shape).astype(dtype)
    net.b3 = rng.normal(0, 0.01, net.b3.shape).astype(dtype)

    _loss, grads = net.loss_and_grads(X, mask, y)
    eps = 1e-6
    worst = 0.0
    for name in ("W1", "b1", "W2", "b2", "W3", "b3"):
        P = getattr(net, name)
        num = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        while not it.finished:
            i = it.multi_index
            old = P[i]
            P[i] = old + eps
            lp, _ = net.loss_and_grads(X, mask, y)
            P[i] = old - eps
            lm, _ = net.loss_and_grads(X, mask, y)
            P[i] = old
            num[i] = (lp - lm) / (2 * eps)
            it.iternext()
        err = float(np.max(np.abs(num - grads[name])))
        worst = max(worst, err)
        print("  grad %-3s max|numeric-analytic| = %.3e" % (name, err))
    return worst


if __name__ == "__main__":
    print("finite-difference check (float64):")
    w = check()
    print("worst absolute error: %.3e" % w)
    raise SystemExit(0 if w < 1e-6 else 1)
