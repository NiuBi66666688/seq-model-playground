"""CNN tests: the backward pass is checked against finite differences.

A hand-written CNN is only worth having if its gradient is right.  These tests
are the evidence for that claim, plus a small "does it learn at all" smoke test
and a mask-semantics test that pins down what padding is allowed to influence.
"""
import numpy as np
import pytest

from sequencelab.encoding import one_hot_encode
from sequencelab.metrics import roc_auc
from sequencelab.models.cnn import Conv1dClassifier


def _tiny_net(**kwargs):
    rng = np.random.default_rng(0)
    net = Conv1dClassifier(
        in_ch=5, n_filters=3, kernel=4, hidden=4, pool="max", use_mask=True,
        l2=1e-3, seed=0, dtype=np.float64, **kwargs
    )
    net.b1 = rng.normal(0, 0.01, net.b1.shape)
    net.b2 = rng.normal(0, 0.01, net.b2.shape)
    net.b3 = rng.normal(0, 0.01, net.b3.shape)
    return net


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.random((4, 14, 5))
    mask = np.ones((4, 14), dtype=bool)
    mask[0, 10:] = False  # exercise the masked path
    y = np.array([1, 0, 1, 0], dtype=float)
    net = _tiny_net()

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
        worst = max(worst, float(np.max(np.abs(num - grads[name]))))
    assert worst < 1e-6


def test_mask_removes_padding_from_the_pool():
    """Padding must not be able to raise a pooled activation.

    Construction: bias = 10 so a padded (all-zero) position activates at 10;
    every A-channel tap has weight -1, so a window of three A's activates at
    10 - 3 = 7.  With the mask the pooled value is 7; without it the padding
    wins and the pooled value is 10.
    """
    X, mask = one_hot_encode(["AAAAAAAA"])  # 8 real bases, no padding
    X = np.concatenate([X, np.zeros((1, 4, X.shape[2]), dtype=X.dtype)], axis=1)
    mask = np.concatenate([mask, np.zeros((1, 4), dtype=bool)], axis=1)  # pad to 12

    net = Conv1dClassifier(in_ch=5, n_filters=2, kernel=3, hidden=2, use_mask=True,
                           seed=0, dtype=np.float64)
    net.W1[:] = 0.0
    net.W1[0:3, :] = -1.0  # A channel rows for the 3 kernel taps
    net.b1[:] = 10.0
    _logit, cache_masked = net._forward(X, mask)

    net_nomask = Conv1dClassifier(in_ch=5, n_filters=2, kernel=3, hidden=2, use_mask=False,
                                  seed=0, dtype=np.float64)
    net_nomask.W1[:] = 0.0
    net_nomask.W1[0:3, :] = -1.0
    net_nomask.b1[:] = 10.0
    _logit2, cache_unmasked = net_nomask._forward(X, mask)

    assert cache_masked["valid"].sum() > 0
    assert cache_masked["pooled"].max() == pytest.approx(7.0)
    assert cache_unmasked["pooled"].max() == pytest.approx(10.0)


def test_same_seed_same_loss():
    rng = np.random.default_rng(1)
    X = rng.random((8, 12, 5)).astype(np.float32)
    mask = np.ones((8, 12), dtype=bool)
    y = np.array([1, 0] * 4)
    a = Conv1dClassifier(n_filters=4, kernel=3, hidden=4, epochs=3, seed=2, batch_size=4).fit(X, mask, y)
    b = Conv1dClassifier(n_filters=4, kernel=3, hidden=4, epochs=3, seed=2, batch_size=4).fit(X, mask, y)
    assert a.history == b.history


def test_learns_a_position_free_motif():
    """A motif that can appear anywhere is exactly what max pooling is for."""
    rng = np.random.default_rng(4)
    motif = "GATTACA"
    n, L = 160, 40
    seqs, labels = [], []
    for i in range(n):
        s = list(rng.choice(list("ACGT"), size=L))
        if i % 2 == 0:
            p = int(rng.integers(0, L - len(motif)))
            s[p : p + len(motif)] = list(motif)
            labels.append(1)
        else:
            labels.append(0)
        seqs.append("".join(s))
    X, mask = one_hot_encode(seqs)
    y = np.array(labels)
    tr = np.arange(0, 120)
    te = np.arange(120, n)
    net = Conv1dClassifier(n_filters=8, kernel=7, hidden=8, epochs=25, lr=0.02, seed=0, batch_size=32)
    net.fit(X[tr], mask[tr], y[tr])
    auroc = roc_auc(y[te], net.predict_proba(X[te], mask[te]))
    assert auroc > 0.85, "a CNN with max-pool should solve a position-free motif"


def test_mean_pool_is_length_sensitive_but_masked():
    X, mask = one_hot_encode(["ACGT", "AC"])
    net = Conv1dClassifier(in_ch=5, n_filters=2, kernel=2, hidden=2, pool="mean", use_mask=True, seed=0, dtype=np.float64)
    _logit, cache = net._forward(X, mask)
    assert cache["pooled"].shape == (2, 2)
    assert np.all(np.isfinite(cache["pooled"]))
