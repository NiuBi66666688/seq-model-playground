"""Metric tests.  The hand-written implementations must match scikit-learn.

If these fail, every number in reports/ is wrong, so this file cross-checks
against the library instead of trusting our own code.
"""
import numpy as np
import pytest

from sequencelab.metrics import (
    accuracy_at,
    average_precision,
    brier_score,
    ece,
    log_loss,
    logit,
    paired_bootstrap_delta,
    reliability_curve,
    roc_auc,
    sigmoid,
    summary_metrics,
)


def _random_scores(n=200, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    if y.min() == y.max():
        y[0] = 1 - y[0]
    s = rng.random(n)
    if ties:
        s = np.round(s, 1)  # force lots of ties
    return y, s


def test_roc_auc_matches_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    for seed in range(4):
        for ties in (False, True):
            y, s = _random_scores(seed=seed, ties=ties)
            assert roc_auc(y, s) == pytest.approx(
                sklearn_metrics.roc_auc_score(y, s), abs=1e-12
            )


def test_average_precision_matches_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    for seed in range(4):
        for ties in (False, True):
            y, s = _random_scores(seed=seed, ties=ties)
            assert average_precision(y, s) == pytest.approx(
                sklearn_metrics.average_precision_score(y, s), abs=1e-12
            )


def test_perfect_and_reversed_ranking():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_ece_known_value():
    # one point at 0.9 that is correct, one at 0.1 that is also correct
    y = np.array([1, 0])
    p = np.array([0.9, 0.1])
    assert ece(y, p, n_bins=10) == pytest.approx(0.1)


def test_ece_of_a_constant_half_predictor_is_zero():
    """A predictor that always says 0.5 on balanced data is perfectly calibrated
    and completely useless - which is why ECE must always be read next to AUROC."""
    y = np.array([1, 0, 1, 0])
    p = np.full(4, 0.5)
    assert ece(y, p, n_bins=10) == pytest.approx(0.0)


def test_reliability_curve_counts_sum_to_n():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    rows = reliability_curve(y, p, n_bins=10)
    assert sum(r["n"] for r in rows) == 300


def test_sigmoid_logit_roundtrip():
    x = np.linspace(-6, 6, 25)
    assert np.allclose(logit(sigmoid(x)), x, atol=1e-6)


def test_accuracy_brier_logloss_basics():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.6, 0.4])
    assert accuracy_at(y, p) == pytest.approx(1.0)
    assert brier_score(y, p) == pytest.approx((0.01 + 0.01 + 0.16 + 0.16) / 4)
    assert log_loss(y, p) > 0


def test_paired_bootstrap_delta_detects_a_clear_difference():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    strong = y + rng.normal(0, 0.2, y.size)
    weak = rng.normal(0.5, 0.2, y.size)
    out = paired_bootstrap_delta(y, strong, weak, n_boot=200, seed=5)
    assert out["delta"] > 0.2
    assert out["lo"] > 0  # the CI excludes zero


def test_summary_metrics_keys():
    y, s = _random_scores()
    m = summary_metrics(y, s)
    for key in ("auroc", "auprc", "accuracy", "brier", "log_loss", "ece", "prevalence"):
        assert key in m
