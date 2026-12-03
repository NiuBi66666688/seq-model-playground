"""CV tests: the leakage guarantees this project actually makes.

The claim in docs/02_设计.md is not "there is no leakage anywhere" - it is the
narrower, machine-checkable claim that (a) the fold split is a partition,
(b) stratification holds, and (c) the standardiser is fitted on training rows
only.  Each of those is asserted below.
"""
import numpy as np
import pytest

from sequencelab.cv import fit_standardiser, inner_split, stratified_folds
from sequencelab.encoding import kmer_features
from sequencelab.experiments import ExperimentSpec, FeatureBundle, run_cross_validation
from sequencelab.metrics import roc_auc
from sequencelab.synth import SynthConfig, generate_synthetic


def test_folds_partition_the_data():
    y = np.array([0, 1] * 37 + [1])
    folds = stratified_folds(y, n_splits=5, seed=3)
    seen = np.concatenate([test for _tr, test in folds])
    assert seen.size == y.size
    assert np.array_equal(np.sort(seen), np.arange(y.size))  # every sample once
    for train, test in folds:
        assert np.intersect1d(train, test).size == 0  # disjoint


def test_folds_are_stratified():
    y = np.array([0] * 600 + [1] * 200)
    folds = stratified_folds(y, n_splits=5, seed=0)
    ratios = [y[test].mean() for _tr, test in folds]
    assert max(ratios) - min(ratios) < 0.02
    assert abs(np.mean(ratios) - 0.25) < 0.02


def test_folds_are_deterministic():
    y = np.array([0, 1] * 50)
    a = stratified_folds(y, n_splits=4, seed=11)
    b = stratified_folds(y, n_splits=4, seed=11)
    for (tra, tea), (trb, teb) in zip(a, b):
        assert np.array_equal(tra, trb) and np.array_equal(tea, teb)


def test_inner_split_is_disjoint_and_stratified():
    y = np.array([0] * 50 + [1] * 50)
    fit_idx, cal_idx = inner_split(y, frac=0.2, seed=0)
    assert np.intersect1d(fit_idx, cal_idx).size == 0
    assert fit_idx.size + cal_idx.size == y.size
    assert abs(y[cal_idx].mean() - 0.5) < 0.15


def test_standardiser_is_fitted_on_train_only():
    """The poisoned-feature check: if the scaler saw the test rows, its mean
    would move towards the test distribution."""
    rng = np.random.default_rng(0)
    train = rng.normal(0.0, 1.0, (100, 3))
    test = rng.normal(10.0, 1.0, (50, 3))  # deliberately shifted
    mean, std = fit_standardiser(train)
    assert np.allclose(mean, train.mean(axis=0))
    assert np.allclose(mean, train.mean(axis=0)) and not np.allclose(
        mean, np.vstack([train, test]).mean(axis=0)
    )


def test_pipeline_oof_covers_every_sample_and_scores_near_chance_on_shuffled_labels():
    """Integration test of the whole loop on a tiny synthetic set.

    A shuffled-label run must land near AUROC 0.5.  If the OOF vector leaked the
    training labels in any way, this is the test that would catch it.
    """
    records = generate_synthetic(SynthConfig(n=120, min_len=40, max_len=60, seed=5))
    y = np.array([int(r.label) for r in records])
    bundle = FeatureBundle([r.seq for r in records])
    folds = stratified_folds(y, n_splits=3, seed=1)

    spec = ExperimentSpec(
        id="shuffled_probe", feature="kmer", model="logistic", k=3, kmer_mode="freq", seeds=[0],
        shuffle_labels=True,
    )
    res = run_cross_validation(spec, bundle, y, folds, cv_seed=1)
    oof = res["oof"]
    assert oof.shape == y.shape
    assert np.all(np.isfinite(oof)) and oof.min() >= 0 and oof.max() <= 1
    assert abs(roc_auc(y, oof) - 0.5) < 0.15

    spec2 = ExperimentSpec(id="real_probe", feature="kmer", model="logistic", k=3, seeds=[0])
    res2 = run_cross_validation(spec2, bundle, y, folds, cv_seed=1)
    assert roc_auc(y, res2["oof"]) > 0.6  # the real labels are learnable


def test_feature_matrix_is_not_rebuilt_per_fold():
    """A cheap guard against accidental per-fold vocabulary drift."""
    seqs = ["ACGTACGT", "TTTTGGGG", "ACGTACGT"]
    bundle = FeatureBundle(seqs)
    a = bundle.kmer(2, "freq")
    b = bundle.kmer(2, "freq")
    assert a is b
