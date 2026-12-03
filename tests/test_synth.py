"""Synthetic generator tests: determinism, class balance, and the label rule."""
import numpy as np

from sequencelab.synth import (
    MOTIF_DOWNSTREAM,
    MOTIF_UPSTREAM,
    SynthConfig,
    generate_synthetic,
    motif_positions,
)


def test_same_seed_same_sequences():
    a = generate_synthetic(SynthConfig(n=40, seed=7))
    b = generate_synthetic(SynthConfig(n=40, seed=7))
    assert [r.seq for r in a] == [r.seq for r in b]
    c = generate_synthetic(SynthConfig(n=40, seed=8))
    assert [r.seq for r in a] != [r.seq for r in c]


def test_class_balance_and_lengths():
    recs = generate_synthetic(SynthConfig(n=100, seed=1))
    labels = np.array([r.label for r in recs])
    assert labels.sum() == 50
    lengths = np.array([len(r.seq) for r in recs])
    assert lengths.min() >= 60 and lengths.max() <= 120
    assert lengths.std() > 0  # variable length on purpose: padding must matter


def test_positives_were_built_from_both_elements():
    recs = generate_synthetic(SynthConfig(n=60, seed=2))
    for r in recs:
        if r.label == 1:
            assert r.meta["placed"] == ["down", "up"]
        else:
            assert len(r.meta["placed"]) == 1


def test_no_accidental_consensus_hits():
    """Any exact consensus match must come from a placement, never from the
    random background - otherwise the label would be wrong."""
    recs = generate_synthetic(SynthConfig(n=60, seed=3))
    for r in recs:
        hits = len(motif_positions(r.seq, MOTIF_UPSTREAM)) + len(
            motif_positions(r.seq, MOTIF_DOWNSTREAM)
        )
        assert hits <= r.meta["placed_intact"]


def test_sequences_are_acgt_only():
    recs = generate_synthetic(SynthConfig(n=30, seed=4))
    assert all(set(r.seq) <= set("ACGT") for r in recs)
