"""Encoding tests: dimensions, normalisation, and where padding is allowed to leak."""
import numpy as np
import pytest

from sequencelab.encoding import (
    DNA_ALPHABET,
    integer_encode,
    kmer_features,
    kmer_vocabulary,
    masked_mean_length,
    one_hot_encode,
    pad_to,
)


def test_kmer_vocabulary_size_is_4_to_the_k():
    for k in (1, 2, 3):
        assert len(kmer_vocabulary(k)) == 4 ** k
    assert len(kmer_vocabulary(4)) == 256
    assert len(kmer_vocabulary(2, include_n=True)) == 25


def test_kmer_feature_dimensions():
    seqs = ["ACGTACGT", "TTTTGGGG"]
    X, vocab = kmer_features(seqs, k=3)
    assert X.shape == (2, 64)
    assert len(vocab) == 64


def test_freq_mode_rows_sum_to_one():
    seqs = ["ACGTACGTACG", "TTTTTT", "ACGTNACGT"]  # the third has an N
    X, _ = kmer_features(seqs, k=2, mode="freq")
    assert np.allclose(X.sum(axis=1), 1.0)


def test_freq_mode_ignores_windows_containing_n():
    # "ACGTNACGT" has 8 overlapping 2-mers; the two that touch N are dropped
    X, vocab = kmer_features(["ACGTNACGT"], k=2, mode="count")
    counts = dict(zip(vocab, X[0]))
    assert counts["AC"] == 2.0 and counts["CG"] == 2.0 and counts["GT"] == 2.0
    assert sum(counts.values()) == 6.0  # 8 windows - 2 containing N


def test_binary_mode_is_zero_or_one():
    X, _ = kmer_features(["ACGTACGT", "AAAA"], k=2, mode="binary")
    assert set(np.unique(X)).issubset({0.0, 1.0})
    assert X.sum() == 5.0  # AC CG GT TA (from ACGTACGT) + AA


def test_one_hot_shape_and_mask():
    seqs = ["ACGT", "AC"]
    X, mask = one_hot_encode(seqs)
    assert X.shape == (2, 4, len(DNA_ALPHABET))
    assert mask.sum() == 6  # 4 + 2 real bases
    assert mask[1].tolist() == [True, True, False, False]
    # padding rows are all-zero: distinct from a real "N" (channel 4, mask=True)
    assert X[1, 2].sum() == 0.0 and X[1, 3].sum() == 0.0
    Xn, mn = one_hot_encode(["AN"])
    assert Xn[0, 1, 4] == 1.0 and mn[0, 1]
    # one-hot is exactly one channel per real base
    assert np.allclose(X[0].sum(axis=1), 1.0)


def test_one_hot_and_integer_agree():
    seqs = ["ACGTN"]
    X, mask = one_hot_encode(seqs)
    ids, ids_mask = integer_encode(seqs)
    assert ids[0, 0] == 1  # A -> 1, because 0 is reserved for PAD
    assert ids[0, 4] == 5  # N
    assert np.array_equal(mask, ids_mask)
    for t in range(5):
        assert X[0, t].argmax() == ids[0, t] - 1


def test_pad_overflow_raises_unless_truncate():
    with pytest.raises(ValueError):
        pad_to(["ACGTACGT"], max_len=4)
    padded, L = pad_to(["ACGTACGT"], max_len=4, truncate=True)
    assert L == 4 and padded[0] == "ACGT"


def test_masked_mean_length():
    _X, mask = one_hot_encode(["ACGT", "AC"])
    assert masked_mean_length(mask).tolist() == [4.0, 2.0]
