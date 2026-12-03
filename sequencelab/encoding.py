"""Two encodings of a biological sequence.

1. k-mer counting  -> fixed-width sparse-ish vector, O(4^k) features.
   Good: fast, interpretable, works with any linear model, no padding issue.
   Bad : k>6 explodes; loses motif order/grammar; bag-of-words is additive so
         it cannot represent "A AND B" interactions (see docs/02_设计.md).

2. one-hot / integer encoding with padding + mask -> (N, L, 5) tensor.
   Needed by any convolution/attention model so that "position" survives.

Alphabet convention: index 0..3 = A,C,G,T and index 4 = N (unknown).  Padding
uses an all-zero one-hot row and mask=False, so a model can ignore it.  For
integer encoding, 0 is reserved for PAD so that "0" never means "A" by
accident - a classic bug when people cast one-hot back to ints.
"""
from __future__ import annotations

import itertools

import numpy as np

__all__ = [
    "DNA_ALPHABET",
    "PAD_INDEX",
    "kmer_vocabulary",
    "kmer_features",
    "one_hot_encode",
    "integer_encode",
    "pad_to",
    "masked_mean_length",
]

#: one-hot channel order; the last channel means "unknown / ambiguous".
DNA_ALPHABET = "ACGTN"
_CHANNEL = {c: i for i, c in enumerate(DNA_ALPHABET)}
#: integer id 0 is reserved for PAD, so letters start at 1.
PAD_INDEX = 0
_INT_ID = {c: i + 1 for i, c in enumerate(DNA_ALPHABET)}


def kmer_vocabulary(k: int, include_n: bool = False) -> list[str]:
    """Deterministic (lexicographic) k-mer vocabulary.

    N-containing k-mers are excluded by default: an unknown base is not
    evidence for any particular k-mer, and including it multiplies the feature
    count by ~(5/4)^k for no gain.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    letters = "ACGTN" if include_n else "ACGT"
    return ["".join(t) for t in itertools.product(letters, repeat=k)]


def kmer_features(
    sequences: list[str],
    k: int = 4,
    mode: str = "freq",
    vocabulary: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Count (or normalise) k-mers.

    mode="count"  raw counts
    mode="freq"   counts / number of *valid* (ACGT-only) windows  -> length
                  invariant, which matters because our sequences are 60-120 bp
    mode="binary" 1 if present else 0  -> the "does the k-mer exist" ablation

    Windows containing N are skipped from both numerator and denominator, so a
    gappy read does not silently look like a low-complexity sequence.
    """
    vocab = vocabulary if vocabulary is not None else kmer_vocabulary(k)
    index = {km: i for i, km in enumerate(vocab)}
    X = np.zeros((len(sequences), len(vocab)), dtype=np.float32)
    for row, seq in enumerate(sequences):
        denom = 0
        for i in range(len(seq) - k + 1):
            w = seq[i : i + k]
            j = index.get(w)
            if j is None:
                continue  # contains N or is not in the vocabulary
            X[row, j] += 1.0
            denom += 1
        if mode == "freq":
            if denom > 0:
                X[row] /= denom
        elif mode == "binary":
            X[row] = (X[row] > 0).astype(np.float32)
        elif mode != "count":
            raise ValueError("unknown mode %r" % (mode,))
    return X, vocab


def pad_to(sequences: list[str], max_len: int | None = None, truncate: bool = False) -> tuple[list[str], int]:
    """Right-pad with N up to max_len; returns (padded, max_len)."""
    longest = max(len(s) for s in sequences)
    L = max_len if max_len is not None else longest
    if longest > L:
        if not truncate:
            raise ValueError("sequence longer than max_len (%d > %d)" % (longest, L))
        sequences = [s[:L] for s in sequences]
    return [s.ljust(L, "N") for s in sequences], L


def one_hot_encode(
    sequences: list[str], max_len: int | None = None, truncate: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, mask): X is (N, L, 5) float32, mask is (N, L) bool.

    mask[i, t] is True iff position t is a real base (not padding).  It is the
    only thing that tells a pooling layer where the sequence ends.
    """
    padded, L = pad_to(sequences, max_len=max_len, truncate=truncate)
    X = np.zeros((len(padded), L, len(DNA_ALPHABET)), dtype=np.float32)
    mask = np.zeros((len(padded), L), dtype=bool)
    for i, seq in enumerate(padded):
        real = min(len(sequences[i]), L)
        for t in range(real):
            X[i, t, _CHANNEL[seq[t]]] = 1.0
        mask[i, :real] = True
        # positions >= real stay all-zero: a true "N" base is channel 4 with
        # mask=True, padding is nothing at all with mask=False.  Conflating the
        # two is the bug test_one_hot_shape_and_mask is here to catch.
    return X, mask


def integer_encode(
    sequences: list[str], max_len: int | None = None, truncate: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return (ids, mask) with 0 = PAD and 1..5 = A,C,G,T,N."""
    padded, L = pad_to(sequences, max_len=max_len, truncate=truncate)
    ids = np.zeros((len(padded), L), dtype=np.int64)  # 0 == PAD
    mask = np.zeros((len(padded), L), dtype=bool)
    for i, seq in enumerate(padded):
        real = min(len(sequences[i]), L)
        for t in range(real):
            ids[i, t] = _INT_ID[seq[t]]
        mask[i, :real] = True
    return ids, mask


def masked_mean_length(mask: np.ndarray) -> np.ndarray:
    """Real (non-padding) length per row; used by length-normalised pooling."""
    return mask.sum(axis=1).astype(np.float32)
