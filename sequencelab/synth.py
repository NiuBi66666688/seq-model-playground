"""Synthetic DNA generator with a KNOWN generative rule.

Everything produced here is SYNTHETIC.  It is not a benchmark, it is not a
sample of any real genome, and no number measured on it transfers to real data
without re-running the experiment on real data.  The generator exists so that
we can (a) know the ground truth, (b) run a full ablation in <2 minutes on a
laptop CPU, and (c) show *why* a position-invariant model is the right
inductive bias for motif grammar.

The rule (bacterial-style promoter grammar)
-------------------------------------------
* background: i.i.d. nucleotides with a per-sequence GC content drawn from
  N(0.50, 0.08) and clipped to [0.30, 0.70].
* positives (label 1): we PLACE a -35 element "TTGACA" AND a -10 element
  "TATAAT"; each placed copy is point-mutated with probability MUT_RATE per
  base (so sometimes a copy no longer matches the consensus exactly).
* negatives (label 0): we place EXACTLY ONE of the two, same mutation process.
* the two placed elements never overlap (min_gap) and never coincide with an
  accidental background match of either consensus (rejection sampling).

So the label is a *conjunction*: neither element alone is informative, only
their co-occurrence is.  An additive model (bag of 4-mers + Ridge) is
structurally unable to solve it, while a CNN with a max-pool can.  The label is
defined by what we placed, not by what survived mutation - that is deliberate,
it keeps the label noise symmetric between classes.

Deliberate simplifications (documented as limitations, docs/03_实验.md):
  * no distance constraint by default; real -35/-10 elements sit ~17 bp apart
    and a global-max-pool CNN is blind to that spacing.
  * no indels, no sequencing error, no reverse-complement augmentation,
    no dinucleotide structure in the background.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parsers import SeqRecord

__all__ = [
    "MOTIF_UPSTREAM",
    "MOTIF_DOWNSTREAM",
    "SynthConfig",
    "generate_synthetic",
    "motif_positions",
    "best_hamming",
    "annotate",
]

#: "-35 element" of a bacterial promoter (consensus, 6 nt).
MOTIF_UPSTREAM = "TTGACA"
#: "-10 element" / Pribnow box (consensus, 6 nt).
MOTIF_DOWNSTREAM = "TATAAT"

_ALPHABET = "ACGT"
_ALT = {c: [x for x in _ALPHABET if x != c] for c in _ALPHABET}


@dataclass
class SynthConfig:
    n: int = 900
    min_len: int = 60
    max_len: int = 120
    pos_frac: float = 0.5
    mut_rate: float = 0.08
    min_gap: int = 8
    distance_range: tuple[int, int] | None = None  # e.g. (15, 21) for "hard" mode
    seed: int = 20240101
    prefix: str = "syn"

    def describe(self) -> dict:
        return {
            "generator": "sequencelab.synth.v1",
            "synthetic": True,
            "n": self.n,
            "min_len": self.min_len,
            "max_len": self.max_len,
            "pos_frac": self.pos_frac,
            "mut_rate": self.mut_rate,
            "min_gap": self.min_gap,
            "distance_range": list(self.distance_range) if self.distance_range else None,
            "seed": self.seed,
            "motif_upstream": MOTIF_UPSTREAM,
            "motif_downstream": MOTIF_DOWNSTREAM,
            "rule": "label 1 = both elements placed; label 0 = exactly one placed",
        }


def _random_background(rng: np.random.Generator, length: int) -> list[str]:
    gc = float(np.clip(rng.normal(0.50, 0.08), 0.30, 0.70))
    at = (1.0 - gc) / 2.0
    p = np.array([at, gc / 2.0, gc / 2.0, at])  # A C G T
    return list(rng.choice(list(_ALPHABET), size=length, p=p))


def _mutate(rng: np.random.Generator, motif: str, rate: float) -> str:
    out = []
    for ch in motif:
        if rng.random() < rate:
            out.append(str(rng.choice(_ALT[ch])))
        else:
            out.append(ch)
    return "".join(out)


def motif_positions(seq: str, motif: str) -> list[int]:
    """All exact (0-mismatch) occurrences, overlapping included."""
    out = []
    start = 0
    while True:
        i = seq.find(motif, start)
        if i < 0:
            return out
        out.append(i)
        start = i + 1


def best_hamming(seq: str, motif: str) -> int:
    """Smallest Hamming distance between motif and any window of seq."""
    k = len(motif)
    if len(seq) < k:
        return k
    best = k
    for i in range(len(seq) - k + 1):
        d = 0
        for a, b in zip(seq[i : i + k], motif):
            if a != b:
                d += 1
                if d >= best:
                    break
        if d < best:
            best = d
            if best == 0:
                return 0
    return best


def _build_one(rng: np.random.Generator, cfg: SynthConfig, want_both: bool) -> tuple[str, dict]:
    """Build one sequence satisfying the rule.  Raises if 200 tries are not enough."""
    span = max(cfg.max_len - 6, 1)
    for _ in range(200):
        length = int(rng.integers(cfg.min_len, cfg.max_len + 1))
        seq = _random_background(rng, length)
        placements: list[tuple[str, str, int]] = []  # (which, placed_string, pos)

        if want_both:
            p1 = int(rng.integers(0, span))
            up = _mutate(rng, MOTIF_UPSTREAM, cfg.mut_rate)
            down = _mutate(rng, MOTIF_DOWNSTREAM, cfg.mut_rate)
            if cfg.distance_range is not None:
                gap = int(rng.integers(cfg.distance_range[0], cfg.distance_range[1] + 1))
                p2 = p1 + len(up) + gap
            else:
                p2 = int(rng.integers(0, span))
                tries = 0
                while abs(p2 - p1) < cfg.min_gap + len(up) and tries < 40:
                    p2 = int(rng.integers(0, span))
                    tries += 1
                if abs(p2 - p1) < cfg.min_gap + len(up):
                    continue
            if p1 + len(up) > length or p2 + len(down) > length or p2 < 0:
                continue
            seq[p1 : p1 + len(up)] = list(up)
            seq[p2 : p2 + len(down)] = list(down)
            placements = [("up", up, p1), ("down", down, p2)]
        else:
            p = int(rng.integers(0, span))
            if rng.random() < 0.5:
                s = _mutate(rng, MOTIF_UPSTREAM, cfg.mut_rate)
                placements = [("up", s, p)]
            else:
                s = _mutate(rng, MOTIF_DOWNSTREAM, cfg.mut_rate)
                placements = [("down", s, p)]
            if p + len(s) > length:
                continue
            seq[p : p + len(s)] = list(s)

        s_full = "".join(seq)
        # expected exact hits coming from our own placements
        expected = sum(
            1 for which, s, _pos in placements
            if s == (MOTIF_UPSTREAM if which == "up" else MOTIF_DOWNSTREAM)
        )
        actual = len(motif_positions(s_full, MOTIF_UPSTREAM)) + len(
            motif_positions(s_full, MOTIF_DOWNSTREAM)
        )
        if actual > expected:
            continue  # background accidentally produced a consensus match: relabel risk

        names = {which for which, _s, _p in placements}
        meta = {
            "rule": "both" if want_both else "exactly_one",
            "placed": sorted(names),
            "placed_intact": int(sum(1 for which, s, _p in placements
                                     if s == (MOTIF_UPSTREAM if which == "up" else MOTIF_DOWNSTREAM))),
            "exact_upstream": len(motif_positions(s_full, MOTIF_UPSTREAM)),
            "exact_downstream": len(motif_positions(s_full, MOTIF_DOWNSTREAM)),
            "hamming_upstream": best_hamming(s_full, MOTIF_UPSTREAM),
            "hamming_downstream": best_hamming(s_full, MOTIF_DOWNSTREAM),
            "gc": round((s_full.count("G") + s_full.count("C")) / len(s_full), 4),
        }
        return s_full, meta
    raise RuntimeError("synth generator could not satisfy the rule in 200 tries")


def generate_synthetic(cfg: SynthConfig | None = None) -> list[SeqRecord]:
    """Deterministic synthetic dataset; identical cfg.seed -> identical bytes."""
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    n_pos = int(round(cfg.n * cfg.pos_frac))
    labels = [1] * n_pos + [0] * (cfg.n - n_pos)
    rng.shuffle(labels)  # break any ordering correlation with the fold split

    records: list[SeqRecord] = []
    for i, label in enumerate(labels):
        seq, meta = _build_one(rng, cfg, want_both=bool(label))
        meta["synthetic"] = True
        meta["generator"] = "sequencelab.synth.v1"
        records.append(
            SeqRecord(seq_id="%s_%04d" % (cfg.prefix, i), seq=seq, label=int(label), meta=meta)
        )
    return records


def annotate(seq: str) -> dict:
    """Motif-level annotation used by the failure-case analysis in the report."""
    return {
        "len": len(seq),
        "exact_upstream": len(motif_positions(seq, MOTIF_UPSTREAM)),
        "exact_downstream": len(motif_positions(seq, MOTIF_DOWNSTREAM)),
        "hamming_upstream": best_hamming(seq, MOTIF_UPSTREAM),
        "hamming_downstream": best_hamming(seq, MOTIF_DOWNSTREAM),
        "gc": round((seq.count("G") + seq.count("C")) / max(len(seq), 1), 4),
    }
