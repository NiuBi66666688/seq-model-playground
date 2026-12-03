"""Build data/real_splice_sample.csv from the raw UCI file.

Run once (offline afterwards):

    python tools/build_real_sample.py

Source: UCI Machine Learning Repository, dataset #69 "Molecular Biology
(Splice-junction Gene Sequences)".  Original sequences were extracted from
GenBank 64.1 (primate split genes) by G. Towell, M. Noordewier and J. Shavlik
(donated 1992).  Each row is a 60 nt window centred on the candidate junction:
positions -30..-1 of the exon/intron boundary, then +1..+30.

We keep EI (exon->intron, i.e. the donor site) as label 1 and N (neither) as
label 0, and take a BALANCED 100/100 subset.  The full file is 767 EI / 768 IE /
1655 N; the subset is a smoke-test fixture, not a benchmark split.
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(HERE, "data", "raw", "splice.data")
OUT = os.path.join(HERE, "data", "real_splice_sample.csv")
SEED = 20240101
N_PER_CLASS = 100


def main() -> int:
    if not os.path.exists(RAW):
        print("missing %s" % RAW)
        return 1
    buckets: dict[str, list[tuple[str, str]]] = {"EI": [], "IE": [], "N": []}
    with open(RAW, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) != 3:
                continue
            cls, name, seq = parts
            cls = cls.upper()
            if cls in buckets:
                buckets[cls].append((name, seq.upper()))

    rng = np.random.default_rng(SEED)
    rows = []
    for cls, label in (("EI", 1), ("N", 0)):
        items = buckets[cls]
        idx = np.sort(rng.choice(len(items), size=min(N_PER_CLASS, len(items)), replace=False))
        for j in idx:
            name, seq = items[int(j)]
            rows.append(
                {
                    "seq_id": name.lower().replace(" ", "_"),
                    "sequence": seq,
                    "label": label,
                    "label_name": "EI_donor" if label == 1 else "N_neither",
                    "source": "UCI-69",
                }
            )
    order = np.random.default_rng(SEED + 1).permutation(len(rows))
    rows = [rows[int(i)] for i in order]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["seq_id", "sequence", "label", "label_name", "source"])
        writer.writeheader()
        writer.writerows(rows)

    lengths = {len(r["sequence"]) for r in rows}
    alphabet = sorted({c for r in rows for c in r["sequence"]})
    n_ei, n_n = len(buckets["EI"]), len(buckets["N"])
    print("wrote %s  n=%d  pos=%d  lengths=%s  alphabet=%s"
          % (OUT, len(rows), sum(r["label"] for r in rows), sorted(lengths), alphabet))
    print("full file class counts: EI=%d IE=%d N=%d" % (n_ei, len(buckets["IE"]), n_n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
