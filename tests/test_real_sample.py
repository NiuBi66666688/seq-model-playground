"""The bundled real sample: integrity checks that would catch a corrupted fixture."""
import os

import numpy as np
import pytest

from sequencelab.parsers import read_csv_records

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(HERE, "data", "real_splice_sample.csv")


def test_real_sample_shape_and_balance():
    recs = read_csv_records(SAMPLE)
    assert len(recs) == 200
    assert sum(int(r.label) for r in recs) == 100
    assert all(len(r.seq) == 60 for r in recs)  # fixed 60 nt window
    assert all(set(r.seq) <= set("ACGTN") for r in recs)


def test_real_sample_is_marked_as_real():
    recs = read_csv_records(SAMPLE)
    assert all(r.meta["source"] == "real_splice_sample.csv" for r in recs)
    assert all("synthetic" not in r.meta for r in recs)


def test_real_sample_labels_are_binary():
    recs = read_csv_records(SAMPLE)
    assert set(int(r.label) for r in recs) == {0, 1}
