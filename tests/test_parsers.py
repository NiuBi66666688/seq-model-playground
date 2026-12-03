"""Parser tests: the formats we claim to support, and the failure modes we refuse."""
import os

import pytest

from sequencelab.parsers import (
    normalise_sequence,
    parse_fasta,
    parse_fastq,
    read_csv_records,
    write_fasta,
)

FASTA = """>seq1 first record
ACGTACGTAC
GTACGT
>seq2
TTTT
"""


def test_parse_fasta_multiline_and_headers():
    recs = parse_fasta(FASTA)
    assert [r.seq_id for r in recs] == ["seq1", "seq2"]
    assert recs[0].seq == "ACGTACGTACGTACGT"  # line wrapping removed
    assert recs[0].meta["description"] == "first record"
    assert recs[1].seq == "TTTT"
    assert recs[0].label is None


def test_parse_fasta_crlf_blank_lines_and_legacy_comment():
    text = ">a\r\nACGT\r\n\r\n; a legacy comment line\r\nACGT\r\n"
    recs = parse_fasta(text)
    assert len(recs) == 1
    assert recs[0].seq == "ACGTACGT"


def test_parse_fasta_rejects_sequence_before_header():
    with pytest.raises(ValueError):
        parse_fasta("ACGT\n>a\nACGT\n")


def test_parse_fasta_rejects_empty_record():
    with pytest.raises(ValueError):
        parse_fasta(">a\n>b\nACGT\n")


def test_rna_and_iupac_are_normalised_not_dropped():
    seq, n_amb = normalise_sequence("ACGUacguRYSW")
    assert seq == "ACGTACGTNNNN"
    assert n_amb == 4


def test_parse_fastq_checks_quality_length():
    good = "@r1 desc\nACGT\n+\nIIII\n"
    rec = parse_fastq(good)[0]
    assert rec.seq == "ACGT"
    assert rec.meta["mean_phred"] == pytest.approx(40.0)
    with pytest.raises(ValueError):
        parse_fastq("@r1\nACGT\n+\nIII\n")


def test_fasta_roundtrip(tmp_path):
    recs = parse_fasta(FASTA)
    path = os.path.join(tmp_path, "out.fa")
    write_fasta(recs, path)
    again = parse_fasta(open(path, encoding="utf-8").read())
    assert [r.seq for r in again] == [r.seq for r in recs]


def test_read_csv_records(tmp_path):
    path = os.path.join(tmp_path, "d.csv")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("seq_id,sequence,label,note\n")
        fh.write("a,ACGT,1,hello\n")
        fh.write("b,TTTT,0,world\n")
    recs = read_csv_records(path)
    assert [r.label for r in recs] == [1, 0]
    assert recs[0].meta["note"] == "hello"
