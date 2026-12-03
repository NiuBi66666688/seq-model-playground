"""Hand-written FASTA / FASTQ / CSV readers.

Why hand-written instead of Biopython
-------------------------------------
Biopython (Bio.SeqIO) is the right tool in production: it handles dozens of
formats, gzip/bgzip transparently, indexed access (SeqIO.index), quality score
maths, and edge cases (wrapped headers, mixed line endings, empty records) that
a 200-line module cannot.  We re-implement the two formats this project
actually needs because the point of the exercise is to show that I know what is
inside the format, not that I can call a library.  See docs/01_问题.md for the
production recommendation.

Formats implemented
-------------------
FASTA  ">id description" header line, then sequence lines until the next ">".
       Blank lines ignored, ";" at column 0 is a legacy comment, CRLF handled.
FASTQ  4 lines per record: "@id", sequence, "+" (optionally repeating the
       header), quality string of exactly the same length.
CSV    id,sequence,label with a header row; extra columns are kept in
       record.meta.

Everything is normalised the same way: upper-case, whitespace stripped, RNA
"U" folded to "T", non-ACGT IUPAC codes folded to "N" (and counted in
meta['n_ambiguous'] so the loss is visible instead of silent).
"""
from __future__ import annotations

import csv
import gzip
import io
import os
from dataclasses import dataclass, field
from typing import Iterator, Optional

__all__ = [
    "SeqRecord",
    "normalise_sequence",
    "parse_fasta",
    "parse_fastq",
    "read_records",
    "read_csv_records",
    "write_fasta",
    "records_to_frame",
]

DNA_OK = set("ACGT")
#: IUPAC nucleotide ambiguity codes -> we collapse them to "N" (unknown).
IUPAC_AMBIGUOUS = set("NRYSWKMBDHV")
#: Characters that are simply not nucleotide letters at all (gaps, numbering).
DNA_JUNK = set("-.*0123456789 \t")


@dataclass(frozen=True)
class SeqRecord:
    """One sequence plus provenance.

    label is None for unlabelled FASTA (the common case for inference data) and
    0/1 for the binary classification tasks used here.
    """

    seq_id: str
    seq: str
    label: Optional[int] = None
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.seq)

    def to_fasta(self, width: int = 60) -> str:
        lines = [">" + self.seq_id]
        for i in range(0, len(self.seq), width):
            lines.append(self.seq[i : i + width])
        return "\n".join(lines) + "\n"


def normalise_sequence(seq: str) -> tuple[str, int]:
    """Upper-case, strip whitespace, fold U->T and IUPAC ambiguity -> N.

    Returns (clean_sequence, n_ambiguous).  Raises ValueError if a character is
    neither a nucleotide nor an accepted placeholder, because a silent gsub is
    how corrupted data sneaks into a training set.
    """
    out = []
    n_ambiguous = 0
    for ch in seq:
        c = ch.upper()
        if c in DNA_OK:
            out.append(c)
        elif c == "U":  # RNA pasted into a DNA pipeline
            out.append("T")
        elif c in IUPAC_AMBIGUOUS:
            out.append("N")
            n_ambiguous += 1
        elif c in DNA_JUNK:  # alignment gaps / numbering: drop
            continue
        else:
            raise ValueError("unexpected character %r in sequence" % (ch,))
    return "".join(out), n_ambiguous


def _nonblank_lines(text: str) -> Iterator[tuple[int, str]]:
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip("\r\n")
        if line.strip():
            yield lineno, line


def parse_fasta(
    text: str, label: Optional[int] = None, source: str = "<string>"
) -> list[SeqRecord]:
    """Parse FASTA text into records, preserving the description in meta."""
    records: list[SeqRecord] = []
    header: Optional[str] = None
    chunks: list[str] = []
    start_line = 0

    def flush() -> None:
        if header is None:
            return
        seq, n_amb = normalise_sequence("".join(chunks))
        if not seq:
            raise ValueError(
                "%s: empty sequence for record %r (line %d)" % (source, header, start_line)
            )
        seq_id, _, desc = header.partition(" ")
        records.append(
            SeqRecord(
                seq_id=seq_id,
                seq=seq,
                label=label,
                meta={
                    "description": desc.strip(),
                    "n_ambiguous": n_amb,
                    "source": source,
                },
            )
        )

    for lineno, line in _nonblank_lines(text):
        if line.startswith(">"):
            flush()
            header = line[1:].strip()
            chunks = []
            start_line = lineno
            if not header:
                raise ValueError("%s:%d: empty FASTA header" % (source, lineno))
        elif line.startswith(";"):
            continue  # legacy comment line, allowed by the FASTA spec
        else:
            if header is None:
                raise ValueError(
                    "%s:%d: sequence data before first '>' header" % (source, lineno)
                )
            chunks.append(line.strip())
    flush()
    return records


def parse_fastq(text: str, source: str = "<string>") -> list[SeqRecord]:
    """Parse FASTQ (Phred+33).  Quality length must match sequence length."""
    lines = [ln for _, ln in _nonblank_lines(text)]
    records: list[SeqRecord] = []
    if not lines:
        return records
    if len(lines) % 4 != 0:
        raise ValueError(
            "%s: FASTQ must have a multiple of 4 lines, got %d" % (source, len(lines))
        )
    for i in range(0, len(lines), 4):
        head, seq_line, plus, qual = lines[i : i + 4]
        if not head.startswith("@"):
            raise ValueError("%s: record %d header must start with '@'" % (source, i // 4))
        if not plus.startswith("+"):
            raise ValueError("%s: record %d separator must start with '+'" % (source, i // 4))
        if len(seq_line) != len(qual):
            raise ValueError(
                "%s: record %d sequence/quality length mismatch (%d vs %d)"
                % (source, i // 4, len(seq_line), len(qual))
            )
        seq, n_amb = normalise_sequence(seq_line)
        seq_id, _, desc = head[1:].partition(" ")
        records.append(
            SeqRecord(
                seq_id=seq_id,
                seq=seq,
                meta={
                    "description": desc.strip(),
                    "quality": qual,
                    "mean_phred": sum(ord(c) - 33 for c in qual) / max(len(qual), 1),
                    "n_ambiguous": n_amb,
                    "source": source,
                },
            )
        )
    return records


def read_records(path: str, label: Optional[int] = None) -> list[SeqRecord]:
    """Read .fa/.fasta/.fna/.fq/.fastq (optionally .gz) chosen by extension."""
    text = _read_text(path)
    lower = path.lower()
    if lower.endswith((".fq", ".fastq", ".fq.gz", ".fastq.gz")):
        return parse_fastq(text, source=os.path.basename(path))
    return parse_fasta(text, label=label, source=os.path.basename(path))


def read_csv_records(
    path: str,
    id_col: str = "seq_id",
    seq_col: str = "sequence",
    label_col: Optional[str] = "label",
) -> list[SeqRecord]:
    """Read a CSV of id,sequence[,label] (pandas is not required)."""
    text = _read_text(path)
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("%s: missing CSV header" % path)
    missing = [c for c in (id_col, seq_col) if c not in reader.fieldnames]
    if missing:
        raise ValueError("%s: missing required column(s) %s" % (path, missing))
    has_label = label_col is not None and label_col in reader.fieldnames
    records: list[SeqRecord] = []
    for row in reader:
        seq, n_amb = normalise_sequence(row[seq_col] or "")
        if not seq:
            raise ValueError("%s: empty sequence in row %d" % (path, reader.line_num))
        label = None
        if has_label:
            raw = (row[label_col] or "").strip()
            label = int(raw) if raw != "" else None
        extra = {
            k: v
            for k, v in row.items()
            if k not in (id_col, seq_col, label_col) and k is not None
        }
        extra["n_ambiguous"] = n_amb
        extra["source"] = os.path.basename(path)
        records.append(SeqRecord(seq_id=row[id_col], seq=seq, label=label, meta=extra))
    if not records:
        raise ValueError("%s: no records parsed" % path)
    return records


def write_fasta(records: list[SeqRecord], path: str, width: int = 60) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec.to_fasta(width=width))


def records_to_frame(records: list[SeqRecord]):
    """Optional pandas view (kept thin so pandas stays an optional dependency)."""
    import pandas as pd

    return pd.DataFrame(
        {
            "seq_id": [r.seq_id for r in records],
            "sequence": [r.seq for r in records],
            "label": [r.label for r in records],
            "length": [len(r.seq) for r in records],
        }
    )


def _read_text(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if path.lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()
