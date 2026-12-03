"""SequenceLab: a minimal, offline, end-to-end sequence-modeling loop.

Components: hand-written FASTA/FASTQ/CSV parser, two encodings (k-mer counts,
one-hot + padding mask), a linear baseline, a from-scratch 1-D CNN, stratified
k-fold CV with calibration and ablation, and a report generator.
"""

__version__ = "1.0.0"
