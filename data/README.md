# data/ 说明

## real_splice_sample.csv —— 真实数据，200 条

| 项 | 内容 |
|---|---|
| 数据集 | UCI Machine Learning Repository, dataset #69: **Molecular Biology (Splice-junction Gene Sequences)** |
| 原始来源 | 序列取自 GenBank 64.1（ftp://genbank.bio.net），由 G. Towell、M. Noordewier、J. Shavlik 整理，1992-01-01 收录 |
| 完整规模 | 3190 条：EI 767 / IE 768 / N 1655 |
| 每条是什么 | 以候选剪接位点为中心的 **60 nt 窗口**，位置 -30..-1（上游）与 +1..+30（下游） |
| 本文件的子集 | 100 条 **EI（exon→intron，donor）** 标为 `label=1`；100 条 **N（非剪接位点）** 标为 `label=0`；seed 20240101 抽样，**刻意平衡** |
| 用途 | 验证解析器能吃真实文件、端到端流程能跑；**不是基准**（n=200，CI 很宽） |
| 字符集 | A/C/G/T + N（原文件的 IUPAC 歧义码 D/S/R 在解析时折成 N，见 `parsers.normalise_sequence`） |

重建：

    python tools/build_real_sample.py

原始文件 `data/raw/splice.data` 与 `data/raw/splice.names` 一并保留，便于核对来源与字段定义。

## 合成数据

不落盘。由 `sequencelab.synth.generate_synthetic` 按 seed 现场生成，**所有相关输出都标 synthetic**。
生成器故意不含任何真实基因组片段。
