# SequenceLab 实验报告（自动生成）

> 本文件由 `python -m sequencelab.train --config configs/demo.yaml` 生成，全部数字取自 `reports/metrics.json`。
> 合成数据一律标注 **synthetic**；真实样例来自 UCI splice-junction 子集（n=200）。
> 生成时间（UTC）：2026-12-03T10:32:58Z；总耗时 34.7 秒。

## 1. 一句话结论

在 **synthetic** 的合成启动子语法数据上，最好的是 `cnn_max_nomask`（one-hot+max(no-mask) + CNN 16x9），5 折 OOF AUROC = **0.8524 ± 0.0022**，bootstrap 95% CI = [0.8343, 0.8768]。

相对参考模型 `kmer4_logistic`，AUROC 变化 **+0.1404**，配对 bootstrap 95% CI = [+0.1170, +0.1719]。

## 2. 环境与复现

| 项 | 值 |
|---|---|
| Python | 3.14.2 |
| numpy | 2.4.6 |
| scikit-learn | 1.8.0 |
| 平台 | Windows-11-10.0.26100-SP0 |

```bash
python -m sequencelab.train --config configs/demo.yaml
```

## 3. 数据

### 3.1 合成数据（**synthetic**）

| 项 | 值 |
|---|---|
| 样本数 / 正例 | 1200 / 600 |
| 长度 | 60 ~ 120（均值 95.9） |
| 生成规则 | 正例同时放入 -35 `TTGACA` 与 -10 `TATAAT`；负例只放其中一个 |
| 每碱基突变率 | 0.05 |
| 背景 GC | N(0.50, 0.08)，截断到 [0.30, 0.70] |
| seed | 20240101 |

> 这是**实验室构造**的二分类任务：标签由"放了几个元件"决定，不是任何真实生物学的测量值。

## 4. 主结果（合成数据，5 折）

| 实验 | 编码 | 模型 | AUROC | AUPRC | Acc | ECE(raw) | ECE(校准) | 平均 T | seeds | 秒 |
|---|---|---|---|---|---|---|---|---|---|---|
| `kmer4_ridge` | 4-mer/freq | ridge | 0.7025 ± 0.0000 | 0.6851 ± 0.0000 | 0.6417 ± 0.0000 | 0.1249 | 0.0628 | 4.0000 | [0, 1, 2] | 0.2 |
| `kmer4_logistic` | 4-mer/freq | logistic | 0.7120 ± 0.0000 | 0.7004 ± 0.0000 | 0.6483 ± 0.0000 | 0.1887 | 0.0296 | 3.5333 | [0, 1, 2] | 0.3 |
| `kmer1_logistic` | 1-mer/freq | logistic | 0.5604 ± 0.0000 | 0.5377 ± 0.0000 | 0.5525 ± 0.0000 | 0.0197 | 0.0230 | 1.9996 | [0, 1, 2] | 0.1 |
| `kmer2_ridge` | 2-mer/freq | ridge | 0.5982 ± 0.0000 | 0.5632 ± 0.0000 | 0.5708 ± 0.0000 | 0.0436 | 0.0255 | 1.8299 | [0] | 0.0 |
| `kmer4_binary_ridge` | 4-mer/binary | ridge | 0.7788 ± 0.0000 | 0.7540 ± 0.0000 | 0.7175 ± 0.0000 | 0.0958 | 0.1032 | 4.0000 | [0] | 0.1 |
| `cnn_max_mask` | one-hot+max(mask) | CNN 16x9 | 0.8313 ± 0.0089 | 0.8484 ± 0.0139 | 0.7475 ± 0.0067 | 0.0831 | 0.0607 | 1.4813 | [0, 1, 2] | 8.2 |
| `cnn_max_nomask` | one-hot+max(no-mask) | CNN 16x9 | 0.8524 ± 0.0022 | 0.8690 ± 0.0035 | 0.7639 ± 0.0103 | 0.0742 | 0.0523 | 1.4548 | [0, 1, 2] | 7.8 |
| `cnn_mean_mask` | one-hot+mean(mask) | CNN 16x9 | 0.5607 ± 0.0068 | 0.5402 ± 0.0075 | 0.5400 ± 0.0030 | 0.0166 | 0.0218 | 1.1656 | [0, 1, 2] | 8.6 |
| `cnn_mean_nomask` | one-hot+mean(no-mask) | CNN 16x9 | 0.5813 ± 0.0000 | 0.5610 ± 0.0000 | 0.5542 ± 0.0000 | 0.0212 | 0.0209 | 1.0064 | [0] | 2.6 |
| `cnn_shuffled_labels` | one-hot+max(mask) | CNN 16x9 | 0.4946 ± 0.0000 | 0.4884 ± 0.0000 | 0.4883 ± 0.0000 | 0.1710 | 0.0552 | 4.0000 | [0] | 2.8 |

说明：每个外层折内再切 80/20，80% 训练模型、20% 只拟合温度 T，因此所有模型都只用了约 64% 的数据训练——**表格里的绝对值偏低是协议造成的，可比较的是排序与差值**。线性模型是确定性的，给 3 个 seed 是为了验证这一点；只给 1 个 seed 的实验其数字同样完全可复现。

## 5. 消融

参考模型：`kmer4_logistic`（4-mer/freq）。ΔAUROC = 该实验 − 参考；CI 用**同一次重采样的索引**对两个模型的 OOF 预测做配对 bootstrap（1000 次），CI 不含 0 才记显著。

| 实验 | 编码 | 模型 | AUROC | ΔAUROC | 95% CI（配对） | 判定 |
|---|---|---|---|---|---|---|
| `kmer4_ridge` | 4-mer/freq | ridge | 0.7025 | -0.0095 | [-0.0201, +0.0012] | 不显著 |
| `kmer1_logistic` | 1-mer/freq | logistic | 0.5604 | -0.1516 | [-0.1928, -0.1092] | 显著 |
| `kmer2_ridge` | 2-mer/freq | ridge | 0.5982 | -0.1138 | [-0.1485, -0.0743] | 显著 |
| `kmer4_binary_ridge` | 4-mer/binary | ridge | 0.7788 | +0.0668 | [+0.0418, +0.0931] | 显著 |
| `cnn_max_mask` | one-hot+max(mask) | CNN 16x9 | 0.8313 | +0.1193 | [+0.1038, +0.1621] | 显著 |
| `cnn_max_nomask` | one-hot+max(no-mask) | CNN 16x9 | 0.8524 | +0.1404 | [+0.1170, +0.1719] | 显著 |
| `cnn_mean_mask` | one-hot+mean(mask) | CNN 16x9 | 0.5607 | -0.1513 | [-0.2019, -0.1168] | 显著 |
| `cnn_mean_nomask` | one-hot+mean(no-mask) | CNN 16x9 | 0.5813 | -0.1308 | [-0.1718, -0.0860] | 显著 |
| `cnn_shuffled_labels` | one-hot+max(mask) | CNN 16x9 | 0.4946 | -0.2174 | [-0.2506, -0.1625] | 显著 |

### 5.0 两两对比（配对 bootstrap）

| 对比 | ΔAUROC | 95% CI | 判定 |
|---|---|---|---|
| `cnn_max_mask` − `cnn_max_nomask` | -0.0119 | [-0.0226, -0.0007] | 显著 |
| `cnn_max_mask` − `cnn_mean_mask` | +0.2922 | [+0.2549, +0.3273] | 显著 |
| `cnn_mean_mask` − `cnn_mean_nomask` | -0.0299 | [-0.0504, -0.0092] | 显著 |
| `kmer4_ridge` − `kmer4_logistic` | -0.0095 | [-0.0201, +0.0012] | 不显著 |

这一节回答的是「差别是不是噪声」：CI 跨过 0 的对比，我不会在文档里写成结论。

### 5.1 自动从数字里读出的几条

- AUROC 最高的是 `cnn_max_nomask`（0.8524）；最低的是 `cnn_shuffled_labels`（0.4946）。
- 同一模型下把 k-mer 从 4 退化成 1（只剩碱基组成）：AUROC 从 0.7120 变成 0.5604，说明任务的信息在碱基组合里，不在单碱基频率里。
- max pool 下：保留 padding mask 得 0.8313，去掉 mask 得 0.8524，差值 +0.0211（去掉 mask 反而略好）。这和「mask 一定有用」的直觉相反，机制见 docs/03_实验.md 第 4 节。
- 换 pool：max 0.8313 vs mean 0.5607，Δ=+0.2922（配对 CI [+0.2549, +0.3273]）。平均池化把单个 6 bp 元件的信号在平均长度 ~96 bp 里稀释掉了，所以这个任务上 mean pool 基本学不到东西。
- 打乱标签的对照实验 `cnn_shuffled_labels` 得到 AUROC 0.4946（理论值 0.5），说明流程没有把测试标签泄漏进模型。

## 6. 校准

| 实验 | ECE(raw) | ECE(校准后) | Brier(raw) | Brier(校准后) | 折间 T 标准差 |
|---|---|---|---|---|---|
| `kmer4_ridge` | 0.1249 | 0.0628 | 0.2385 | 0.2251 | 0.000 |
| `kmer4_logistic` | 0.1887 | 0.0296 | 0.2552 | 0.2159 | 0.581 |
| `kmer1_logistic` | 0.0197 | 0.0230 | 0.2475 | 0.2487 | 1.251 |
| `kmer2_ridge` | 0.0436 | 0.0255 | 0.2440 | 0.2432 | 0.766 |
| `kmer4_binary_ridge` | 0.0958 | 0.1032 | 0.2016 | 0.2018 | 0.000 |
| `cnn_max_mask` | 0.0831 | 0.0607 | 0.1748 | 0.1697 | 0.244 |
| `cnn_max_nomask` | 0.0742 | 0.0523 | 0.1632 | 0.1581 | 0.281 |
| `cnn_mean_mask` | 0.0166 | 0.0218 | 0.2472 | 0.2483 | 0.740 |
| `cnn_mean_nomask` | 0.0212 | 0.0209 | 0.2466 | 0.2456 | 0.531 |
| `cnn_shuffled_labels` | 0.1710 | 0.0552 | 0.2875 | 0.2535 | 0.000 |

温度只在**训练折内部的 20% 切片**上拟合，测试折不参与，因此这是可部署的校准流程，不是事后调参。

## 7. seed 稳定性

| 实验 | n_seeds | AUROC 最小 | 最大 | 极差 | 极差/均值 |
|---|---|---|---|---|---|
| `kmer4_ridge` | 3 | 0.7025 | 0.7025 | 0.0000 | 0.0000 |
| `kmer4_logistic` | 3 | 0.7120 | 0.7120 | 0.0000 | 0.0000 |
| `kmer1_logistic` | 3 | 0.5604 | 0.5604 | 0.0000 | 0.0000 |
| `kmer2_ridge` | 1 | 0.5982 | 0.5982 | 0.0000 | 0.0000 |
| `kmer4_binary_ridge` | 1 | 0.7788 | 0.7788 | 0.0000 | 0.0000 |
| `cnn_max_mask` | 3 | 0.8228 | 0.8436 | 0.0208 | 0.0250 |
| `cnn_max_nomask` | 3 | 0.8506 | 0.8555 | 0.0049 | 0.0057 |
| `cnn_mean_mask` | 3 | 0.5513 | 0.5670 | 0.0157 | 0.0279 |
| `cnn_mean_nomask` | 1 | 0.5813 | 0.5813 | 0.0000 | 0.0000 |
| `cnn_shuffled_labels` | 1 | 0.4946 | 0.4946 | 0.0000 | 0.0000 |

> 外层折划分与折内 80/20 切分对所有 seed 完全相同。线性模型因此是确定性的，std 恰好为 0（这本身就是个健全性检查：流程里没有隐藏的随机性）；CNN 的极差全部来自参数初始化与 batch 顺序。

## 8. 真实小样例（UCI splice-junction 子集）

| 项 | 值 |
|---|---|
| 来源 | UCI ML Repository #69 'Molecular Biology (Splice-junction Gene Sequences)'; original sequences from GenBank 64.1 (primate). 200-record subset. |
| 样本数 / 正例 | 200 / 100 |
| 长度 | 60 ~ 60 |
| 标签 | 1 = EI（donor / 剪接供体位点），0 = N（非剪接位点） |

| 实验 | 编码 | 模型 | AUROC | AUPRC | ECE | seeds |
|---|---|---|---|---|---|---|
| `kmer4_logistic` | 4-mer/freq | logistic | 0.7184 ± 0.0000 | 0.7155 ± 0.0000 | 0.0680 | [0, 1, 2] |
| `kmer1_logistic` | 1-mer/freq | logistic | 0.6321 ± 0.0000 | 0.6162 ± 0.0000 | 0.0552 | [0, 1, 2] |
| `cnn_max_mask` | one-hot+max(mask) | CNN 16x9 | 0.7183 ± 0.1105 | 0.6889 ± 0.1109 | 0.0499 | [0, 1, 2] |

最优真实样例实验的 AUROC bootstrap 95% CI = [0.6405, 0.7875]（1000 次重采样）。

> n=200、单一随机划分、单一 seed：这个区间的宽度就是本节的结论强度。它**不能**与文献里 FLIP/ProteinGym 之类的数字并列。

## 9. 失败案例分析

取自 `cnn_max_nomask` 的 OOF 预测（第一个 seed）。

| 类型 | seq_id | 预测概率 | 真实标签 | 长度 | -35 精确命中 | -10 精确命中 | hamming(-35,-10) | 片段(前60nt) |
|---|---|---|---|---|---|---|---|---|
| FP | `syn_0315` | 0.9438 | 0 | 63 | 0 | 1 | 1, 0 | `CCGGTGTTGGTTACGTAATTGAGATTGAAGTCCTATAATTGATCTTACGTCTAGAGTCAT` |
| FP | `syn_0651` | 0.9225 | 0 | 71 | 0 | 1 | 1, 0 | `AAATACCAGTTATAATTCGAGAAACCCACGGAATCGCTGGAATAGTTAGGCCTTGAAAGG` |
| FP | `syn_0559` | 0.9112 | 0 | 87 | 0 | 1 | 1, 0 | `GTATAAGTACTATAATCCACTCCCAGTCGACTGCTTGGCCTCGTGTGCTCGACTGAGTTG` |
| FN | `syn_0539` | 0.0172 | 1 | 92 | 0 | 0 | 2, 1 | `GACACTACCTCGTAAGGTCTAGGGTGAGCAAGTTGATCAATAATAGTTAGACGGGTGACG` |
| FN | `syn_0046` | 0.0393 | 1 | 115 | 0 | 0 | 1, 2 | `ATATTGGAGAAAAAATGTAAATTAGCCTCCTCGAGGGATTAGATGTGGCCCAAACAGGTC` |
| FN | `syn_1096` | 0.0422 | 1 | 64 | 1 | 1 | 0, 0 | `TTGACATATAGGATCACCATCACCGGTCCTTTCCTAACCTATAATTAATCCATCGGAAAC` |

FP 里 3/3 条的元件**至少有一个不是精确匹配**（hamming > 0）：模型看到的是「一个真元件 + 一个差一个碱基的假元件」，这正是真实基因组里启动子弱变体的样子，属于可解释的假阳性。 FN 里 2/3 条的元件被突变削弱（至少一个 hamming ≥ 2），属于标签噪声的上限区；但有 1/3 条的两个元件都精确存在却被判成负例——这是**模型的真错误**，不是标签问题，也是下一步要查的第一件事。

## 10. 这个实验能证明什么、不能证明什么

**能证明**

1. 整条链路（解析 → 编码 → 训练 → 分层 CV → 校准 → 消融 → 报告）可以离线跑完并把数字写进机器可读文件；
2. 在这个**已知生成规则**的任务上，卷积 + 池化的归纳偏置优于词袋线性模型（差值见第 5 节）；
3. 合成数据上的结论可复现：同一 seed 的 `metrics.json.reproducibility.digest` 相同。

**不能证明**

1. 任何真实基因组的性能。合成数据的 0.9x 和真实 benchmark 的 0.9x 不是同一件事；
2. 换成真实数据后排序是否保持——大概率不保持，因为真实数据的噪声结构（indel、测序错误、重复序列、类别不平衡）在合成数据里全部缺席；
3. 与 DNABERT-2 / ESM-2 等预训练模型的任何比较。本仓库的模型是几千参数的玩具。

