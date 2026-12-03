# seq-model-playground

拿两种模型做同一道序列分类题，看深度模型到底赢在哪、赢的能不能带走。

## 它能做什么

- **手写 FASTA/FASTQ 解析**：U→T、IUPAC 歧义码、CRLF、质量行长度校验都处理了
- **两种编码**：k-mer 计数（1–4 mer）和 one-hot + padding + mask
- **两个模型**：sklearn 线性基线，和一个 numpy 手写前向反向的 1D-CNN（1025 参数，梯度用中心差分校验过）
- **完整评估**：分层 5 折、3 个 seed、配对 bootstrap、温度缩放校准、ECE、消融表

## 结果

合成启动子上：

| 模型 | AUROC |
|---|---|
| 4-mer + Logistic | 0.7120 |
| 1D-CNN | 0.8524 ± 0.0022 |

![model](assets/model_compare.png)

换 UCI 剪接位点数据（200 条）：线性 0.7184，CNN 0.7183。打平。

## 怎么跑

```bash
pip install -r requirements.txt
python -m sequencelab.train --config configs/demo.yaml
```

CPU 上 40 秒，产物在 reports/。

## 消融

去掉 1-mer 掉 0.15，把 mean-pool 换掉掉 0.29，标签打乱掉到 0.4946。

## 没搞明白的

一条样本两个元件都在，分数 0.04。怀疑是 -35 贴左边界补零补进去了，没验证。
超参在同一批合成数据上选的，有选点偏差，没量化。

## 没做的

蛋白、多分类、ESM / DNABERT 对比。FLIP 和 ProteinGym 还没碰，本地没卡。
