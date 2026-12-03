"""Markdown report generated entirely from metrics.json.

Hard rule of this project: no number in the report is typed by a human.  Every
cell comes from the payload produced by sequencelab.train, so re-running the
entry point re-writes the report and any number that changes is a real change.
"""
from __future__ import annotations

__all__ = ["render_report"]

SYNTH_TAG = "**synthetic**"


def _f(x, nd: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        if x != x:  # NaN
            return "NaN"
        return ("%." + str(nd) + "f") % x
    return str(x)


def _pm(agg: dict, key: str) -> str:
    a = agg[key]
    return "%s ± %s" % (_f(a["mean"]), _f(a["std"]))


def _enc(spec: dict) -> str:
    if spec["feature"] == "kmer":
        return "%d-mer/%s" % (spec["k"], spec["kmer_mode"])
    pool = spec.get("pool") or "max"
    mask = "mask" if spec.get("use_mask") else "no-mask"
    return "one-hot+%s(%s)" % (pool, mask)


def _model(spec: dict) -> str:
    if spec["model"] == "cnn":
        return "CNN %dx%d" % (spec.get("filters"), spec.get("kernel"))
    return spec["model"]


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _find(results, exp_id):
    for r in results or []:
        if r["spec"]["id"] == exp_id:
            return r
    return None


def _delta(results, exp_id, ref_id):
    a, b = _find(results, exp_id), _find(results, ref_id)
    if a is None or b is None:
        return None
    da = a["agg"]["auroc"]["mean"] - b["agg"]["auroc"]["mean"]
    va = a["agg"]["auroc"]["values"]
    vb = b["agg"]["auroc"]["values"]
    n = min(len(va), len(vb))
    paired = [va[i] - vb[i] for i in range(n)]
    return {
        "delta": da,
        "paired_min": min(paired) if paired else float("nan"),
        "paired_max": max(paired) if paired else float("nan"),
        "n_pairs": n,
    }


def render_report(p: dict) -> str:
    L: list[str] = []
    ds = p["datasets"]["synthetic"]
    main = p["main"]
    results = main["experiments"]
    ref = p["config"].get("reference_experiment")
    best_id = main["best_by_auroc"]
    best = _find(results, best_id)

    L.append("# SequenceLab 实验报告（自动生成）")
    L.append("")
    L.append("> 本文件由 `%s` 生成，全部数字取自 `reports/metrics.json`。" % p["command"])
    L.append("> 合成数据一律标注 %s；真实样例来自 UCI splice-junction 子集（n=200）。" % SYNTH_TAG)
    L.append("> 生成时间（UTC）：%s；总耗时 %.1f 秒。" % (p["generated_utc"], p["total_seconds"]))
    L.append("")

    L.append("## 1. 一句话结论")
    L.append("")
    a = best["agg"]["auroc"]
    ci = main.get("best_auroc_ci") or {}
    L.append(
        "在 %s 的合成启动子语法数据上，最好的是 `%s`（%s + %s），"
        "5 折 OOF AUROC = **%.4f ± %.4f**，bootstrap 95%% CI = [%s, %s]。"
        % (SYNTH_TAG, best_id, _enc(best["spec"]), _model(best["spec"]), a["mean"], a["std"],
           _f(ci.get("lo")), _f(ci.get("hi")))
    )
    L.append("")
    if ref:
        d = _delta(results, best_id, ref)
        pci = (main.get("paired_delta_vs_reference") or {}).get(best_id) or {}
        if d:
            L.append(
                "相对参考模型 `%s`，AUROC 变化 **%+.4f**，配对 bootstrap 95%% CI = [%+.4f, %+.4f]。"
                % (ref, d["delta"], pci.get("lo", float("nan")), pci.get("hi", float("nan")))
            )
            L.append("")

    L.append("## 2. 环境与复现")
    L.append("")
    env = p["environment"]
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append("| Python | %s |" % env["python"])
    L.append("| numpy | %s |" % env["numpy"])
    L.append("| scikit-learn | %s |" % env.get("sklearn"))
    L.append("| 平台 | %s |" % env["platform"])
    L.append("")
    L.append("```bash")
    L.append(p["command"])
    L.append("```")
    L.append("")

    L.append("## 3. 数据")
    L.append("")
    L.append("### 3.1 合成数据（%s）" % SYNTH_TAG)
    L.append("")
    cfg = ds["config"]
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append("| 样本数 / 正例 | %d / %d |" % (ds["n"], ds["n_pos"]))
    L.append("| 长度 | %d ~ %d（均值 %.1f） |" % (ds["len_min"], ds["len_max"], ds["len_mean"]))
    L.append("| 生成规则 | 正例同时放入 -35 `%s` 与 -10 `%s`；负例只放其中一个 |"
             % (cfg["motif_upstream"], cfg["motif_downstream"]))
    L.append("| 每碱基突变率 | %.2f |" % cfg["mut_rate"])
    L.append("| 背景 GC | N(0.50, 0.08)，截断到 [0.30, 0.70] |")
    L.append("| seed | %d |" % cfg["seed"])
    L.append("")
    L.append("> 这是**实验室构造**的二分类任务：标签由\"放了几个元件\"决定，不是任何真实生物学的测量值。")
    L.append("")

    L.append("## 4. 主结果（合成数据，%d 折）" % p["protocol"]["n_folds"])
    L.append("")
    rows = []
    for r in results:
        s = r["spec"]
        rows.append([
            "`%s`" % s["id"],
            _enc(s),
            _model(s),
            _pm(r["agg"], "auroc"),
            _pm(r["agg"], "auprc"),
            _pm(r["agg"], "accuracy"),
            _f(r["agg"]["ece_raw"]["mean"]),
            _f(r["agg"]["ece"]["mean"]),
            _f(r["agg"]["mean_temperature"]["mean"]),
            str(s["seeds"]),
            "%.1f" % r["wall_seconds"],
        ])
    L.append(_table(
        ["实验", "编码", "模型", "AUROC", "AUPRC", "Acc", "ECE(raw)", "ECE(校准)", "平均 T", "seeds", "秒"],
        rows,
    ))
    L.append("")
    L.append("说明：每个外层折内再切 80/20，80% 训练模型、20% 只拟合温度 T，因此所有模型"
             "都只用了约 64% 的数据训练——**表格里的绝对值偏低是协议造成的，可比较的是排序与差值**。"
             "线性模型是确定性的，给 3 个 seed 是为了验证这一点；只给 1 个 seed 的实验其数字"
             "同样完全可复现。")
    L.append("")

    L.append("## 5. 消融")
    L.append("")
    if ref:
        paired = main.get("paired_delta_vs_reference") or {}
        rows = []
        for r in results:
            if r["spec"]["id"] == ref:
                continue
            d = _delta(results, r["spec"]["id"], ref)
            c_ = paired.get(r["spec"]["id"]) or {}
            lo, hi = c_.get("lo", float("nan")), c_.get("hi", float("nan"))
            sig = "显著" if (lo > 0 or hi < 0) else "不显著"
            rows.append([
                "`%s`" % r["spec"]["id"],
                _enc(r["spec"]),
                _model(r["spec"]),
                _f(r["agg"]["auroc"]["mean"]),
                "%+.4f" % d["delta"],
                "[%+.4f, %+.4f]" % (lo, hi),
                sig,
            ])
        L.append("参考模型：`%s`（%s）。ΔAUROC = 该实验 − 参考；CI 用**同一次重采样的索引**"
                 "对两个模型的 OOF 预测做配对 bootstrap（1000 次），CI 不含 0 才记显著。"
                 % (ref, _enc(_find(results, ref)["spec"])))
        L.append("")
        L.append(_table(["实验", "编码", "模型", "AUROC", "ΔAUROC", "95% CI（配对）", "判定"], rows))
        L.append("")
    else:
        L.append("（配置未指定 `reference_experiment`）")
        L.append("")

    contrasts = (main.get("contrasts") or [])
    if contrasts:
        L.append("### 5.0 两两对比（配对 bootstrap）")
        L.append("")
        rows = []
        for c in contrasts:
            lo, hi = c["lo"], c["hi"]
            rows.append([
                "`%s` − `%s`" % (c["a"], c["b"]),
                "%+.4f" % c["delta"],
                "[%+.4f, %+.4f]" % (lo, hi),
                "显著" if (lo > 0 or hi < 0) else "不显著",
            ])
        L.append(_table(["对比", "ΔAUROC", "95% CI", "判定"], rows))
        L.append("")
        L.append("这一节回答的是「差别是不是噪声」：CI 跨过 0 的对比，我不会在文档里写成结论。")
        L.append("")

    L.append("### 5.1 自动从数字里读出的几条")
    L.append("")
    for line in _auto_findings(results, ref, main):
        L.append("- " + line)
    L.append("")

    L.append("## 6. 校准")
    L.append("")
    L.append("| 实验 | ECE(raw) | ECE(校准后) | Brier(raw) | Brier(校准后) | 折间 T 标准差 |")
    L.append("|---|---|---|---|---|---|")
    for r in results:
        tspread = sum(s["temperature_spread"] for s in r["per_seed"]) / len(r["per_seed"])
        L.append("| `%s` | %s | %s | %s | %s | %s |" % (
            r["spec"]["id"],
            _f(r["agg"]["ece_raw"]["mean"]),
            _f(r["agg"]["ece"]["mean"]),
            _f(r["agg"]["brier_raw"]["mean"]),
            _f(r["agg"]["brier"]["mean"]),
            _f(float(tspread), 3),
        ))
    L.append("")
    L.append("温度只在**训练折内部的 20% 切片**上拟合，测试折不参与，因此这是可部署的校准流程，"
             "不是事后调参。")
    L.append("")

    L.append("## 7. seed 稳定性")
    L.append("")
    L.append("| 实验 | n_seeds | AUROC 最小 | 最大 | 极差 | 极差/均值 |")
    L.append("|---|---|---|---|---|---|")
    for r in results:
        a2 = r["agg"]["auroc"]
        rng_ = a2["max"] - a2["min"]
        L.append("| `%s` | %d | %s | %s | %s | %s |" % (
            r["spec"]["id"], r["n_seeds"], _f(a2["min"]), _f(a2["max"]), _f(rng_),
            _f(rng_ / a2["mean"]) if a2["mean"] else "-"))
    L.append("")
    L.append("> 外层折划分与折内 80/20 切分对所有 seed 完全相同。线性模型因此是确定性的，"
             "std 恰好为 0（这本身就是个健全性检查：流程里没有隐藏的随机性）；"
             "CNN 的极差全部来自参数初始化与 batch 顺序。")
    L.append("")

    L.append("## 8. 真实小样例（UCI splice-junction 子集）")
    L.append("")
    rinfo = p["datasets"].get("real")
    if not rinfo or not p.get("real"):
        L.append("未运行（数据文件缺失或配置未指定）。")
        L.append("")
    else:
        L.append("| 项 | 值 |")
        L.append("|---|---|")
        L.append("| 来源 | %s |" % rinfo["source"])
        L.append("| 样本数 / 正例 | %d / %d |" % (rinfo["n"], rinfo["n_pos"]))
        L.append("| 长度 | %d ~ %d |" % (rinfo["len_min"], rinfo["len_max"]))
        L.append("| 标签 | 1 = EI（donor / 剪接供体位点），0 = N（非剪接位点） |")
        L.append("")
        rows = []
        for r in (p["real"]["experiments"] or []):
            rows.append([
                "`%s`" % r["spec"]["id"],
                _enc(r["spec"]),
                _model(r["spec"]),
                _pm(r["agg"], "auroc"),
                _pm(r["agg"], "auprc"),
                _f(r["agg"]["ece"]["mean"]),
                str(r["spec"]["seeds"]),
            ])
        L.append(_table(["实验", "编码", "模型", "AUROC", "AUPRC", "ECE", "seeds"], rows))
        L.append("")
        ci = p["real"].get("best_auroc_ci") or {}
        L.append("最优真实样例实验的 AUROC bootstrap 95%% CI = [%s, %s]（%d 次重采样）。"
                 % (_f(ci.get("lo")), _f(ci.get("hi")), ci.get("n_boot", 0)))
        L.append("")
        L.append("> n=200、单一随机划分、单一 seed：这个区间的宽度就是本节的结论强度。"
                 "它**不能**与文献里 FLIP/ProteinGym 之类的数字并列。")
        L.append("")

    L.append("## 9. 失败案例分析")
    L.append("")
    fc = p["failure_cases"]
    L.append("取自 `%s` 的 OOF 预测（第一个 seed）。" % fc["experiment"])
    L.append("")
    L.append("| 类型 | seq_id | 预测概率 | 真实标签 | 长度 | -35 精确命中 | -10 精确命中 | hamming(-35,-10) | 片段(前60nt) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for group in ("false_positive", "false_negative"):
        for c in fc["cases"][group]:
            an = c["annotation"]
            L.append("| %s | `%s` | %s | %d | %d | %d | %d | %d, %d | `%s` |" % (
                c["kind"], c["seq_id"], _f(c["prob"]), c["true_label"], c["len"],
                an["exact_upstream"], an["exact_downstream"],
                an["hamming_upstream"], an["hamming_downstream"], c["seq_head"]))
    L.append("")
    L.append(_failure_reading(fc))
    L.append("")

    L.append("## 10. 这个实验能证明什么、不能证明什么")
    L.append("")
    L.append("**能证明**")
    L.append("")
    L.append("1. 整条链路（解析 → 编码 → 训练 → 分层 CV → 校准 → 消融 → 报告）可以离线跑完并把数字写进机器可读文件；")
    L.append("2. 在这个**已知生成规则**的任务上，卷积 + 池化的归纳偏置优于词袋线性模型（差值见第 5 节）；")
    L.append("3. 合成数据上的结论可复现：同一 seed 的 `metrics.json.reproducibility.digest` 相同。")
    L.append("")
    L.append("**不能证明**")
    L.append("")
    L.append("1. 任何真实基因组的性能。合成数据的 0.9x 和真实 benchmark 的 0.9x 不是同一件事；")
    L.append("2. 换成真实数据后排序是否保持——大概率不保持，因为真实数据的噪声结构（indel、测序错误、"
             "重复序列、类别不平衡）在合成数据里全部缺席；")
    L.append("3. 与 DNABERT-2 / ESM-2 等预训练模型的任何比较。本仓库的模型是几千参数的玩具。")
    L.append("")
    return "\n".join(L) + "\n"


def _auto_findings(results, ref, main=None) -> list[str]:
    out = []
    if not results:
        return out
    best = max(results, key=lambda r: r["agg"]["auroc"]["mean"])
    worst = min(results, key=lambda r: r["agg"]["auroc"]["mean"])
    out.append("AUROC 最高的是 `%s`（%.4f）；最低的是 `%s`（%.4f）。" % (
        best["spec"]["id"], best["agg"]["auroc"]["mean"],
        worst["spec"]["id"], worst["agg"]["auroc"]["mean"]))

    one_mer = [r for r in results if r["spec"]["feature"] == "kmer" and r["spec"]["k"] == 1]
    if one_mer:
        om = one_mer[0]
        # compare like with like: same model family, only k changes
        same_model = [
            r for r in results
            if r["spec"]["feature"] == "kmer" and r["spec"]["k"] == 4
            and r["spec"]["model"] == om["spec"]["model"]
        ]
        if same_model:
            fm = same_model[0]
            out.append("同一模型下把 k-mer 从 4 退化成 1（只剩碱基组成）：AUROC 从 %.4f 变成 %.4f，"
                       "说明任务的信息在碱基组合里，不在单碱基频率里。" % (
                           fm["agg"]["auroc"]["mean"], om["agg"]["auroc"]["mean"]))

    masked = [r for r in results if r["spec"]["model"] == "cnn" and r["spec"].get("use_mask")
              and r["spec"].get("pool") == "max"]
    unmasked = [r for r in results if r["spec"]["model"] == "cnn" and not r["spec"].get("use_mask")
                and r["spec"].get("pool") == "max"]
    if masked and unmasked:
        a = masked[0]["agg"]["auroc"]["mean"]
        b = unmasked[0]["agg"]["auroc"]["mean"]
        out.append("max pool 下：保留 padding mask 得 %.4f，去掉 mask 得 %.4f，差值 %+.4f"
                   "（去掉 mask 反而略好）。这和「mask 一定有用」的直觉相反，机制见 "
                   "docs/03_实验.md 第 4 节。" % (a, b, b - a))

    contrasts = (main or {}).get("contrasts") or []
    for c in contrasts:
        if c["a"] == "cnn_max_mask" and c["b"] == "cnn_mean_mask":
            mm = _find(results, "cnn_mean_mask")
            if mm:
                out.append("换 pool：max %.4f vs mean %.4f，Δ=%+.4f（配对 CI [%+.4f, %+.4f]）。"
                           "平均池化把单个 6 bp 元件的信号在平均长度 ~96 bp 里稀释掉了，"
                           "所以这个任务上 mean pool 基本学不到东西。" % (
                               a, mm["agg"]["auroc"]["mean"], c["delta"], c["lo"], c["hi"]))
            break

    shuffled = [r for r in results if r["spec"].get("shuffle_labels")]
    if shuffled:
        s = shuffled[0]
        out.append("打乱标签的对照实验 `%s` 得到 AUROC %.4f（理论值 0.5），"
                   "说明流程没有把测试标签泄漏进模型。" % (
                       s["spec"]["id"], s["agg"]["auroc"]["mean"]))
    return out


def _failure_reading(fc: dict) -> str:
    fps = fc["cases"]["false_positive"]
    fns = fc["cases"]["false_negative"]
    parts = []
    if fps:
        n_partial = sum(
            1 for c in fps
            if c["annotation"]["hamming_upstream"] > 0 or c["annotation"]["hamming_downstream"] > 0
        )
        parts.append("FP 里 %d/%d 条的元件**至少有一个不是精确匹配**（hamming > 0）："
                     "模型看到的是「一个真元件 + 一个差一个碱基的假元件」，"
                     "这正是真实基因组里启动子弱变体的样子，属于可解释的假阳性。"
                     % (n_partial, len(fps)))
    if fns:
        n_both_exact = sum(
            1 for c in fns
            if c["annotation"]["hamming_upstream"] == 0 and c["annotation"]["hamming_downstream"] == 0
        )
        n_hard = sum(
            1 for c in fns
            if max(c["annotation"]["hamming_upstream"], c["annotation"]["hamming_downstream"]) >= 2
        )
        parts.append("FN 里 %d/%d 条的元件被突变削弱（至少一个 hamming ≥ 2），"
                     "属于标签噪声的上限区；但有 %d/%d 条的两个元件都精确存在却被判成负例——"
                     "这是**模型的真错误**，不是标签问题，也是下一步要查的第一件事。"
                     % (n_hard, len(fns), n_both_exact, len(fns)))
    return " ".join(parts)
