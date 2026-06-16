#!/usr/bin/env python
"""里程碑① 阶段C — make_table.py

读 results/all_results.json，产出 oracle_gap_table.md：
  - machine-2-3 主表（行=方法，列=θ/F1/ORR per 检测器 + 不变量栏）
  - 跨实体聚合（每检测器每方法 ORR 的 mean/median/std/worst over 实体）
  - 诚实分析：可部署的"单一固定规则"(deployable champion) vs "事后挑最好"(in-hindsight ceiling)
  - ORR–π 关系（固定分位只在 π 匹配时有效的证据）
  - 不变量汇总 + 自动 go/no-go 结论 + 推荐下一步
"""
from __future__ import annotations
import json
import sys
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "all_results.json"
OUT = HERE / "oracle_gap_table.md"

SIMPLE = ["quantile_90", "quantile_95", "quantile_99", "quantile_99.9",
          "3sigma", "POT_q1e-2", "POT_q1e-3"]
ALLM = ["oracle_bestF1"] + SIMPLE + ["random"]
SIGNAL_AUROC = 0.70  # 检测器"有判别力"门槛（ORR 在弱检测器上无意义）


def agg(xs):
    xs = list(xs)
    if not xs:
        return None
    return {"mean": st.mean(xs), "median": st.median(xs),
            "std": (st.pstdev(xs) if len(xs) > 1 else 0.0),
            "min": min(xs), "max": max(xs), "n": len(xs)}


def fmt(x, p=4):
    return f"{x:.{p}f}" if isinstance(x, (int, float)) else str(x)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    detectors = sorted({r["detector"] for r in res})
    entities = sorted({r["entity"] for r in res})
    by = {(r["detector"], r["entity"]): r for r in res}

    L = []
    L.append("# 里程碑① — oracle-gap 表（SCT go/no-go）\n")
    L.append("> 底座：classic 无监督检测器（IForest/LOF/OCSVM），SMD。详见 PLAN.md。")
    L.append("> ORR = F1(method)/F1(Best-F1 oracle)。所有方法共用同一 θ→F1 管线（复刻 pr_evaluate），仅 θ 来源不同。")
    L.append(f"> 覆盖：{len(detectors)} 检测器 × {len(entities)} SMD 实体 = {len(res)} 个 (检测器,实体)。\n")

    # ---------- 不变量汇总 ----------
    bad_inv = [f"{r['detector']}/{r['entity']}" for r in res
               if not (r["invariant_auroc_constant_across_methods"]
                       and r["invariant_aupr_constant_across_methods"])]
    bad_orc = [f"{r['detector']}/{r['entity']}" for r in res
               if not r["oracle_consistent_with_shared_pipeline"]]
    bad_dir = [f"{r['detector']}/{r['entity']}" for r in res
               if not r["direction_ok_auroc_ge_0.5"]]
    L.append("## 0. 不变量自检（管线没串味的证明）\n")
    L.append(f"- **AUROC/AUPR 跨所有取阈值方法逐位相等**（应恒等，因所有方法共享同一 S_test/y_test）："
             f"{'全部一致 ✓' if not bad_inv else '❌ ' + ', '.join(bad_inv)}")
    L.append(f"- **oracle 与共用 f1_at_threshold 管线一致**（best_thr 经共用管线复现 oracle F1，容差 1e-6）："
             f"{'全部一致 ✓' if not bad_orc else '❌ ' + ', '.join(bad_orc)}")
    L.append(f"- **分数方向正确**（AUROC≥0.5，越大越异常）："
             f"{'全部正确 ✓' if not bad_dir else '⚠ 方向异常: ' + ', '.join(bad_dir)}")
    L.append("")

    # ---------- 主表：machine-2-3 ----------
    L.append("## 1. 主表 — machine-2-3（与文档主实体一致；π=1.14%）\n")
    m23 = {d: by.get((d, "machine-2-3")) for d in detectors if (d, "machine-2-3") in by}
    if m23:
        hdr = "| 方法 | " + " | ".join(f"{d} θ / F1 / ORR" for d in m23) + " |"
        L.append(hdr)
        L.append("|" + "---|" * (len(m23) + 1))
        for name in ALLM:
            cells = []
            for d, r in m23.items():
                m = r["methods"][name]
                th = m["theta"] if isinstance(m["theta"], str) else f"{m['theta']:.4g}"
                cells.append(f"{th} / {m['f1']:.4f} / {m['orr']:.3f}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
        for d, r in m23.items():
            L.append(f"- **{d}**: oracleF1={r['oracle_f1']:.4f}, AUROC={r['auroc']:.4f}, "
                     f"AUPR={r['aupr']:.4f}, 参考 best-F1(classic_results.md)={r['ref_bestF1_classic_results_md']}")
        L.append("")

    # ---------- 跨实体聚合：每检测器每方法 ----------
    L.append("## 2. 跨实体聚合（每检测器每方法 ORR over 全部实体）\n")
    L.append("ORR 统计 = mean±std (median; worst=min) over 实体。**worst-case 与 std 是稳健性的关键。**\n")
    # 同时给"仅 AUROC≥0.70（检测器有信号）子集"的聚合
    for subset_name, pred in [("全部实体", lambda r: True),
                              (f"仅 AUROC≥{SIGNAL_AUROC} 子集", lambda r: r["auroc"] >= SIGNAL_AUROC)]:
        L.append(f"### 2.x {subset_name}\n")
        L.append("| 检测器 | 方法 | mean ORR | median | std | worst(min) | n实体 |")
        L.append("|---|---|---|---|---|---|---|")
        for d in detectors:
            rows = [by[(d, e)] for e in entities if (d, e) in by and pred(by[(d, e)])]
            for name in SIMPLE + ["random"]:
                a = agg(r["methods"][name]["orr"] for r in rows)
                if a:
                    L.append(f"| {d} | {name} | {a['mean']:.3f} | {a['median']:.3f} | "
                             f"{a['std']:.3f} | {a['min']:.3f} | {a['n']} |")
        L.append("")

    # ---------- 诚实分析：deployable champion vs in-hindsight ceiling ----------
    L.append("## 3. 诚实分析 — 可部署固定规则 vs 事后挑最好\n")
    L.append("> ⚠️ 关键陷阱：固定分位（如 99%）只在 **π 恰好匹配** 时逼近 oracle。一个真正可部署的无标签方法"
             "必须**先验固定一条规则**（不能看 π / 标签事后挑分位）。下面区分两者：\n")
    L.append("- **deployable champion**：对每个检测器，选 *跨实体平均 ORR 最高的单一固定规则*（一条规则打全 benchmark）——这是诚实可部署的简单法上限。")
    L.append("- **in-hindsight ceiling**：对每个实体，*事后挑该实体最好的简单规则* 的 ORR（偷偷用了 π/标签）——简单法的乐观天花板。\n")
    summary_rows = []
    L.append("| 检测器 | 子集 | deployable champion(规则) | champion mean/median/worst ORR | in-hindsight ceiling mean/median/worst | oracleF1 mean |")
    L.append("|---|---|---|---|---|---|")
    for d in detectors:
        for subset_name, pred in [("all", lambda r: True),
                                  (f"AUROC≥{SIGNAL_AUROC}", lambda r: r["auroc"] >= SIGNAL_AUROC)]:
            rows = [by[(d, e)] for e in entities if (d, e) in by and pred(by[(d, e)])]
            if not rows:
                continue
            # champion: 跨实体 mean ORR 最高的固定规则
            champ = max(SIMPLE, key=lambda nm: st.mean([r["methods"][nm]["orr"] for r in rows]))
            champ_orr = [r["methods"][champ]["orr"] for r in rows]
            ca = agg(champ_orr)
            # ceiling: per-entity max over simple
            ceil_orr = [max(r["methods"][nm]["orr"] for nm in SIMPLE) for r in rows]
            cea = agg(ceil_orr)
            of1 = agg([r["oracle_f1"] for r in rows])
            L.append(f"| {d} | {subset_name} | {champ} | "
                     f"{ca['mean']:.3f}/{ca['median']:.3f}/{ca['min']:.3f} | "
                     f"{cea['mean']:.3f}/{cea['median']:.3f}/{cea['min']:.3f} | {of1['mean']:.3f} |")
            if subset_name.startswith("AUROC"):
                summary_rows.append({"detector": d, "champ": champ,
                                     "champ_mean": ca["mean"], "champ_median": ca["median"],
                                     "champ_worst": ca["min"], "ceil_median": cea["median"],
                                     "ceil_worst": cea["min"], "n": ca["n"], "of1": of1["mean"]})
    L.append("")

    # ---------- ORR–π 关系 ----------
    L.append("## 4. ORR–π 关系（固定分位为何不可部署的证据）\n")
    L.append("每实体：π、各检测器 oracle 选到的最佳固定分位类规则。看 best-fixed-rule 随 π 漂移。\n")
    L.append("| entity | π% | IForest best-rule | LOF best-rule | OCSVM best-rule |")
    L.append("|---|---|---|---|---|")
    for e in entities:
        cells = []
        pi = None
        for d in ["IForest", "LOF", "OCSVM"]:
            r = by.get((d, e))
            if r is None:
                cells.append("—"); continue
            pi = r["pi"]
            best = max(SIMPLE, key=lambda nm: r["methods"][nm]["orr"])
            cells.append(f"{best}({r['methods'][best]['orr']:.2f})")
        L.append(f"| {e} | {100*pi:.2f} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------- go/no-go ----------
    L.append("## 5. 自动 go/no-go 结论\n")
    # 以 AUROC≥门槛子集的 deployable champion 为准
    champ_medians = [s["champ_median"] for s in summary_rows]
    champ_worsts = [s["champ_worst"] for s in summary_rows]
    ceil_medians = [s["ceil_median"] for s in summary_rows]
    overall_champ_median = st.median(champ_medians) if champ_medians else float("nan")
    overall_champ_worst = min(champ_worsts) if champ_worsts else float("nan")
    overall_ceil_median = st.median(ceil_medians) if ceil_medians else float("nan")
    L.append(f"- 各检测器 deployable-champion 的 median-ORR（AUROC≥{SIGNAL_AUROC} 子集）："
             + ", ".join(f"{s['detector']}={s['champ_median']:.3f}(规则{s['champ']},worst={s['champ_worst']:.3f})"
                         for s in summary_rows))
    L.append(f"- **跨检测器：deployable-champion median-ORR ≈ {overall_champ_median:.3f}，worst-case ≈ {overall_champ_worst:.3f}**")
    L.append(f"- 对比 in-hindsight ceiling median-ORR ≈ {overall_ceil_median:.3f}（偷看 π 才能达到）\n")

    GO = (overall_champ_median < 0.90) or (overall_champ_worst < 0.70)
    verdict = "GO（进里程碑②）" if GO else "NO-GO / 缩小 claim"
    L.append(f"### 判据与结论：**{verdict}**\n")
    L.append("- 判据：可部署单一固定规则的 *跨检测器 median-ORR ≥0.90 且 worst-case≥0.70* → gap 小（no-go）；否则 gap 大（go）。")
    if GO:
        L.append(f"- 结论：median-ORR={overall_champ_median:.3f}"
                 f"{'<0.90' if overall_champ_median<0.90 else ''}"
                 f"，worst-case={overall_champ_worst:.3f}"
                 f"{'<0.70' if overall_champ_worst<0.70 else ''} → **gap 大 / 简单法不稳 → GO**。")
        L.append("- 即便事后挑最好的简单规则（ceiling，偷看 π），跨检测器 median 也只 ≈ "
                 f"{overall_ceil_median:.3f}，且可部署规则远低于此 → 自适应、无标签选 θ 有明确价值空间。")
    else:
        L.append(f"- 结论：median-ORR={overall_champ_median:.3f}≥0.90 且 worst-case={overall_champ_worst:.3f}≥0.70 "
                 "→ 简单法已逼近 oracle → SCT 边际价值有限，建议缩小 claim 或换更难的底座/数据集再判。")
    L.append("")
    L.append("### 稳健性与推荐下一步（别在 n=1 上拍死）")
    L.append(f"- 已覆盖 SMD {len(entities)} 实体 × {len(detectors)} 检测器（n={len(res)}），非单点结论。")
    L.append("- π 在 SMD 内已跨 ~0.4%→16%，固定分位规则的 best-rule 随 π 明显漂移（见 §4）→ 支撑"
             "\"固定规则不可跨 π 部署\"。")
    L.append("- 推荐：若进②，先在 SMD 上做 v0/v1，并补 **1–2 个 π 更极端的数据集**（UCR π≈0.6% / SWAN π≈32.6%）"
             "验证 π 鲁棒性；CARLA 底座待有 GPU 时再补（验证 detector-agnostic）。")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[make_table] -> {OUT}")
    print(f"[verdict] {verdict}  (champ median-ORR={overall_champ_median:.3f}, worst={overall_champ_worst:.3f}, "
          f"ceiling median={overall_ceil_median:.3f})")
    # 同时落 JSON 供回溯
    (HERE / "results" / "verdict_summary.json").write_text(json.dumps({
        "verdict": "GO" if GO else "NO-GO",
        "overall_champ_median_orr": overall_champ_median,
        "overall_champ_worst_orr": overall_champ_worst,
        "overall_ceiling_median_orr": overall_ceil_median,
        "per_detector": summary_rows,
        "n_cells": len(res), "n_entities": len(entities), "detectors": detectors,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
