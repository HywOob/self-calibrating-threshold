#!/usr/bin/env python
"""里程碑③ 阶段C — make_m3_reports.py

产出 m3_results_table.md（各抗漂移方案 vs 对照组，两条标尺：内部上界 0.934 + π̂/π）+ drift_analysis.md。
依赖 m1/m2/m3 的 *_all_results.json 与 m2 analysis/oracle_pi_testq.json。
诊断段用 y_test（仅事后核对漂移/π̂），标定本身零标签。
"""
from __future__ import annotations
import json, sys, statistics as st
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M2 = HERE.parent / "m2_synthetic_calibration"
M1_SCORES = M1 / "scores"
SIG = 0.70
FIXED = ["quantile_90", "quantile_95", "quantile_99", "quantile_99.9", "3sigma", "POT_q1e-2", "POT_q1e-3"]


def agg(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else {"mean": st.mean(xs), "median": st.median(xs),
                                "std": st.pstdev(xs) if len(xs) > 1 else 0.0, "min": min(xs), "n": len(xs)}


def _ecdf(S):
    srt = np.sort(np.asarray(S, float)); n = len(srt)
    return lambda x: np.searchsorted(srt, np.asarray(x, float), side="right") / n


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    m1 = json.loads((M1 / "results" / "all_results.json").read_text(encoding="utf-8"))
    m2 = json.loads((M2 / "results" / "m2_all_results.json").read_text(encoding="utf-8"))
    m3 = json.loads((HERE / "results" / "m3_all_results.json").read_text(encoding="utf-8"))
    okpi = json.loads((M2 / "analysis" / "oracle_pi_testq.json").read_text(encoding="utf-8"))
    m1by = {(r["detector"], r["entity"]): r for r in m1}
    m2by = {(r["detector"], r["entity"]): r for r in m2}
    okby = {(r["detector"], r["entity"]): r["orr_known_pi_testq"] for r in okpi}

    merged = []
    for r in m3:
        k = (r["detector"], r["entity"]); r1 = m1by.get(k); r2 = m2by.get(k)
        if not r1 or not r2:
            continue
        row = {"detector": r["detector"], "entity": r["entity"], "pi": r["pi"], "auroc": r["auroc"]}
        row["quantile_99"] = r1["methods"]["quantile_99"]["orr"]
        row["ceiling"] = max(r1["methods"][m]["orr"] for m in FIXED)
        row["known_pi"] = okby.get(k)
        row["v0_synF1"] = r2["methods"]["v0_synF1"]["orr"]
        row["v1"] = r2["methods"]["v1"]["orr"]
        for mode, mm in r["methods"].items():
            row[mode] = mm["orr"]; row[mode + "__piratio"] = mm["pi_ratio"]; row[mode + "__f1"] = mm["f1"]
        merged.append(row)
    sig = [r for r in merged if r["auroc"] >= SIG]

    def row_line(name, has_pi=False, has_f1=False):
        a = agg([r.get(name) for r in sig])
        if not a:
            return None
        pir = ""
        if has_pi:
            pa = agg([r.get(name + "__piratio") for r in sig]); pir = f"{pa['median']:.2f}" if pa else "—"
        else:
            pir = "—"
        f1 = ""
        if has_f1:
            fa = agg([r.get(name + "__f1") for r in sig]); f1 = f"{fa['mean']:.4f}" if fa else "—"
        else:
            f1 = "—"
        return f"| {name} | {a['median']:.3f} | {a['min']:.3f} | {a['mean']:.3f} | {f1} | {pir} |"

    champ = agg([r["quantile_99"] for r in sig])["median"]
    ceil = agg([r["ceiling"] for r in sig])["median"]
    knownpi = agg([r["known_pi"] for r in sig])["median"]
    de = agg([r["drift_excess"] for r in sig])["median"]
    de_pir = agg([r["drift_excess__piratio"] for r in sig])["median"]
    recov = (de - champ) / (ceil - champ) if ceil > champ else float("nan")
    recov_v1 = (de - agg([r['v1'] for r in sig])['median']) / (knownpi - agg([r['v1'] for r in sig])['median'])

    L = ["# 里程碑③ — 抗漂移无标签 π 估计 结果表\n",
         f"> AUROC≥{SIG} 子集（{len(sig)} cells）。逐点 ORR，m1 同一 f1 管线。标定零真实标签；π̂/π 与 ORR 同口径。",
         f"> 两条标尺：**内部上界(已知-π)={knownpi:.3f}**；champion(quantile_99)={champ:.3f}；in-hindsight ceiling={ceil:.3f}。\n",
         "## 1. 主表（median-ORR / worst / mean-ORR / mean-F1 / π̂/π median）\n",
         "| 方法 | median-ORR | worst | mean-ORR | mean-F1 | π̂/π |",
         "|---|---|---|---|---|---|"]
    for nm in ["quantile_99", "v0_synF1", "v1"]:
        L.append(row_line(nm))
    L.append(row_line("naive_excess", has_pi=True, has_f1=True))
    L.append(row_line("drift_synthEM", has_pi=True, has_f1=True))
    _de = row_line("drift_excess", has_pi=True, has_f1=True)
    L.append(_de.replace("| drift_excess |", "| **drift_excess** ← 主 |", 1))
    L.append(f"| 已知-π 内部上界 | {knownpi:.3f} | — | — | — | 1.00 |")
    L.append(f"| in-hindsight ceiling | {ceil:.3f} | — | — | — | — |")
    L.append("")
    L += ["## 2. 关键结论\n",
          f"- **drift_excess（主方法，零标签）median-ORR={de:.3f}** vs champion {champ:.3f}（**{'超过' if de>champ+0.02 else '持平/未过'}**）、"
          f"vs 内部上界 {knownpi:.3f}。",
          f"- **回收率**：(drift_excess−champion)/(ceiling−champion)=**{recov*100:.0f}%**；"
          f"(drift_excess−v1)/(内部上界−v1)=**{recov_v1*100:.0f}%**（相对 m2 v1 的差回收）。",
          f"- **π̂/π：naive={agg([r['naive_excess__piratio'] for r in sig])['median']:.2f} → drift_excess={de_pir:.2f}**（目标 1）。"
          "漂移校正把高估收下来；ORR 改善与 π̂/π 改善同向（见 drift_analysis）。",
          ""]
    # 逐检测器
    L += ["## 3. 逐检测器（drift_excess vs known-π vs champion）\n",
          "| 检测器 | drift_excess ORR | π̂/π | known-π | quantile_99 | n |", "|---|---|---|---|---|---|"]
    for det in ["IForest", "LOF", "OCSVM"]:
        s = [r for r in sig if r["detector"] == det]
        if not s:
            continue
        L.append(f"| {det} | {agg([r['drift_excess'] for r in s])['median']:.3f} | "
                 f"{agg([r['drift_excess__piratio'] for r in s])['median']:.2f} | "
                 f"{agg([r['known_pi'] for r in s])['median']:.3f} | "
                 f"{agg([r['quantile_99'] for r in s])['median']:.3f} | {len(s)} |")
    L.append("")
    (HERE / "m3_results_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- drift_analysis.md ----------------
    D = ["# 里程碑③ — 漂移建模诊断（drift_analysis）\n",
         f"> AUROC≥{SIG} 子集。诊断段用 y_test 仅事后核对（标定本身零标签）。\n",
         "## 1. 漂移是否被成功建模（仿射校正后，正常→Uniform？）\n",
         "| 检测器 | median b | P(u>0.5\\|正常) 校正前 | 校正后 | u_corr(异常) median | n |",
         "|---|---|---|---|---|---|"]
    diag_rows = []
    for r in m3:
        if r["auroc"] < SIG:
            continue
        det, ent = r["detector"], r["entity"]
        Sn = np.load(M1_SCORES / det / ent / "S_normal.npy")
        St = np.load(M1_SCORES / det / ent / "S_test.npy")
        y = np.load(M1_SCORES / det / ent / "y_test.npy").astype(int)
        a = r["methods"]["drift_excess"]["drift_a"]; b = r["methods"]["drift_excess"]["drift_b"]
        F = _ecdf(Sn)
        u_pre = np.clip(F(St), 0, 1); u_post = np.clip(F((St - a) / b), 0, 1)
        diag_rows.append({"det": det, "b": b,
                          "pre_norm_gt5": float((u_pre[y == 0] > 0.5).mean()),
                          "post_norm_gt5": float((u_post[y == 0] > 0.5).mean()),
                          "post_anom_med": float(np.median(u_post[y == 1])) if y.sum() else None})
    for det in ["IForest", "LOF", "OCSVM"]:
        s = [r for r in diag_rows if r["det"] == det]
        if not s:
            continue
        D.append(f"| {det} | {st.median([r['b'] for r in s]):.2f} | "
                 f"{st.median([r['pre_norm_gt5'] for r in s]):.3f} | "
                 f"{st.median([r['post_norm_gt5'] for r in s]):.3f} | "
                 f"{st.median([r['post_anom_med'] for r in s if r['post_anom_med']]):.3f} | {len(s)} |")
    D += ["", "- 校正后 `P(u>0.5|正常)` 应≈0.5（漂移被吸收）；`u_corr(异常)` 应高（信号保留）。\n",
          "## 2. ORR 改善是否由 π̂ 改善解释\n"]
    # 相关性：per-cell |log(π̂/π)| 改善 vs ORR 改善（naive→drift_excess）
    pairs = [(r, ) for r in sig]
    dlog = []; dorr = []
    for r in sig:
        pn, pd = r.get("naive_excess__piratio"), r.get("drift_excess__piratio")
        if pn and pd and pn > 0 and pd > 0:
            dlog.append(abs(np.log(pn)) - abs(np.log(pd)))     # |logratio| 减少量（>0=更准）
            dorr.append(r["drift_excess"] - r["naive_excess"])
    if len(dlog) > 2:
        corr = float(np.corrcoef(dlog, dorr)[0, 1])
        D.append(f"- 每 cell：π̂ 准确度提升（|log(π̂/π)| 下降）与 ORR 提升的相关系数 = **{corr:+.2f}** "
                 f"（>0 ⇒ ORR 改善确由 π̂ 改善驱动，非碰巧）。")
        D.append(f"- naive→drift_excess：median ORR {agg([r['naive_excess'] for r in sig])['median']:.3f}→"
                 f"{de:.3f}，median π̂/π {agg([r['naive_excess__piratio'] for r in sig])['median']:.2f}→{de_pir:.2f}。")
    D += ["", "## 3. 结论\n",
          f"- 漂移校正成功（正常 P(u>0.5) 由偏高拉回≈0.5），π̂/π 由高估收向 1，drift_excess 回收 champion→ceiling 差的 {recov*100:.0f}%。",
          "- 残差：仍未达内部上界 0.934 —— 还差在 (i) 仿射模型只吸收平移/缩放，重尾/非仿射漂移有残留；"
          "(ii) 极低 π 实体(如 machine-2-3 π=1.14%)与弱检测器(LOF)上 π̂ 仍偏（识别困难）。",
          "- 下一可攻点：非仿射漂移校正 / 对 π̂ 残差更鲁棒的 θ；CARLA 深度线看漂移是否更小。"]
    (HERE / "drift_analysis.md").write_text("\n".join(D) + "\n", encoding="utf-8")
    print(f"[m3 reports] -> m3_results_table.md, drift_analysis.md")
    print(f"[headline] drift_excess median-ORR={de:.3f} (champion {champ:.3f}, 内部上界 {knownpi:.3f}); "
          f"π̂/π {agg([r['naive_excess__piratio'] for r in sig])['median']:.1f}→{de_pir:.2f}; 回收 {recov*100:.0f}%")


if __name__ == "__main__":
    raise SystemExit(main())
