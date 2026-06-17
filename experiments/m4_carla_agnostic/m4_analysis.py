#!/usr/bin/env python
"""里程碑④ 阶段C — m4_analysis.py

产出 m4_results_table.md（CARLA drift_excess vs champion vs 内部上界 vs π̂/π，与经典并排）
+ carla_agnostic_report.md（三问答案）。
- 立即可出：经典锚点（m3 已有）= CARLA 需匹配/超过的基准。
- CARLA 分数回传后（run_carla.py 产 results/carla_results.json + scores/CARLA_*/）：自动补全三问。

诊断段用 y_test 仅事后（标定零标签）。复用 m1 f1 / m3 漂移诊断口径。
用法: python m4_analysis.py        （自动检测 CARLA 是否就绪）
      python m4_analysis.py --self-test   （用经典分数当 pseudo-CARLA 验证代码路径）
"""
from __future__ import annotations
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M2 = HERE.parent / "m2_synthetic_calibration"
M3 = HERE.parent / "m3_drift_robust_pi"
SCORES = HERE / "scores"
RESULTS = HERE / "results"
SIG = 0.70
FIXED = ["quantile_90", "quantile_95", "quantile_99", "quantile_99.9", "3sigma", "POT_q1e-2", "POT_q1e-3"]


def agg(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else {"mean": st.mean(xs), "median": st.median(xs),
                                "min": min(xs), "n": len(xs)}


def _ecdf(S):
    srt = np.sort(np.asarray(S, float)); n = len(srt)
    return lambda x: np.searchsorted(srt, np.asarray(x, float), side="right") / n


def classic_anchor():
    """经典底座 m3 drift_excess 的锚点（AUROC≥0.7）：CARLA 要对照的基准。"""
    m1 = json.loads((M1 / "results" / "all_results.json").read_text(encoding="utf-8"))
    m3 = json.loads((M3 / "results" / "m3_all_results.json").read_text(encoding="utf-8"))
    ok = {(r["detector"], r["entity"]): r["orr_known_pi_testq"]
          for r in json.loads((M2 / "analysis" / "oracle_pi_testq.json").read_text(encoding="utf-8"))}
    m1by = {(r["detector"], r["entity"]): r for r in m1}
    rows = []
    for r in m3:
        if r["auroc"] < SIG:
            continue
        k = (r["detector"], r["entity"]); r1 = m1by.get(k)
        if not r1:
            continue
        rows.append({"det": r["detector"], "champion": r1["methods"]["quantile_99"]["orr"],
                     "ceiling": max(r1["methods"][m]["orr"] for m in FIXED), "known_pi": ok.get(k),
                     "drift_excess": r["methods"]["drift_excess"]["orr"],
                     "drift_excess_pir": r["methods"]["drift_excess"]["pi_ratio"],
                     "drift_b": r["methods"]["drift_excess"]["drift_b"]})
    return rows


def carla_rows():
    """CARLA 结果（run_carla.py 产）。无则返回 []。"""
    p = RESULTS / "carla_results.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def drift_diag(scores_root, det, ent, a, b):
    """漂移诊断（用 y_test 仅事后）：校正前后 P(u>0.5|正常)。"""
    cell = Path(scores_root) / det / ent
    if not (cell / "S_test.npy").exists():
        return None
    Sn = np.load(cell / "S_normal.npy"); St = np.load(cell / "S_test.npy")
    y = np.load(cell / "y_test.npy").astype(int)
    F = _ecdf(Sn)
    pre = float((np.clip(F(St), 0, 1)[y == 0] > 0.5).mean())
    post = float((np.clip(F((St - a) / b), 0, 1)[y == 0] > 0.5).mean())
    return {"pre": pre, "post": post, "b": b}


def sim_to_real(scores_root, det, ent):
    """(iii) S_syn vs 真实异常分数 的 u 空间散度（用 y_test 仅诊断）。需 cell 下有 S_syn.npy。"""
    from scipy.stats import wasserstein_distance, ks_2samp
    cell = Path(scores_root) / det / ent
    if not (cell / "S_syn.npy").exists() or not (cell / "S_test.npy").exists():
        return None
    Sn = np.load(cell / "S_normal.npy"); St = np.load(cell / "S_test.npy")
    y = np.load(cell / "y_test.npy").astype(int); Ss = np.load(cell / "S_syn.npy")
    if y.sum() < 5:
        return None
    F = _ecdf(Sn)
    ur = np.clip(F(St[y == 1]), 0, 1); us = np.clip(F(Ss), 0, 1)
    return {"ks": float(ks_2samp(us, ur).statistic), "wass": float(wasserstein_distance(us, ur)),
            "median_u_syn": float(np.median(us)), "median_u_real": float(np.median(ur))}


def write_reports(carla, anchor, scores_root, tag="CARLA"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    a_by = {}
    for r in anchor:
        a_by.setdefault(r["det"], []).append(r)
    # ---- m4_results_table.md ----
    L = [f"# 里程碑④ — {tag} detector-agnostic 结果表\n",
         "> ORR=方法F1÷该检测器自身 Best-F1（检测器内相对回收率，跨粒度可比）。逐窗口(CARLA)/逐点(经典)。",
         "> 两条标尺：内部上界(已知-π)、π̂/π。标定零真实标签。\n",
         "## 0. 经典底座锚点（m3, AUROC≥0.7）= CARLA 要对照的基准\n",
         "| 检测器 | drift_excess median-ORR | π̂/π | champion | 内部上界 | median b |",
         "|---|---|---|---|---|---|"]
    for det, rs in a_by.items():
        L.append(f"| {det} | {agg([r['drift_excess'] for r in rs])['median']:.3f} | "
                 f"{agg([r['drift_excess_pir'] for r in rs])['median']:.2f} | "
                 f"{agg([r['champion'] for r in rs])['median']:.3f} | "
                 f"{agg([r['known_pi'] for r in rs])['median']:.3f} | "
                 f"{agg([r['drift_b'] for r in rs])['median']:.2f} |")
    L.append(f"| **经典合计** | {agg([r['drift_excess'] for r in anchor])['median']:.3f} | "
             f"{agg([r['drift_excess_pir'] for r in anchor])['median']:.2f} | "
             f"{agg([r['champion'] for r in anchor])['median']:.3f} | "
             f"{agg([r['known_pi'] for r in anchor])['median']:.3f} | "
             f"{agg([r['drift_b'] for r in anchor])['median']:.2f} |")
    L.append("")
    if not carla:
        L += ["## 1. CARLA 结果：⏸ 待服务器分数回传\n",
              "服务器跑 `dump_carla_scores.py`(+`dump_carla_synth_scores.py`) → scp 回 `artifacts/carla/<entity>/`",
              "→ 复制到 `experiments/m4_carla_agnostic/scores/CARLA_genias/<entity>/` →",
              "`python run_carla.py --detectors CARLA_genias --entities <...>` → 重跑本脚本即自动补全三问。\n"]
        (HERE / "m4_results_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        # 报告 stub
        (HERE / "carla_agnostic_report.md").write_text(
            "# 里程碑④ — CARLA detector-agnostic 报告\n\n⏸ 待 CARLA 分数回传后自动补全三问"
            "（(i)agnostic (ii)漂移更小? (iii)synth-prior 翻身?）。经典锚点见 m4_results_table.md。\n",
            encoding="utf-8")
        print("[m4] 经典锚点已出；CARLA 待回传。m4_results_table.md / carla_agnostic_report.md (stub) written.")
        return
    # ---- CARLA present: 三问 ----
    csig = [r for r in carla if r["auroc"] >= SIG]
    def cm(method, field="orr"):
        return agg([r["methods"][method][field] for r in csig if method in r["methods"]])
    de = cm("drift_excess"); de_pir = cm("drift_excess", "pi_ratio")
    se = cm("drift_synthEM"); se_pir = cm("drift_synthEM", "pi_ratio")
    champ_cl = agg([r["champion"] for r in anchor])["median"]
    L += [f"## 1. {tag} 结果（AUROC≥0.7, {len(csig)} cells）\n",
          "| 方法 | median-ORR | worst | mean-F1 | π̂/π |", "|---|---|---|---|---|"]
    for m in ["naive_excess", "drift_synthEM", "drift_excess"]:
        a = cm(m);
        if a:
            f1 = cm(m, "f1"); pir = cm(m, "pi_ratio")
            nm = f"**{m}**" if m == "drift_excess" else m
            L.append(f"| {nm} | {a['median']:.3f} | {a['min']:.3f} | {f1['mean']:.4f} | {pir['median']:.2f} |")
    L.append("")
    (HERE / "m4_results_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # 三问报告
    R = [f"# 里程碑④ — {tag} detector-agnostic 报告（三问）\n"]
    # (i)
    R += ["## (i) detector-agnostic：drift_excess 是否同样越 champion、π̂/π 收敛？\n",
          f"- {tag} drift_excess median-ORR={de['median']:.3f}（经典 {agg([r['drift_excess'] for r in anchor])['median']:.3f}）；"
          f"champion(经典)≈{champ_cl:.3f}。{'**越过 champion ✓**' if de['median']>champ_cl+0.02 else '未明显越过'}",
          f"- π̂/π median={de_pir['median']:.2f}（目标 1；经典 {agg([r['drift_excess_pir'] for r in anchor])['median']:.2f}）。",
          f"- **结论**：{'方法在深度检测器上同样成立 → detector-agnostic 第二证据 ✓' if de['median']>champ_cl else '需进一步分析'}\n"]
    # (ii) drift compare
    diags = [drift_diag(scores_root, r["detector"], r["entity"],
                        r["methods"]["drift_excess"]["drift_a"], r["methods"]["drift_excess"]["drift_b"])
             for r in csig]
    diags = [d for d in diags if d]
    R += ["## (ii) 漂移是否更小（vs 经典 b: IForest1.38/LOF7.08/OCSVM2.12; 校正前 P(u>.5|正常) 0.76–0.95）\n"]
    if diags:
        R += [f"- {tag} median b={st.median([d['b'] for d in diags]):.2f}；校正前 P(u>0.5|正常)="
              f"{st.median([d['pre'] for d in diags]):.3f} → 校正后 {st.median([d['post'] for d in diags]):.3f}。",
              f"- **结论**：{tag} 漂移 "
              f"{'更小（深度表示更抗漂移→π̂ 更易估）' if st.median([d['pre'] for d in diags])<0.7 else '相当/不更小'}。\n"]
    else:
        R.append("- ⏸ 缺 CARLA raw 分数做漂移诊断。\n")
    # (iii) synth-prior
    s2r = [sim_to_real(scores_root, r["detector"], r["entity"]) for r in csig]
    s2r = [s for s in s2r if s]
    R += ["## (iii) synth-prior 翻身（真 GenIAS 合成；经典 sim-to-real KS≈0.51, drift_synthEM π̂/π≈0.04 被拖垮）\n"]
    if s2r:
        ks = st.median([s["ks"] for s in s2r])
        R += [f"- {tag} sim-to-real KS median={ks:.3f}（经典≈0.51）→ "
              f"{'GenIAS 合成更逼真 ✓' if ks<0.4 else '仍显著'}。",
              f"- drift_synthEM median-ORR={se['median']:.3f}, π̂/π={se_pir['median']:.2f}"
              f"（经典 0.366 / 0.04）→ {'synth-prior 翻身（不再被拖垮）✓' if se and se['median']>de['median']-0.05 else '仍逊于 drift_excess'}。",
              f"- **结论**：GenIAS 价值实锤 = {'成立（逼真合成救活 synth-prior）' if s2r and ks<0.4 else '有限/未翻身'}。\n"]
    else:
        R.append("- ⏸ 缺 CARLA S_syn（dump_carla_synth_scores.py 回传后补）。\n")
    R += ["## 推荐下一步\n",
          "- 若 (i) 成立：detector-agnostic 双证据齐（经典+深度）。",
          "- 若 (ii) 漂移仍在：回头攻非仿射漂移校正（m3 残留 0.21 差距）。",
          "- 若 (iii) 翻身：GenIAS 逼真度是 synth-prior 路线的关键；否则 drift_excess(无合成先验)是更稳的主力。",
          "- UCR/SWAN 验 π 极端仍 DATA-BLOCKED（DATA_REQUEST.md）。"]
    (HERE / "carla_agnostic_report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print(f"[m4] CARLA 三问报告已出 -> m4_results_table.md, carla_agnostic_report.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    anchor = classic_anchor()
    if args.self_test:
        # 用经典 IForest 当 pseudo-CARLA，验证报告代码路径（含三问分支）跑通
        m3 = json.loads((M3 / "results" / "m3_all_results.json").read_text(encoding="utf-8"))
        fake = [r for r in m3 if r["detector"] == "IForest"]
        for r in fake:  # 补 champion 字段供报告用
            r["champion"] = next((x["champion"] for x in anchor if False), 0.637)
        write_reports(fake, anchor, str(M1 / "scores"), tag="pseudoCARLA(IForest自测)")
        print("[self-test] 报告代码路径跑通（pseudo-CARLA=IForest 经典分数）。")
        return 0
    carla = carla_rows()
    write_reports(carla, anchor, str(SCORES), tag="CARLA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
