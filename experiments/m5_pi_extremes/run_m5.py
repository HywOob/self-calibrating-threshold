#!/usr/bin/env python
"""里程碑⑤ — run_m5.py：UCR/SWAN 上跑 oracle-gap 基线 + drift_excess（复用 m1–m3，不另写）

复用：oracle_gap.{f1_at_threshold,oracle_best_f1,theta_quantile,theta_3sigma,theta_pot,random_thresholds_f1}
      drift_robust_pi.calibrate（naive_excess / drift_excess；SWAN 高π 用自适应 p_hi 守卫）。
★隔离：标定全走 m3 calibrate（签名禁 y_test）；y_test 仅事后 F1/ORR + 诊断 π̂/π。
两条标尺：内部上界(已知-π θ=Q₍₁₋π₎(S_test))、π̂/π；每数据集各自重算。

用法: python run_m5.py        （扫 scores/ 自动按 meta.dataset 分组出表）
      python run_m5.py --self-test   （隔离断言）
"""
from __future__ import annotations
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M3 = HERE.parent / "m3_drift_robust_pi"
SCORES = HERE / "scores"
RESULTS = HERE / "results"
sys.path.insert(0, str(M1)); sys.path.insert(0, str(M3))
from oracle_gap import (f1_at_threshold, oracle_best_f1, theta_quantile,   # noqa: E402
                        theta_3sigma, theta_pot, random_thresholds_f1)
from drift_robust_pi import calibrate, selfcheck                            # noqa: E402

FIXED = [("quantile_90", lambda Sn: theta_quantile(Sn, 0.90)),
         ("quantile_95", lambda Sn: theta_quantile(Sn, 0.95)),
         ("quantile_99", lambda Sn: theta_quantile(Sn, 0.99)),
         ("quantile_99.9", lambda Sn: theta_quantile(Sn, 0.999)),
         ("3sigma", theta_3sigma),
         ("POT_q1e-2", lambda Sn: theta_pot(Sn, 1e-2)[0]),
         ("POT_q1e-3", lambda Sn: theta_pot(Sn, 1e-3)[0])]
SIG = 0.70


def swan_aware_drift(S_normal, S_test):
    """SWAN 高π 守卫（m5/PLAN §2）：先 naive 出粗 π̂₀ → p_hi=min(0.5,0.7·(1−π̂₀))；π̂₀≥0.45 退深低位 [0.05,0.30]。"""
    pi0 = calibrate(S_normal, S_test, mode="naive_excess")["pi_hat"]
    if pi0 >= 0.45:
        p_lo, p_hi = 0.05, 0.30
    else:
        p_lo, p_hi = 0.10, min(0.5, 0.7 * (1.0 - pi0))
    cal = calibrate(S_normal, S_test, mode="drift_excess", drift_p_lo=p_lo, drift_p_hi=p_hi)
    cal["p_lo"], cal["p_hi"], cal["pi0_rough"] = p_lo, p_hi, pi0
    return cal


def eval_cell(cell):
    Sn = np.load(cell / "S_normal.npy"); St = np.load(cell / "S_test.npy")
    y = np.load(cell / "y_test.npy").astype(int)
    meta = json.load(open(cell / "meta.json", encoding="utf-8"))
    orc, _ = oracle_best_f1(St, y); au = float(roc_auc_score(y, St)); pi = float(y.mean())
    def orr(theta): return (f1_at_threshold(St, y, theta)["f1"] / orc) if orc > 0 else 0.0
    fixed = {nm: orr(fn(Sn)) for nm, fn in FIXED}
    champion = fixed["quantile_99"]
    ceiling = max(fixed.values())
    known_pi = orr(float(np.quantile(St, np.clip(1 - pi, 0.5, 0.999999))))   # 标尺A 内部上界
    naive = calibrate(Sn, St, mode="naive_excess")                           # 消融（无去漂移）
    drift = swan_aware_drift(Sn, St)                                         # 主（去漂移+守卫，m3默认窗）
    # 高π 替代基线：深窄低分位窗 p∈[0.05,0.10]（m5/PLAN §2，诊断证明高π下显著回收）
    narrow = calibrate(Sn, St, mode="drift_excess", drift_p_lo=0.05, drift_p_hi=0.10)
    return {"dataset": meta["dataset"], "detector": meta["detector"], "entity": meta["entity"],
            "pi": pi, "auroc": au, "oracle_f1": orc,
            "champion": champion, "ceiling": ceiling, "known_pi": known_pi,
            "naive_orr": orr(naive["theta"]), "naive_piratio": (naive["pi_hat"]/pi if pi>0 else None),
            "drift_orr": orr(drift["theta"]), "drift_piratio": (drift["pi_hat"]/pi if pi>0 else None),
            "narrow_orr": orr(narrow["theta"]), "narrow_piratio": (narrow["pi_hat"]/pi if pi>0 else None),
            "drift_phi": drift["p_hi"], "drift_pi0": drift["pi0_rough"], "drift_pihat": drift["pi_hat"]}


def agg(xs):
    xs=[x for x in xs if x is not None]
    return None if not xs else {"median": st.median(xs), "min": min(xs), "mean": st.mean(xs), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
    selfcheck()
    if args.self_test:
        print("[m5] isolation selfcheck passed."); return 0
    cells = [c for det in SCORES.glob("*") if det.is_dir() for c in det.glob("*") if (c/"S_test.npy").exists()]
    res = [eval_cell(c) for c in cells]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS/"m5_all_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    by_ds={}
    for r in res: by_ds.setdefault(r["dataset"],[]).append(r)

    ROWS=[("champion","quantile_99"),("ceiling","ceiling(事后)"),("known_pi","known-π(内部上界A)"),
          ("naive_orr","naive_excess(消融)"),("drift_orr","drift_excess(m3默认窗)"),
          ("narrow_orr","drift_narrow(深窄窗,高π替代)")]
    PIR={"naive_orr":"naive_piratio","drift_orr":"drift_piratio","narrow_orr":"narrow_piratio"}
    def line(rs,key):
        a=agg([r[key] for r in rs])
        if not a: return "—/—/—"
        s=f"{a['median']:.3f}/{a['min']:.3f}"
        if key in PIR:
            pa=agg([r[PIR[key]] for r in rs]); s+=f" (π̂/π={pa['median']:.2f})" if pa else ""
        return s
    # SMD 参照（m3）
    try:
        m3=json.loads((M3/"results"/"m3_all_results.json").read_text(encoding="utf-8"))
        smd_sig=[r for r in m3 if r["auroc"]>=SIG]
        smd_de=agg([r["methods"]["drift_excess"]["orr"] for r in smd_sig])["median"]
        smd_pir=agg([r["methods"]["drift_excess"]["pi_ratio"] for r in smd_sig])["median"]
    except Exception: smd_de=smd_pir=None

    L=["# 里程碑⑤ — UCR/SWAN π 极端普适性 结果表\n",
       "> ORR=方法F1÷该数据集自身 Best-F1；AUROC≥0.7 子集；median/worst（标尺B π̂/π）。标定零真实标签。",
       f"> 参照 SMD(m3, π 0.4–16%)：drift_excess median-ORR={smd_de:.3f}, π̂/π={smd_pir:.2f}。\n",
       "| 数据集(π) | n(AUROC≥.7) | "+" | ".join(l for _,l in ROWS)+" |",
       "|---|---|"+"---|"*len(ROWS)]
    print(f"\n[m5] {len(res)} cells; datasets={list(by_ds)}")
    summary={}
    for ds,rs in by_ds.items():
        sig=[r for r in rs if r["auroc"]>=SIG]; use=sig if sig else rs
        pim=st.median([r['pi'] for r in rs])
        L.append(f"| {ds}({100*pim:.2f}%) | {len(sig)}/{len(rs)} | "+" | ".join(line(use,k) for k,_ in ROWS)+" |")
        summary[ds]={"n_sig":len(sig),"n":len(rs),"pi_median":pim,
                     **{k:agg([r[k] for r in use]) for k,_ in ROWS}}
        print(f"\n=== {ds} (n={len(rs)}, AUROC≥{SIG} n={len(sig)}, π med={pim:.4f}) ===")
        for k,lab in ROWS:
            print(f"  {lab:26s} {line(use,k)}")
    (HERE/"m5_results_table.md").write_text("\n".join(L)+"\n",encoding="utf-8")
    # 注：pi_extremes_report.md 为人工策展的分析文（数字以本表为准），不在此自动覆盖。
    print(f"\n[m5] table -> m5_results_table.md ; 分析见人工策展 pi_extremes_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
