#!/usr/bin/env python
"""里程碑② 阶段B/C — analysis.py（★诊断阶段：此处允许用 y_test，仅事后分析）

四项必做分析（PLAN.md §5）：
  1. sim-to-real gap：S_syn 分布 vs 真实异常分数分布(S_test[y_test==1])，PIT(u)空间散度(Wasserstein/KS)。
  2. v1 估计准确性：v1 无标签估的 π̂ vs 真实 π；P̂_anom 位置 vs 真实异常位置。
  3. 泄漏消融：held-out 合成 vs train-fold 合成 标定的 θ/ORR 差异。
  4. π 鲁棒性：v0/v1 跨 28 实体的 ORR 方差/worst vs 最佳固定规则；ORR–π 关系。

用法: python analysis.py
"""
from __future__ import annotations

import json
import sys
import statistics as st
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance, ks_2samp

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M1_SCORES = M1 / "scores"
SYNTH = HERE / "synth"
RESULTS = HERE / "results"
ANALYSIS = HERE / "analysis"
sys.path.insert(0, str(M1))
sys.path.insert(0, str(HERE))
from oracle_gap import f1_at_threshold, oracle_best_f1   # noqa: E402
import synth_calibration as sc                            # noqa: E402

SIGNAL_AUROC = 0.70


def _ecdf(S_normal):
    srt = np.sort(np.asarray(S_normal, dtype=np.float64)); n = len(srt)
    return lambda x: np.searchsorted(srt, np.asarray(x, float), side="right") / n


def cells():
    dets = ["IForest", "LOF", "OCSVM"]
    ents = sorted({p.name for p in (SYNTH / "IForest").glob("*") if p.is_dir()}) \
        if (SYNTH / "IForest").exists() else []
    for e in ents:
        for d in dets:
            if (SYNTH / d / e / "S_syn_subanomaly_heldout.npy").exists():
                yield d, e


def load_cell(det, ent):
    c = M1_SCORES / det / ent
    return (np.load(c / "S_normal.npy"), np.load(c / "S_test.npy"),
            np.load(c / "y_test.npy").astype(int))


# ---------------- 1. sim-to-real gap ----------------
def sim_to_real():
    rows = []
    for det, ent in cells():
        Sn, St, y = load_cell(det, ent)
        if y.sum() < 5:
            continue
        F = _ecdf(Sn)
        u_real = np.clip(F(St[y == 1]), 0, 1)             # 真实异常（仅诊断）
        sdir = SYNTH / det / ent
        out = {"detector": det, "entity": ent, "pi": float(y.mean()),
               "auroc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, St)),
               "median_u_real": float(np.median(u_real)), "frac_real_gt99": float((u_real > 0.99).mean())}
        for var in ["subanomaly_heldout", "noise_heldout"]:
            S_syn = np.load(sdir / f"S_syn_{var}.npy")
            u_syn = np.clip(F(S_syn), 0, 1)
            out[f"{var}__wass"] = float(wasserstein_distance(u_syn, u_real))
            out[f"{var}__ks"] = float(ks_2samp(u_syn, u_real).statistic)
            out[f"{var}__median_u"] = float(np.median(u_syn))
            out[f"{var}__frac_gt99"] = float((u_syn > 0.99).mean())
        # mixed
        a = np.load(sdir / "S_syn_subanomaly_heldout.npy"); b = np.load(sdir / "S_syn_noise_heldout.npy")
        u_mix = np.clip(F(np.concatenate([a, b])), 0, 1)
        out["mixed__wass"] = float(wasserstein_distance(u_mix, u_real))
        out["mixed__ks"] = float(ks_2samp(u_mix, u_real).statistic)
        out["mixed__median_u"] = float(np.median(u_mix))
        rows.append(out)
    return rows


# ---------------- 2. v1 π 估计准确性 ----------------
def pi_accuracy():
    m2 = json.loads((RESULTS / "m2_all_results.json").read_text(encoding="utf-8"))
    rows = []
    for r in m2:
        pi_true = r["pi"]; pih = r["methods"]["v1"]["v1_diag"]["pi_hat"]
        rows.append({"detector": r["detector"], "entity": r["entity"], "auroc": r["auroc"],
                     "pi_true": pi_true, "pi_hat": pih, "abs_err": abs(pih - pi_true),
                     "ratio": (pih / pi_true) if pi_true > 0 else None})
    return rows


# ---------------- 3. 泄漏消融 ----------------
def leakage():
    rows = []
    for det, ent in cells():
        Sn, St, y = load_cell(det, ent)
        if y.sum() < 5:
            continue
        orc_f1, _ = oracle_best_f1(St, y)
        sdir = SYNTH / det / ent
        sub_held = np.load(sdir / "S_syn_subanomaly_heldout.npy")
        sub_fold = np.load(sdir / "S_syn_subanomaly_trainfold.npy")
        out = {"detector": det, "entity": ent, "auroc": float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, St)),
            "oracle_f1": orc_f1,
            "mean_syn_held": float(sub_held.mean()), "mean_syn_fold": float(sub_fold.mean())}
        for src, S_syn in [("held", sub_held), ("fold", sub_fold)]:
            th_v0 = sc.calibrate_v0_synthetic_f1(Sn, S_syn)
            orr_v0 = (f1_at_threshold(St, y, th_v0)["f1"] / orc_f1) if orc_f1 > 0 else 0.0
            out[f"v0synF1_theta_{src}"] = float(th_v0)
            out[f"v0synF1_orr_{src}"] = float(orr_v0)
        out["orr_gap_fold_minus_held"] = out["v0synF1_orr_fold"] - out["v0synF1_orr_held"]
        rows.append(out)
    return rows


# ---------------- 4. π 鲁棒性（v0/v1 vs 固定规则）----------------
SIMPLE = ["quantile_90", "quantile_95", "quantile_99", "quantile_99.9", "3sigma",
          "POT_q1e-2", "POT_q1e-3"]
M2METHODS = ["v0_intersect", "v0_synF1", "v1", "v1_testq"]


def pi_robust():
    m1 = json.loads((M1 / "results" / "all_results.json").read_text(encoding="utf-8"))
    m2 = json.loads((RESULTS / "m2_all_results.json").read_text(encoding="utf-8"))
    m1by = {(r["detector"], r["entity"]): r for r in m1}
    m2by = {(r["detector"], r["entity"]): r for r in m2}
    per = []
    for (det, ent), r2 in m2by.items():
        r1 = m1by.get((det, ent))
        if r1 is None:
            continue
        row = {"detector": det, "entity": ent, "pi": r2["pi"], "auroc": r2["auroc"]}
        for m in SIMPLE:
            row[m] = r1["methods"][m]["orr"]
        for m in M2METHODS:
            row[m] = r2["methods"][m]["orr"]
        row["best_fixed_inhindsight"] = max(r1["methods"][m]["orr"] for m in SIMPLE)
        per.append(row)
    return per


def oracle_pi_testq():
    """[诊断] 若【已知真实 π】，θ=Q_{1-π}(S_test)（用 test 自身分布，抗漂移）能拿多少 ORR。
    这是 SCT"估 π→阈值"框架的天花板：若接近 ceiling，说明瓶颈纯在【无标签 π 估计】，
    阈值机制本身没问题。仅诊断（用 y_test）。"""
    rows = []
    for det, ent in cells():
        Sn, St, y = load_cell(det, ent)
        if y.sum() < 5:
            continue
        from sklearn.metrics import roc_auc_score
        au = float(roc_auc_score(y, St))
        pi = float(y.mean())
        orc, _ = oracle_best_f1(St, y)
        th = float(np.quantile(St, np.clip(1 - pi, 0.5, 0.999999)))
        orr = (f1_at_threshold(St, y, th)["f1"] / orc) if orc > 0 else 0.0
        rows.append({"detector": det, "entity": ent, "auroc": au, "pi": pi, "orr_known_pi_testq": orr})
    return rows


def agg_orr(per, methods, pred):
    out = {}
    rows = [r for r in per if pred(r)]
    for m in methods:
        xs = [r[m] for r in rows if m in r]
        if xs:
            out[m] = {"mean": st.mean(xs), "median": st.median(xs),
                      "std": (st.pstdev(xs) if len(xs) > 1 else 0.0), "min": min(xs), "n": len(xs)}
    return out


def maybe_plots(s2r, per):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot] skipped: {e}")
        return
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    # sim-to-real：每检测器 median_u(syn variants) vs median_u_real 散点
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, det in zip(axs, ["IForest", "LOF", "OCSVM"]):
        rs = [r for r in s2r if r["detector"] == det]
        if not rs:
            continue
        mr = [r["median_u_real"] for r in rs]
        ax.scatter(mr, [r["subanomaly_heldout__median_u"] for r in rs], label="subanomaly", alpha=.7)
        ax.scatter(mr, [r["noise_heldout__median_u"] for r in rs], label="noise", alpha=.7, marker="x")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{det}: median u (syn vs real)"); ax.set_xlabel("median u_real")
        ax.set_ylabel("median u_syn"); ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(ANALYSIS / "sim_to_real_medianu.png", dpi=110); plt.close(fig)
    # ORR–π：v1_testq / v0_synF1 / best_fixed_inhindsight / quantile_99 vs π
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, det in zip(axs, ["IForest", "LOF", "OCSVM"]):
        rs = sorted([r for r in per if r["detector"] == det], key=lambda r: r["pi"])
        if not rs:
            continue
        pis = [100 * r["pi"] for r in rs]
        for m, mk in [("v0_synF1", "o"), ("v1_testq", "s"), ("quantile_99", "^"),
                      ("best_fixed_inhindsight", "*")]:
            ax.plot(pis, [r[m] for r in rs], mk + "-", label=m, alpha=.7, ms=5)
        ax.set_title(f"{det}: ORR vs π"); ax.set_xlabel("π %"); ax.set_ylabel("ORR")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ANALYSIS / "orr_vs_pi.png", dpi=110); plt.close(fig)
    print(f"[plot] -> {ANALYSIS}/sim_to_real_medianu.png, orr_vs_pi.png")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    s2r = sim_to_real()
    pia = pi_accuracy()
    leak = leakage()
    per = pi_robust()
    okpi = oracle_pi_testq()
    (ANALYSIS / "sim_to_real.json").write_text(json.dumps(s2r, indent=2, ensure_ascii=False), encoding="utf-8")
    (ANALYSIS / "pi_accuracy.json").write_text(json.dumps(pia, indent=2, ensure_ascii=False), encoding="utf-8")
    (ANALYSIS / "leakage.json").write_text(json.dumps(leak, indent=2, ensure_ascii=False), encoding="utf-8")
    (ANALYSIS / "pi_robust.json").write_text(json.dumps(per, indent=2, ensure_ascii=False), encoding="utf-8")
    (ANALYSIS / "oracle_pi_testq.json").write_text(json.dumps(okpi, indent=2, ensure_ascii=False), encoding="utf-8")

    # 汇总打印
    sig = lambda r: r["auroc"] >= SIGNAL_AUROC
    print("\n=== sim-to-real gap (AUROC≥0.7 子集, u 空间) ===")
    for var in ["subanomaly_heldout", "noise_heldout", "mixed"]:
        w = [r[f"{var}__wass"] for r in s2r if sig(r)]
        k = [r[f"{var}__ks"] for r in s2r if sig(r) and f"{var}__ks" in r]
        if w:
            print(f"  {var:20s} Wass median={st.median(w):.3f} | KS median={st.median(k):.3f}")
    print("\n=== v1 π 准确性 (AUROC≥0.7) ===")
    ae = [r["abs_err"] for r in pia if r["auroc"] >= SIGNAL_AUROC]
    rt = [r["ratio"] for r in pia if r["auroc"] >= SIGNAL_AUROC and r["ratio"]]
    print(f"  |π̂-π| median={st.median(ae):.4f} mean={st.mean(ae):.4f} | π̂/π median={st.median(rt):.2f}")
    print("\n=== 泄漏消融 (v0_synF1, AUROC≥0.7) ===")
    g = [r["orr_gap_fold_minus_held"] for r in leak if r["auroc"] >= SIGNAL_AUROC]
    print(f"  ORR(fold)-ORR(held) median={st.median(g):+.4f} mean={st.mean(g):+.4f} "
          f"(>0 ⇒ 用训练折合成会虚高=泄漏)")
    print("\n=== π 鲁棒性: 跨实体 ORR (AUROC≥0.7 子集) ===")
    a = agg_orr(per, SIMPLE + M2METHODS + ["best_fixed_inhindsight"], sig)
    print(f"  {'method':22s} {'mean':>6s} {'median':>7s} {'std':>6s} {'worst':>6s}")
    for m in ["quantile_99", "POT_q1e-3", "3sigma"] + M2METHODS + ["best_fixed_inhindsight"]:
        if m in a:
            x = a[m]
            print(f"  {m:22s} {x['mean']:6.3f} {x['median']:7.3f} {x['std']:6.3f} {x['min']:6.3f}")
    print("\n=== [诊断] 已知真实 π → θ=Q_{1-π}(S_test) 的 ORR 天花板 (AUROC≥0.7) ===")
    oksig = [r for r in okpi if r["auroc"] >= SIGNAL_AUROC]
    for det in ["IForest", "LOF", "OCSVM"]:
        ds = [r["orr_known_pi_testq"] for r in oksig if r["detector"] == det]
        if ds:
            print(f"  {det:8s} median={st.median(ds):.3f} (n={len(ds)})")
    print(f"  ALL median={st.median([r['orr_known_pi_testq'] for r in oksig]):.3f}  "
          f"→ 接近 ceiling 即证明瓶颈纯在无标签 π 估计")
    maybe_plots(s2r, per)
    (ANALYSIS / "pi_robust_agg.json").write_text(
        json.dumps(agg_orr(per, SIMPLE + M2METHODS + ["best_fixed_inhindsight"], sig),
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[analysis] done -> {ANALYSIS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
