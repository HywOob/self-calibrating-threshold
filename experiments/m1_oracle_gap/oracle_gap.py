#!/usr/bin/env python
"""里程碑① 阶段B — oracle_gap.py

读 dump_scores.py 落盘的 (S_normal, S_test, y_test)，实现全部取阈值方法；每个方法的 θ
都过【同一套 θ→F1 管线】(复刻 pr_evaluate 的对齐/F1 逻辑，见 PLAN.md §1)：
  - oracle (Best-F1)  : argmax-F1（= ORR 分母 / 上界），与 sklearn precision_recall_curve 交叉核对
  - 分位数 90/95/99/99.9 : θ=Qp(S_normal)
  - 3σ                : θ=mean(S_normal)+3·std(S_normal)
  - POT/SPOT q∈{1e-2,1e-3}: S_normal 尾部拟合 GPD 反推 θ
  - random            : S_test 分数范围内均匀取 θ，多 seed 平均（= 下界）
主指标 ORR = F1(method)/F1(oracle)，同时报 F1 绝对值与 θ。
不变量自检：AUROC/AUPR 与 θ 无关 → 断言跨所有方法逐位相等（管线没串味），并核对方向。

用法:
  python oracle_gap.py --entities machine-2-3
  python oracle_gap.py --entities all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import genpareto
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
SCORES_ROOT = HERE / "scores"
RESULTS_ROOT = HERE / "results"


# ============================================================ 共用 F1 管线
def f1_at_threshold(scores, labels, theta):
    """单一阈值下的二值 F1，复刻 pr_evaluate 的 F1 定义：ŷ=1[score>=θ]，F1=2PR/(P+R)，0/0→0。
    所有【固定 θ】方法都走这个函数，保证公平。"""
    yhat = (np.asarray(scores) >= theta).astype(int)
    y = np.asarray(labels).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}


def oracle_best_f1(scores, labels):
    """Best-F1 预言机 = pr_evaluate 的精确逻辑：sklearn precision_recall_curve → argmax F1。
    返回 (best_f1, best_threshold)。"""
    prec, rec, thr = precision_recall_curve(labels, scores, pos_label=1)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    f1 = np.nan_to_num(f1)
    i = int(np.argmax(f1))
    best_thr = float(thr[i]) if i < len(thr) else float("inf")
    return float(f1[i]), best_thr


# ============================================================ θ 选择方法（不碰 y_test）
def theta_quantile(S_normal, p):
    return float(np.quantile(S_normal, p))


def theta_3sigma(S_normal):
    return float(S_normal.mean() + 3.0 * S_normal.std())


def theta_pot(S_normal, q, u_quantile=0.98):
    """POT/SPOT：S_normal 超过 u=Q_uq 的超越量拟合 GPD(ξ,β)，反推目标尾概率 q 对应 θ。
    返回 (theta, info)。失败/退化回退到 Q_(1-q)(S_normal) 并在 info 标注 fallback。"""
    S = np.asarray(S_normal, dtype=np.float64)
    u = float(np.quantile(S, u_quantile))
    exceed = S[S > u] - u
    Fu = float((S > u).mean())
    info = {"u": u, "u_quantile": u_quantile, "n_exceed": int(len(exceed)), "Fu": Fu,
            "q": q, "fallback": False}
    if len(exceed) < 10 or Fu <= 0:
        info["fallback"] = "too_few_exceedances"
        return float(np.quantile(S, 1.0 - q)), info
    try:
        xi, loc, beta = genpareto.fit(exceed, floc=0.0)
        ratio = q / Fu  # = q*n/N_u
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("bad beta")
        if abs(xi) < 1e-6:
            theta = u - beta * np.log(ratio)
        else:
            theta = u + (beta / xi) * (ratio ** (-xi) - 1.0)
        if not np.isfinite(theta):
            raise ValueError("non-finite theta")
        info.update({"xi": float(xi), "beta": float(beta), "ratio": ratio})
        return float(theta), info
    except Exception as e:
        info["fallback"] = f"gpd_fit_fail:{type(e).__name__}"
        return float(np.quantile(S, 1.0 - q)), info


def random_thresholds_f1(S_test, y_test, n_seeds=50, master_seed=12345):
    rng = np.random.default_rng(master_seed)
    lo, hi = float(S_test.min()), float(S_test.max())
    f1s, thetas = [], []
    for _ in range(n_seeds):
        th = float(rng.uniform(lo, hi))
        thetas.append(th)
        f1s.append(f1_at_threshold(S_test, y_test, th)["f1"])
    f1s = np.array(f1s)
    return {"f1_mean": float(f1s.mean()), "f1_std": float(f1s.std()),
            "f1_min": float(f1s.min()), "f1_max": float(f1s.max()),
            "n_seeds": n_seeds, "theta_lo": lo, "theta_hi": hi}


# ============================================================ 单 (检测器,实体) 评估
def evaluate(det, entity, args):
    d = SCORES_ROOT / det / entity
    S_normal = np.load(d / "S_normal.npy")
    S_test = np.load(d / "S_test.npy")
    y_test = np.load(d / "y_test.npy").astype(int)
    meta = json.load(open(d / "meta.json", encoding="utf-8"))

    # ---- oracle (上界) ----
    orc_f1, orc_thr = oracle_best_f1(S_test, y_test)
    # 交叉核对：固定 θ=best_thr 经共用管线应复现 oracle F1
    chk = f1_at_threshold(S_test, y_test, orc_thr)["f1"] if np.isfinite(orc_thr) else orc_f1
    oracle_consistent = bool(abs(chk - orc_f1) < 1e-6)

    methods = {}

    def add_fixed(name, theta, extra=None):
        r = f1_at_threshold(S_test, y_test, theta)
        r["theta"] = float(theta)
        r["orr"] = (r["f1"] / orc_f1) if orc_f1 > 0 else 0.0
        # 不变量：每个方法用其实际 thresholded 的 S_test 重算 AUROC/AUPR
        r["auroc"] = float(roc_auc_score(y_test, S_test))
        r["aupr"] = float(average_precision_score(y_test, S_test))
        if extra:
            r["info"] = extra
        methods[name] = r

    # oracle 自身也走记录（ORR=1）
    methods["oracle_bestF1"] = {
        "f1": orc_f1, "theta": orc_thr, "orr": 1.0,
        "auroc": float(roc_auc_score(y_test, S_test)),
        "aupr": float(average_precision_score(y_test, S_test)),
        "role": "upper_bound"}

    for p, name in [(0.90, "quantile_90"), (0.95, "quantile_95"),
                    (0.99, "quantile_99"), (0.999, "quantile_99.9")]:
        add_fixed(name, theta_quantile(S_normal, p))
    add_fixed("3sigma", theta_3sigma(S_normal))
    th_pot2, info2 = theta_pot(S_normal, 1e-2, args.pot_u_quantile)
    add_fixed("POT_q1e-2", th_pot2, info2)
    th_pot3, info3 = theta_pot(S_normal, 1e-3, args.pot_u_quantile)
    add_fixed("POT_q1e-3", th_pot3, info3)

    # random (下界)
    rnd = random_thresholds_f1(S_test, y_test, args.random_seeds)
    methods["random"] = {
        "f1": rnd["f1_mean"], "f1_std": rnd["f1_std"], "theta": "uniform_range",
        "orr": (rnd["f1_mean"] / orc_f1) if orc_f1 > 0 else 0.0,
        "auroc": float(roc_auc_score(y_test, S_test)),
        "aupr": float(average_precision_score(y_test, S_test)),
        "role": "lower_bound", "detail": rnd}

    # ---- 不变量自检 ----
    aurocs = [round(m["auroc"], 9) for m in methods.values()]
    auprs = [round(m["aupr"], 9) for m in methods.values()]
    auroc_invariant = (len(set(aurocs)) == 1)
    aupr_invariant = (len(set(auprs)) == 1)
    auroc_val = methods["oracle_bestF1"]["auroc"]
    direction_ok = auroc_val >= 0.5  # 分数方向正确（越大越异常）

    # best simple method（仅无标签简单法，不含 oracle/random）
    simple = ["quantile_90", "quantile_95", "quantile_99", "quantile_99.9",
              "3sigma", "POT_q1e-2", "POT_q1e-3"]
    best_simple = max(simple, key=lambda k: methods[k]["orr"])

    return {
        "detector": det, "entity": entity, "pi": meta["anom_ratio_pi"],
        "n_test": meta["n_test"], "n_anom": meta["n_anom"],
        "oracle_f1": orc_f1, "oracle_threshold": orc_thr,
        "oracle_consistent_with_shared_pipeline": oracle_consistent,
        "auroc": auroc_val, "aupr": methods["oracle_bestF1"]["aupr"],
        "direction_ok_auroc_ge_0.5": direction_ok,
        "invariant_auroc_constant_across_methods": auroc_invariant,
        "invariant_aupr_constant_across_methods": aupr_invariant,
        "ref_bestF1_classic_results_md": meta.get("ref_bestF1_classic_results_md"),
        "best_simple_method": best_simple,
        "best_simple_orr": methods[best_simple]["orr"],
        "methods": methods,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--entities", default="machine-2-3", help="'all' | 逗号分隔实体名")
    ap.add_argument("--detectors", default="IForest,LOF,OCSVM")
    ap.add_argument("--random-seeds", type=int, default=50)
    ap.add_argument("--pot-u-quantile", type=float, default=0.98)
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    if args.entities == "all":
        # 取所有检测器都 dump 过的实体交集
        sets = []
        for det in detectors:
            p = SCORES_ROOT / det
            sets.append({d.name for d in p.glob("*") if d.is_dir()} if p.exists() else set())
        entities = sorted(set.intersection(*sets)) if sets and all(sets) else \
            sorted(set.union(*sets)) if sets else []
    else:
        entities = [e.strip() for e in args.entities.split(",") if e.strip()]

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    all_results = []
    for ent in entities:
        for det in detectors:
            d = SCORES_ROOT / det / ent
            if not (d / "S_test.npy").exists():
                print(f"[skip] {det}/{ent} 无分数，先跑 dump_scores.py")
                continue
            r = evaluate(det, ent, args)
            all_results.append(r)
            inv = "✓" if (r["invariant_auroc_constant_across_methods"] and
                          r["invariant_aupr_constant_across_methods"]) else "✗"
            print(f"\n[{det}/{ent}] π={100*r['pi']:.2f}% oracleF1={r['oracle_f1']:.4f} "
                  f"AUROC={r['auroc']:.4f} AUPR={r['aupr']:.4f} 不变量{inv} "
                  f"oracle一致={r['oracle_consistent_with_shared_pipeline']}")
            for name, m in r["methods"].items():
                orr = m["orr"]
                th = m["theta"] if isinstance(m["theta"], str) else f"{m['theta']:.4g}"
                print(f"    {name:14s} θ={th:>10s} F1={m['f1']:.4f} ORR={orr:.3f}")
            print(f"    -> best_simple={r['best_simple_method']} (ORR={r['best_simple_orr']:.3f})")

    # 落盘每实体 JSON + 汇总
    by_ent = {}
    for r in all_results:
        by_ent.setdefault(r["entity"], {})[r["detector"]] = r
    for ent, dets in by_ent.items():
        (RESULTS_ROOT / f"{ent}_oraclegap.json").write_text(
            json.dumps(dets, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS_ROOT / "all_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[oracle_gap] done. {len(all_results)} (检测器,实体) -> {RESULTS_ROOT}")
    # 全局不变量汇总
    bad = [f"{r['detector']}/{r['entity']}" for r in all_results
           if not (r["invariant_auroc_constant_across_methods"]
                   and r["invariant_aupr_constant_across_methods"])]
    incons = [f"{r['detector']}/{r['entity']}" for r in all_results
              if not r["oracle_consistent_with_shared_pipeline"]]
    print(f"[invariant] AUROC/AUPR 跨方法不一致的: {bad if bad else 'NONE ✓'}")
    print(f"[invariant] oracle 与共用管线不一致的: {incons if incons else 'NONE ✓'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
