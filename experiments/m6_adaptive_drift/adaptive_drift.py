#!/usr/bin/env python
"""里程碑6 — adaptive_drift.py：零标签 π-自适应去漂移强度 λ（步骤2）

λ-缩放去漂移：仿射 (a,b) 向恒等插值 a_λ=λa, b_λ=1+λ(b−1)；λ=0=naive，λ=1=full(里程碑3)。
λ 选择（零标签，留出分位带交叉验证）：拟合带 [0.1,0.4] 估 (a,b)，留出带 [0.45,0.6] 选
  λ*=argmin mean_p|Q_p(去漂移test)−Q_p(S_normal)|。π̂=超额密度(u@λ*)，θ=Q₍₁₋π̂₎(S_test)。
★隔离：lambda_select/calibrate_adaptive 禁 y_test；y_test 仅事后 F1/ORR + 诊断。
复用 m3：_ecdf/estimate_affine_drift/pi_excess_density/calibrate；oracle_gap：f1_at_threshold/oracle_best_f1/theta_quantile。

用法: python adaptive_drift.py        |   --self-test
"""
from __future__ import annotations
import argparse, inspect, json, sys, statistics as st
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M3 = HERE.parent / "m3_drift_robust_pi"
M5 = HERE.parent / "m5_pi_extremes"
sys.path.insert(0, str(M1)); sys.path.insert(0, str(M3))
from oracle_gap import f1_at_threshold, oracle_best_f1, theta_quantile      # noqa: E402
from drift_robust_pi import _ecdf, estimate_affine_drift, pi_excess_density, calibrate  # noqa: E402

P_FIT = (0.10, 0.40)
P_VAL = np.array([0.45, 0.50, 0.55, 0.60])
LAM_GRID = np.linspace(0.0, 1.0, 21)


def lambda_select(S_normal, S_test):
    """[选 λ，零标签] 留出分位带交叉验证。返回 (lam*, a, b)。无 y_test。"""
    a, b = estimate_affine_drift(S_normal, S_test, p_lo=P_FIT[0], p_hi=P_FIT[1])
    qn = np.quantile(S_normal, P_VAL)
    qt = np.quantile(S_test, P_VAL)
    scale = (np.quantile(S_normal, 0.75) - np.quantile(S_normal, 0.25)) or 1.0
    best_lam, best_v = 0.0, np.inf
    for lam in LAM_GRID:
        a_l = lam * a; b_l = 1.0 + lam * (b - 1.0)
        if b_l <= 0:
            continue
        v = float(np.mean(np.abs((qt - a_l) / b_l - qn))) / abs(scale)
        if v < best_v:
            best_v, best_lam = v, float(lam)
    return best_lam, float(a), float(b)


def calibrate_adaptive(S_normal, S_test):
    """[选 θ，零标签] λ* 自适应去漂移 → π̂ → θ=Q₍₁₋π̂₎(S_test)。无 y_test。"""
    lam, a, b = lambda_select(S_normal, S_test)
    a_l = lam * a; b_l = 1.0 + lam * (b - 1.0)
    F = _ecdf(S_normal)
    u = np.clip(F((np.asarray(S_test) - a_l) / b_l), 0, 1)
    pi = pi_excess_density(u)
    theta = float(np.quantile(S_test, np.clip(1.0 - pi, 0.5, 0.999999)))
    return {"theta": theta, "pi_hat": float(pi), "lam": lam, "a": a, "b": b}


# ---------------- 隔离断言（m6 新函数）----------------
class _Tw:
    def __getattr__(self, n): raise RuntimeError("y_test tripwire touched!")


def selfcheck():
    banned = {"y_test", "y", "label", "labels", "target", "targets"}
    for fn in (lambda_select, calibrate_adaptive):
        assert not (set(inspect.signature(fn).parameters) & banned), f"{fn.__name__} 含标签参数"
    d = np.linspace(0, 1, 80)
    for fn in (lambda_select, calibrate_adaptive):
        try:
            fn(d, d, y_test=_Tw()); raise AssertionError(f"{fn.__name__} 竟收 y_test")
        except TypeError:
            pass
    print("[selfcheck] m6 隔离断言通过 ✓ (λ/θ 标定禁 y_test)")


# ---------------- 评估 ----------------
def cells():
    out = []
    for det in ("IForest", "LOF", "OCSVM"):
        for c in sorted((M1 / "scores" / det).glob("*")):
            if (c / "S_test.npy").exists():
                out.append(c)
        sw = M5 / "scores" / det / "SWAN"
        if (sw / "S_test.npy").exists():
            out.append(sw)
    return out


def eval_cell(c):
    Sn = np.load(c / "S_normal.npy"); St = np.load(c / "S_test.npy"); y = np.load(c / "y_test.npy").astype(int)
    meta = json.load(open(c / "meta.json", encoding="utf-8"))
    orc, _ = oracle_best_f1(St, y); au = float(roc_auc_score(y, St)); pi = float(y.mean())
    def orr(th): return (f1_at_threshold(St, y, th)["f1"] / orc) if orc > 0 else 0.0
    champ = orr(theta_quantile(Sn, 0.99))
    known = orr(float(np.quantile(St, np.clip(1 - pi, 0.5, 0.999999))))
    naive = calibrate(Sn, St, mode="naive_excess")
    drift = calibrate(Sn, St, mode="drift_excess")
    ad = calibrate_adaptive(Sn, St)
    return {"dataset": meta["dataset"], "detector": meta["detector"], "entity": meta["entity"],
            "pi": pi, "auroc": au, "champion": champ, "known_pi": known,
            "naive": orr(naive["theta"]), "naive_pir": naive["pi_hat"]/pi if pi>0 else None,
            "drift": orr(drift["theta"]), "drift_pir": drift["pi_hat"]/pi if pi>0 else None,
            "adaptive": orr(ad["theta"]), "adaptive_pir": ad["pi_hat"]/pi if pi>0 else None, "lam": ad["lam"]}


def agg(xs):
    xs=[x for x in xs if x is not None]
    return None if not xs else {"median": st.median(xs), "min": min(xs), "mean": st.mean(xs), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
    selfcheck()
    if a.self_test:
        return 0
    res = [eval_cell(c) for c in cells()]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "m6_all.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    by = {}
    for r in res: by.setdefault(r["dataset"], []).append(r)
    ROWS = [("champion","champion(q99)"),("known_pi","known-π上界"),("naive","naive(λ=0)"),
            ("drift","drift固定(λ=1)"),("adaptive","adaptive(λ*)")]
    L = ["# 里程碑6 — π-自适应去漂移 结果（SMD+SWAN，AUROC≥0.7，median-ORR）\n",
         "| 数据集(π) | n | "+" | ".join(l for _,l in ROWS)+" | median λ* |",
         "|---|---|"+"---|"*(len(ROWS)+1)]
    print()
    summ={}
    for ds in ("SMD","SWAN"):
        rs=[r for r in by.get(ds,[]) if r["auroc"]>=0.70] or by.get(ds,[])
        if not rs: continue
        pim=st.median([r["pi"] for r in by[ds]])
        cells_md=[]
        for k,_ in ROWS:
            am=agg([r[k] for r in rs]); s=f"{am['median']:.3f}"
            if k in ("naive","drift","adaptive"):
                pr=agg([r[k+"_pir"] for r in rs]); s+=f"({pr['median']:.2f})"
            cells_md.append(s)
        lam_med=agg([r["lam"] for r in rs])["median"]
        L.append(f"| {ds}({100*pim:.2f}%) | {len(rs)} | "+" | ".join(cells_md)+f" | {lam_med:.2f} |")
        summ[ds]={"champion":agg([r["champion"] for r in rs])["median"],
                  "adaptive":agg([r["adaptive"] for r in rs])["median"],
                  "lam":lam_med}
        print(f"{ds}: "+"  ".join(f"{l}={agg([r[k] for r in rs])['median']:.3f}" for k,l in ROWS)+f"  λ*={lam_med:.2f}")
    # 结论
    ok = all(summ[d]["adaptive"]>summ[d]["champion"]+1e-9 for d in summ)
    L += ["",f"**adaptive 双超 champion：{'是 ✓' if ok else '否'}**"
          f"（SMD adaptive {summ.get('SMD',{}).get('adaptive',float('nan')):.3f} vs champ {summ.get('SMD',{}).get('champion',float('nan')):.3f}, λ*={summ.get('SMD',{}).get('lam',float('nan')):.2f}；"
          f"SWAN adaptive {summ.get('SWAN',{}).get('adaptive',float('nan')):.3f} vs champ {summ.get('SWAN',{}).get('champion',float('nan')):.3f}, λ*={summ.get('SWAN',{}).get('lam',float('nan')):.2f}）"]
    (HERE/"m6_results_table.md").write_text("\n".join(L)+"\n", encoding="utf-8")
    print(f"\n[m6] adaptive 双超 champion: {'YES' if ok else 'NO'}  -> m6_results_table.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
