#!/usr/bin/env python
"""里程碑③ 阶段B — drift_robust_pi.py

攻克 m2 锁定的瓶颈：train/test 漂移下的无标签 π 估计。只替换"π 怎么估/基线怎么重标定"，
θ 沿用 m2 v1_testq 机制 θ=Q₍₁₋π̂₎(S_test)（抗漂移）。复用 m1 f1_at_threshold/oracle_best_f1。

★真实标签隔离（命根，扩展到 m3 全部新函数）：
  所有【重标定/估漂移/估 π/选 θ】函数签名禁含 y_test/label；y_test 仅事后评估/诊断用。
  "S_test 低分位区≈正常"是结构先验（异常分数高），不是用标签筛——不碰 y_test。selfcheck() 强制。

方法（均零真实标签）：
  M0 naive_excess   : 不校正，u=F_train(S_test) 上 π̂=∫(g−1)⁺（消融，证明漂移校正必要）
  M1 drift_excess   : 仿射漂移校正后 u 上 π̂=∫(g−1)⁺（主，不依赖合成先验→绕开 sim-to-real）
  M2 drift_synthEM  : 漂移校正后，以合成先验 KDE(u_syn) 为 P_anom 做 1 参 EM 估 π（对照）

用法: python drift_robust_pi.py --entities all | --entities machine-2-3
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M1_SCORES = M1 / "scores"
M2_SYNTH = HERE.parent / "m2_synthetic_calibration" / "synth"
RESULTS = HERE / "results"
sys.path.insert(0, str(M1))
from oracle_gap import f1_at_threshold, oracle_best_f1   # noqa: E402  公平性铁律：复用 m1 管线

KDE_CAP = 3000
GRID = 600


# ============================================================ 基件（★禁含 y_test）
def _ecdf(S_normal):
    srt = np.sort(np.asarray(S_normal, dtype=np.float64)); n = len(srt)
    return lambda x: np.searchsorted(srt, np.asarray(x, float), side="right") / n


def estimate_affine_drift(S_normal, S_test, p_lo=0.1, p_hi=0.5, npts=9):
    """[重标定] 仅用 S_normal + S_test 低分位（结构先验：异常分数高→低区≈正常，非标签）。
    最小二乘拟合 Q_p(S_test)=a+b·Q_p(S_normal)，返回 (a,b)。无 y_test。"""
    ps = np.linspace(p_lo, p_hi, npts)
    qn = np.quantile(S_normal, ps); qt = np.quantile(S_test, ps)
    A = np.vstack([np.ones_like(qn), qn]).T
    ab = np.linalg.lstsq(A, qt, rcond=None)[0]
    a, b = float(ab[0]), float(ab[1])
    if not np.isfinite(b) or b <= 0:                      # 退化兜底
        b = 1.0; a = float(np.median(qt) - np.median(qn))
    return a, b


def _kde01(u, cap=KDE_CAP, seed=0):
    """[0,1] 上 KDE（0/1 反射处理边界）。"""
    d = np.asarray(u, dtype=np.float64)
    if len(d) > cap:
        d = np.random.default_rng(seed).choice(d, cap, replace=False)
    if np.std(d) < 1e-9:
        d = d + np.random.default_rng(seed).normal(0, 1e-6, size=len(d))
    refl = np.concatenate([d, 2.0 - d, -d])
    k = gaussian_kde(refl)
    return lambda x: 3.0 * k(x)


def pi_excess_density(u, seed=1):
    """[估 π] 正常→Uniform(密度1) 后，π̂=∫₀¹ (g(u)−1)⁺ du（积全部超额密度）。不依赖合成先验。无 y_test。"""
    g = _kde01(u, seed=seed)
    xs = np.linspace(0, 1, GRID)
    return float(np.clip(np.trapz(np.clip(g(xs) - 1.0, 0.0, None), xs), 1e-4, 0.6))


def pi_synth_em(u_test, u_syn, max_iter=300, tol=1e-7, seed=2):
    """[估 π] 以合成先验 KDE(u_syn) 为 P_anom、P_normal=Uniform，1 参 EM 估 π。无 y_test。"""
    pa_fn = _kde01(u_syn, seed=seed)
    pa = np.clip(pa_fn(u_test), 1e-12, None)
    pi = 0.05
    for _ in range(max_iter):
        num = pi * pa
        r = num / (num + (1 - pi) * 1.0 + 1e-300)
        npi = float(np.clip(np.mean(r), 1e-4, 0.6))
        if abs(npi - pi) < tol:
            pi = npi; break
        pi = npi
    return pi


# ============================================================ 标定（估 π → θ；★禁含 y_test）
def calibrate(S_normal, S_test, S_syn=None, mode="drift_excess", drift_p_lo=0.1, drift_p_hi=0.5):
    """返回 {theta, pi_hat, a, b, mode}。θ=Q₍₁₋π̂₎(S_test)（抗漂移，复用 m2 v1_testq 机制）。无 y_test。
    drift_p_lo/drift_p_hi：仿射去漂移低分位窗（默认 0.1/0.5＝m1–m4 原行为；高 π 数据集可由 m5 收窄，
    见 m5/PLAN §2：p_hi 须 < 1−π）。"""
    F = _ecdf(S_normal)
    if mode == "naive_excess":
        a, b = 0.0, 1.0
        u = np.clip(F(S_test), 0, 1)
        pi = pi_excess_density(u)
    elif mode == "drift_excess":
        a, b = estimate_affine_drift(S_normal, S_test, p_lo=drift_p_lo, p_hi=drift_p_hi)
        u = np.clip(F((np.asarray(S_test) - a) / b), 0, 1)
        pi = pi_excess_density(u)
    elif mode == "drift_synthEM":
        a, b = estimate_affine_drift(S_normal, S_test, p_lo=drift_p_lo, p_hi=drift_p_hi)
        u = np.clip(F((np.asarray(S_test) - a) / b), 0, 1)
        u_syn = np.clip(F(np.asarray(S_syn)), 0, 1)        # 合成先验在 train 尺度，直接 F_train
        pi = pi_synth_em(u, u_syn)
    else:
        raise ValueError(mode)
    theta = float(np.quantile(S_test, np.clip(1.0 - pi, 0.5, 0.999999)))
    return {"theta": theta, "pi_hat": float(pi), "a": float(a), "b": float(b), "mode": mode}


MODES = ["naive_excess", "drift_excess", "drift_synthEM"]


# ============================================================ ★隔离断言（覆盖 m3 全部标定函数）
class _Tripwire:
    def __getattr__(self, n): raise RuntimeError("y_test tripwire touched in calibration!")
    def __iter__(self): raise RuntimeError("y_test tripwire iterated!")


def selfcheck():
    banned = {"y_test", "y", "label", "labels", "ytest", "target", "targets"}
    funcs = [estimate_affine_drift, pi_excess_density, pi_synth_em, calibrate]
    for fn in funcs:
        bad = set(inspect.signature(fn).parameters) & banned
        assert not bad, f"{fn.__name__} 签名含禁用标签参数 {bad}"
    tw = _Tripwire(); d = np.linspace(0, 1, 80)
    # 向标定主函数传 y_test 必须被签名拒绝
    try:
        calibrate(d, d, y_test=tw); raise AssertionError("calibrate 竟接受 y_test！")
    except TypeError:
        pass
    try:
        estimate_affine_drift(d, d, y_test=tw); raise AssertionError("estimate_affine_drift 接受 y_test！")
    except TypeError:
        pass
    assert not (set(globals()) & {"y_test", "labels", "Y_TEST"}), "模块存在标签全局"
    print("[selfcheck] m3 真实标签隔离断言通过 ✓ (签名无标签 / 传 y_test 抛 TypeError / 无标签全局)")


# ============================================================ 评估（此处才允许 y_test）
def evaluate_cell(det, entity):
    cell = M1_SCORES / det / entity
    S_normal = np.load(cell / "S_normal.npy")
    S_test = np.load(cell / "S_test.npy")
    y_test = np.load(cell / "y_test.npy").astype(int)       # 仅评估/诊断
    sdir = M2_SYNTH / det / entity
    S_syn = None
    if (sdir / "S_syn_subanomaly_heldout.npy").exists():
        S_syn = np.concatenate([np.load(sdir / "S_syn_subanomaly_heldout.npy"),
                                np.load(sdir / "S_syn_noise_heldout.npy")])
    orc_f1, _ = oracle_best_f1(S_test, y_test)
    auroc = float(roc_auc_score(y_test, S_test))
    pi_true = float(y_test.mean())
    methods = {}
    for mode in MODES:
        if mode == "drift_synthEM" and S_syn is None:
            continue
        cal = calibrate(S_normal, S_test, S_syn=S_syn, mode=mode)   # 标定：无 y_test
        r = f1_at_threshold(S_test, y_test, cal["theta"])           # 评估：用 y_test
        r["theta"] = cal["theta"]; r["pi_hat"] = cal["pi_hat"]
        r["orr"] = (r["f1"] / orc_f1) if orc_f1 > 0 else 0.0
        r["pi_ratio"] = (cal["pi_hat"] / pi_true) if pi_true > 0 else None   # 诊断
        r["drift_a"] = cal["a"]; r["drift_b"] = cal["b"]
        methods[mode] = r
    return {"detector": det, "entity": entity, "pi": pi_true, "auroc": auroc,
            "oracle_f1": orc_f1, "methods": methods}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--entities", default="machine-2-3", help="'all' | 逗号分隔实体名")
    ap.add_argument("--detectors", default="IForest,LOF,OCSVM")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    selfcheck()
    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    if args.entities == "all":
        sets = [{p.name for p in (M1_SCORES / d).glob("*") if p.is_dir()} for d in detectors
                if (M1_SCORES / d).exists()]
        entities = sorted(set.intersection(*sets)) if sets else []
    else:
        entities = [e.strip() for e in args.entities.split(",") if e.strip()]
    RESULTS.mkdir(parents=True, exist_ok=True)
    allr = []
    for ent in entities:
        for det in detectors:
            if not (M1_SCORES / det / ent / "S_test.npy").exists():
                continue
            r = evaluate_cell(det, ent)
            allr.append(r)
            print(f"\n[{det}/{ent}] π={100*r['pi']:.2f}% AUROC={r['auroc']:.3f} oracleF1={r['oracle_f1']:.4f}")
            for m, mm in r["methods"].items():
                pr = mm["pi_ratio"]
                print(f"    {m:14s} π̂={mm['pi_hat']:.4f} (π̂/π={pr:.2f}) θ={mm['theta']:.4g} "
                      f"F1={mm['f1']:.4f} ORR={mm['orr']:.3f} [b={mm['drift_b']:.2f}]")
    by = {}
    for r in allr:
        by.setdefault(r["entity"], {})[r["detector"]] = r
    for ent, d in by.items():
        (RESULTS / f"{ent}_m3.json").write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "m3_all_results.json").write_text(json.dumps(allr, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[m3] done. {len(allr)} cells -> {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
