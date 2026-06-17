#!/usr/bin/env python
"""里程碑② 阶段B — synth_calibration.py

实现 v0（两判据）+ v1（合成先验锚定混合拟合）的【选 θ】，并用 m1 同一套 f1/ORR 管线评估。

★真实标签隔离（命根）：本文件的所有【标定函数】(calibrate_*) 只吃 S_normal/S_syn/S_test，
  签名禁含 y_test/label。y_test 仅在 evaluate 阶段用于事后打分。selfcheck() 强制断言。

复用 m1：from oracle_gap import f1_at_threshold, oracle_best_f1（公平性铁律：同一对齐/F1 管线）。

用法: python synth_calibration.py --entities all   |   --entities machine-2-3
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde, norm
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M1_SCORES = M1 / "scores"
SYNTH_ROOT = HERE / "synth"
RESULTS = HERE / "results"
sys.path.insert(0, str(M1))
from oracle_gap import f1_at_threshold, oracle_best_f1  # noqa: E402  公平性铁律：复用 m1 管线

KDE_CAP = 2000      # KDE 拟合点上限（数值/速度）
GRID_N = 2000       # θ 网格分辨率


# ============================================================ 工具：PIT（概率积分变换）
# 以 S_normal 的经验 CDF 把任意分数映到 u∈[0,1]：正常分数→近似 Uniform[0,1]（PIT），异常→近 1。
# 好处：P_normal 在 u 空间【精确等于 Uniform】(密度=1)，完美锚定，无估计误差；且吸收重尾/巨尺度，
# 数值稳健。u 单调可逆（θ_u → θ_raw = S_normal 在 u 处的分位），故 F1/ORR 不受影响。
def _ecdf_fn(S_normal):
    srt = np.sort(np.asarray(S_normal, dtype=np.float64))
    n = len(srt)
    def F(x):  # P(S_normal <= x)，∈[0,1]
        return np.searchsorted(srt, np.asarray(x, dtype=np.float64), side="right") / n
    def Finv(u):  # 经验分位（u→分数），θ_raw 还原用
        return float(np.quantile(srt, np.clip(u, 0.0, 1.0)))
    return F, Finv


def _kde01(u, cap=KDE_CAP, seed=0):
    """[0,1] 上的 KDE（用反射处理 u→1 边界），仅用于 v0 交点法。"""
    d = np.asarray(u, dtype=np.float64)
    if len(d) > cap:
        d = np.random.default_rng(seed).choice(d, cap, replace=False)
    if np.std(d) < 1e-9:
        d = d + np.random.default_rng(seed).normal(0, 1e-6, size=len(d))
    refl = np.concatenate([d, 2.0 - d, -d])     # 在 0 和 1 两侧反射
    k = gaussian_kde(refl)
    return lambda x: 3.0 * k(x)                  # 反射后密度×3 近似原密度（[0,1] 内）


# ============================================================ 标定函数（★禁含 y_test）
def calibrate_v0_intersection(S_normal, S_syn):
    """[选 θ] v0(a) 交点法（PIT 空间）：u=ECDF_normal(·)。kde(u_normal)≈Uniform 与 kde(u_syn) 的
    密度交点 = θ。仅用正常+合成分数。"""
    F, Finv = _ecdf_fn(S_normal)
    un = np.clip(F(S_normal), 0, 1)
    us = np.clip(F(S_syn), 0, 1)
    kn, ks = _kde01(un, seed=1), _kde01(us, seed=2)
    grid = np.linspace(float(np.median(un)), 1.0, GRID_N)
    diff = ks(grid) - kn(grid)
    cross = np.where((diff[:-1] < 0) & (diff[1:] >= 0))[0]
    u_theta = float(grid[cross[0] + 1]) if len(cross) else 0.99
    return Finv(u_theta)


def calibrate_v0_synthetic_f1(S_normal, S_syn):
    """[选 θ] v0(b) 合成验证集 best-F1：在 {(S_normal,0),(S_syn,1)} 上扫 θ 最大化 F1。
    注意：此 F1 用【合成伪标签】，绝非 y_test。复用 m1 oracle_best_f1（同 argmax-F1 管线）。"""
    scores = np.concatenate([np.asarray(S_normal), np.asarray(S_syn)])
    syn_labels = np.concatenate([np.zeros(len(S_normal), int), np.ones(len(S_syn), int)])
    _, theta = oracle_best_f1(scores, syn_labels)   # threshold 在原尺度
    if not np.isfinite(theta):
        theta = float(np.quantile(S_normal, 0.99))
    return float(theta)


def calibrate_v1_mixture(S_normal, S_syn, S_test, prior_alpha=0.5, max_iter=300, tol=1e-7):
    """[选 θ] v1：PIT 空间两成分混合 P_test(u)=(1-π)·1 + π·P_anom(u)。
      - P_normal(u)=Uniform[0,1]（密度=1）→ 由已知正常【精确钉死】，无估计误差。
      - P_anom：异常集中在 u→1，建模超越量 v=1-u ~ Exp(λ_a)，λ_a 由合成先验 v_syn 初始化。
      - EM 在【无标签】u_test 上估 π 并精修 λ_a；θ 取贝叶斯分界 π·P_anom(u)=(1-π)。
      ★抗漂移约束（关键）：SMD 存在 train/test 漂移——test 正常分数整体高于 train，使 u_test 在
        bulk(u∈[0.5,0.95]) 异常偏高。若放任 EM 把 P_anom 拓宽去解释这些 bulk 点，π̂ 会爆掉。
        故约束异常成分**只能比合成先验更尖锐、不能更宽**（mean_v ≤ mean_v0），把 P_anom 钉在
        合成先验指示的极端尾部，π̂ 只吃极端尾部超额。
    仅用 S_normal/S_syn/S_test。返回 dict（θ 在原尺度 + 诊断量）。"""
    F, Finv = _ecdf_fn(S_normal)
    u_syn = np.clip(F(S_syn), 0, 1)
    u_test = np.clip(F(S_test), 0, 1)
    v_test = 1.0 - u_test                         # 超越量（越小越异常）
    v_syn = 1.0 - u_syn
    mean_v0 = float(np.mean(v_syn))               # 合成先验：异常超越量均值
    mean_v0 = min(max(mean_v0, 1e-4), 0.5)
    lam0 = 1.0 / mean_v0
    mean_v = mean_v0                              # 当前异常超越量均值（1/λ_a）
    pi = 0.02
    for _ in range(max_iter):
        lam = 1.0 / max(mean_v, 1e-6)
        pa = lam * np.exp(-lam * v_test)          # P_anom(u_test)（u 空间密度）
        num = pi * pa
        r = num / (num + (1 - pi) * 1.0 + 1e-300)  # P_normal=1
        new_pi = float(np.clip(np.mean(r), 1e-4, 0.5))
        sr = float(np.sum(r)) + 1e-12
        data_mean_v = float(np.sum(r * v_test) / sr)
        new_mean_v = (1 - prior_alpha) * data_mean_v + prior_alpha * mean_v0   # 收缩拉向先验
        # ★抗漂移：异常成分不许比合成先验更宽（只能更尖锐），防 π̂ 因漂移 bulk 爆掉
        new_mean_v = float(np.clip(new_mean_v, 0.2 * mean_v0, mean_v0))
        if abs(new_pi - pi) < tol and abs(new_mean_v - mean_v) < tol:
            pi, mean_v = new_pi, new_mean_v
            break
        pi, mean_v = new_pi, new_mean_v
    lam = 1.0 / max(mean_v, 1e-6)

    # θ_u：贝叶斯分界 π·λ·exp(-λ(1-u)) = (1-π) → u_θ = 1 - (1/λ)·ln(πλ/(1-π))
    ratio = pi * lam / (1 - pi)
    if ratio > 1.0:
        u_theta = 1.0 - (1.0 / lam) * np.log(ratio)
    else:                                         # 异常成分太弱，无交点 → 高分位兜底
        u_theta = 0.99
    u_theta = float(np.clip(u_theta, 0.5, 0.999999))
    # θ 同时给两种还原：PIT 分界点（S_normal 分位）+ test 自身分位（抗漂移，θ_test=Q_{1-π̂}(S_test)）
    theta_pit = Finv(u_theta)
    theta_testq = float(np.quantile(S_test, np.clip(1.0 - pi, 0.5, 0.999999)))
    return {"theta": theta_pit, "theta_testquantile": theta_testq, "pi_hat": pi, "u_theta": u_theta,
            "lam_anom": lam, "mean_excess_v": mean_v, "lam0_prior": lam0,
            "prior_alpha": prior_alpha}


CALIBRATORS = {
    "v0_intersect": calibrate_v0_intersection,
    "v0_synF1": calibrate_v0_synthetic_f1,
    "v1": calibrate_v1_mixture,
}


# ============================================================ ★隔离断言
class _Tripwire:
    def __getattr__(self, n): raise RuntimeError("y_test tripwire touched in calibration!")
    def __iter__(self): raise RuntimeError("y_test tripwire iterated in calibration!")


def selfcheck():
    banned = {"y_test", "y", "label", "labels", "ytest", "target", "targets"}
    for name, fn in CALIBRATORS.items():
        params = set(inspect.signature(fn).parameters)
        bad = params & banned
        assert not bad, f"标定函数 {name} 签名含禁用标签参数 {bad}"
    # 传 y_test 必须被签名拒绝（TypeError）
    tw = _Tripwire()
    dummy = np.linspace(0, 1, 50)
    for name, fn in CALIBRATORS.items():
        try:
            if name == "v1":
                fn(dummy, dummy + 0.5, dummy, y_test=tw)
            else:
                fn(dummy, dummy + 0.5, y_test=tw)
            raise AssertionError(f"{name} 竟接受了 y_test！隔离破裂")
        except TypeError:
            pass
    # 模块无 label 类全局
    g = set(globals())
    assert not (g & {"y_test", "labels", "Y_TEST"}), "模块存在标签全局，隔离破裂"
    print("[selfcheck] 真实标签隔离断言通过 ✓ (签名无标签 / 传 y_test 抛 TypeError / 无标签全局)")


# ============================================================ 评估（此处才允许 y_test）
def _load_syn(sdir, syn_source):
    """主源 'mixed' = subanomaly+noise(held-out) 拼接（覆盖多种异常模式，比单一生成器稳健）；
    或指定单一变体（realism 消融用）。"""
    if syn_source == "mixed":
        a = np.load(sdir / "S_syn_subanomaly_heldout.npy")
        b = np.load(sdir / "S_syn_noise_heldout.npy")
        return np.concatenate([a, b])
    return np.load(sdir / f"S_syn_{syn_source}.npy")


def evaluate_cell(det, entity, syn_source="mixed"):
    cell = M1_SCORES / det / entity
    S_normal = np.load(cell / "S_normal.npy")
    S_test = np.load(cell / "S_test.npy")
    y_test = np.load(cell / "y_test.npy").astype(int)      # 仅评估用
    sdir = SYNTH_ROOT / det / entity
    smeta = json.load(open(sdir / "meta.json", encoding="utf-8")) if (sdir / "meta.json").exists() else {}
    if not (sdir / "S_syn_subanomaly_heldout.npy").exists():
        return None
    S_syn = _load_syn(sdir, syn_source)

    # ---- 标定阶段：只传分数，y_test 不在作用域内传入 ----
    theta_v0i = calibrate_v0_intersection(S_normal, S_syn)
    theta_v0f = calibrate_v0_synthetic_f1(S_normal, S_syn)
    v1 = calibrate_v1_mixture(S_normal, S_syn, S_test)

    # ---- 评估阶段：用 y_test 事后打分（m1 同管线）----
    orc_f1, orc_thr = oracle_best_f1(S_test, y_test)
    auroc = float(roc_auc_score(y_test, S_test))

    def pack(theta, extra=None):
        r = f1_at_threshold(S_test, y_test, theta)
        r["theta"] = float(theta)
        r["orr"] = (r["f1"] / orc_f1) if orc_f1 > 0 else 0.0
        if extra:
            r["v1_diag"] = extra
        return r

    methods = {
        "v0_intersect": pack(theta_v0i),
        "v0_synF1": pack(theta_v0f),
        "v1": pack(v1["theta"], {k: v1[k] for k in
                                 ["pi_hat", "u_theta", "lam_anom", "mean_excess_v", "prior_alpha"]}),
        "v1_testq": pack(v1["theta_testquantile"], {"pi_hat": v1["pi_hat"]}),
    }
    return {"detector": det, "entity": entity, "pi": float(y_test.mean()),
            "oracle_f1": orc_f1, "auroc": auroc, "repro_ok": smeta.get("repro_ok"),
            "syn_source": syn_source, "methods": methods}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--entities", default="machine-2-3", help="'all' | 逗号分隔实体名")
    ap.add_argument("--detectors", default="IForest,LOF,OCSVM")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    selfcheck()  # 必须先过隔离断言

    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    if args.entities == "all":
        sets = [{p.name for p in (SYNTH_ROOT / d).glob("*") if p.is_dir()} for d in detectors
                if (SYNTH_ROOT / d).exists()]
        entities = sorted(set.intersection(*sets)) if sets else []
    else:
        entities = [e.strip() for e in args.entities.split(",") if e.strip()]

    RESULTS.mkdir(parents=True, exist_ok=True)
    all_res = []
    for ent in entities:
        for det in detectors:
            r = evaluate_cell(det, ent)
            if r is None:
                print(f"[skip] {det}/{ent} 无 S_syn")
                continue
            all_res.append(r)
            print(f"\n[{det}/{ent}] π={100*r['pi']:.2f}% oracleF1={r['oracle_f1']:.4f} AUROC={r['auroc']:.4f}")
            for nm, m in r["methods"].items():
                extra = ""
                if nm == "v1":
                    extra = f" (π̂={m['v1_diag']['pi_hat']:.4f})"
                print(f"    {nm:14s} θ={m['theta']:.4g} F1={m['f1']:.4f} ORR={m['orr']:.3f}{extra}")

    by_ent = {}
    for r in all_res:
        by_ent.setdefault(r["entity"], {})[r["detector"]] = r
    for ent, dets in by_ent.items():
        (RESULTS / f"{ent}_m2.json").write_text(json.dumps(dets, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    (RESULTS / "m2_all_results.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    print(f"\n[m2] done. {len(all_res)} cells -> {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
