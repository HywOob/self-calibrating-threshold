#!/usr/bin/env python
"""里程碑② 阶段B — synth_scores.py

产出标定用的【合成异常分数】S_syn，与 m1 的 S_normal/S_test **同尺度同对齐**。
做法（见 PLAN.md §1）：用 m1 meta.json 记录的 seed/params/fit 子样确定性**重建 m1 检测器**，
先核对（重打全训练集 ≈ m1 S_normal），通过后对【held-out 正常点经生成器扰动得到的合成异常】
打分 → S_syn。**不改、不重 dump m1 的 S_normal/S_test/y_test。**

ASSUMPTION：为产出 S_syn 这一新产物，重拟合 classic 检测器（本地、轻）。重建核对=口径对齐证明。

生成器（点级，38 维 z 特征空间；realism knob）：
  subanomaly(主,中档)：随机 ~30% 维施加 spike/scale/shift 之一（仿 CARLA SubAnomaly 特征级点版）
  noise(消融,低档)    ：全维加 N(0,k²)（k=3）

产物：synth/<DET>/<entity>/
  S_syn_subanomaly_heldout.npy   ← 主标定用（held-out 正常生成，防泄漏）
  S_syn_subanomaly_trainfold.npy ← 泄漏消融对照（参与拟合的点生成）
  S_syn_noise_heldout.npy        ← realism 消融
  meta.json                      ← 重建核对结果 + 生成器参数

用法: python synth_scores.py --entities all   |   --entities machine-2-3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M1_SCORES = M1 / "scores"
SYNTH_ROOT = HERE / "synth"
GEN_SEED = 12345           # 合成生成专用 rng（与 fit_idx 的 rng 分离）
N_SYN_CAP = 5000


# ---- 复刻 m1 的检测器构建 + scorer（必须与 dump_scores.py 一致）----
def build_detector(det, params, seed):
    if det == "OCSVM":
        clf = OneClassSVM(kernel="rbf", gamma="scale", nu=params.get("nu", 0.5))
        return clf, lambda c, X: -c.decision_function(X)
    if det == "LOF":
        clf = LocalOutlierFactor(n_neighbors=params.get("n_neighbors", 20), novelty=True)
        return clf, lambda c, X: -c.score_samples(X)
    if det == "IForest":
        clf = IsolationForest(n_estimators=params.get("n_estimators", 100),
                              random_state=params.get("random_state", seed), n_jobs=-1)
        return clf, lambda c, X: -c.score_samples(X)
    raise ValueError(det)


def load_raw(data_root, entity):
    root = Path(data_root)
    tr = np.loadtxt(root / "train" / f"{entity}.txt", delimiter=",", dtype=np.float32)
    if tr.ndim == 1:
        tr = tr[:, None]
    return tr


def zscore_fit(train):
    mean = train.mean(0).astype(np.float32)
    std = train.std(0).astype(np.float32)
    std[std == 0.0] = 1.0
    return mean, std


# ---- 生成器（输入/输出均为 z 空间 (N,D) 点）----
def gen_subanomaly(X, rng, frac=0.3):
    """随机 ~frac 维施加 spike/scale/shift 之一。仿 CARLA SubAnomaly 的特征级点版（中档真实性）。"""
    N, D = X.shape
    out = X.copy()
    k = max(1, int(round(frac * D)))
    for i in range(N):
        dims = rng.choice(D, k, replace=False)
        op = rng.integers(0, 3)
        if op == 0:        # spike：选定维设为 ±大值
            out[i, dims] = rng.choice([-1.0, 1.0], k) * rng.uniform(4.0, 8.0, k)
        elif op == 1:      # scale：选定维乘以放大因子（含反号）
            out[i, dims] = X[i, dims] * (rng.choice([-1.0, 1.0], k) * rng.uniform(3.0, 6.0, k))
        else:              # shift：选定维加偏移
            out[i, dims] = X[i, dims] + rng.choice([-1.0, 1.0], k) * rng.uniform(3.0, 6.0, k)
    return out.astype(np.float32)


def gen_noise(X, rng, k=3.0):
    """全维加 N(0,k²)（低档真实性）。"""
    return (X + rng.normal(0.0, k, size=X.shape)).astype(np.float32)


def process(det, entity, args):
    cell = M1_SCORES / det / entity
    if not (cell / "meta.json").exists():
        print(f"[skip] {det}/{entity} 无 m1 meta")
        return None
    meta = json.load(open(cell / "meta.json", encoding="utf-8"))
    S_normal_m1 = np.load(cell / "S_normal.npy")
    seed = meta["seed"]
    train_cap = meta["fit_subsample_train_cap"]
    params = meta["detector_params"]
    tr = load_raw(meta["data_root"], entity)
    n_train = tr.shape[0]
    assert n_train == meta["n_train"], f"raw train len {n_train} != m1 {meta['n_train']}"
    mean, std = zscore_fit(tr)
    trn = ((tr - mean) / std).astype(np.float32)

    # 复现 m1 fit_idx（同 seed/同 choice），held-out = 补集
    rng_fit = np.random.default_rng(seed)
    if train_cap and n_train > train_cap:
        fit_idx = rng_fit.choice(n_train, train_cap, replace=False)
    else:
        fit_idx = np.arange(n_train)
    held_mask = np.ones(n_train, dtype=bool)
    held_mask[fit_idx] = False
    held_idx = np.where(held_mask)[0]

    clf, scorer = build_detector(det, params, seed)
    t0 = time.time()
    clf.fit(trn[fit_idx])
    # 重建核对：重打全训练集 ≈ m1 S_normal
    s_norm_re = np.asarray(scorer(clf, trn), dtype=np.float32)
    denom = float(np.max(np.abs(S_normal_m1))) + 1e-9
    rel_max_diff = float(np.max(np.abs(s_norm_re - S_normal_m1)) / denom)
    repro_ok = rel_max_diff < 1e-3
    print(f"[{det}/{entity}] repro rel_max_diff={rel_max_diff:.2e} "
          f"{'OK' if repro_ok else '❌MISMATCH'} fit{trn[fit_idx].shape} held{held_idx.shape} "
          f"[{time.time()-t0:.1f}s]")
    if not repro_ok:
        print(f"  ⚠ 重建对不上 m1 S_normal，跳过该 cell（口径不可信）")
        return {"det": det, "entity": entity, "repro_ok": False, "rel_max_diff": rel_max_diff}

    # held-out 正常点 → 生成器 → 合成异常 → 打分
    rng_gen = np.random.default_rng(GEN_SEED)
    n_held = len(held_idx)
    n_syn = min(n_held, N_SYN_CAP)
    held_pts = trn[held_idx][rng_gen.choice(n_held, n_syn, replace=False)] if n_held > n_syn else trn[held_idx]
    # train-fold 对照（泄漏消融）：从 fit_idx 抽同量
    rng_gen2 = np.random.default_rng(GEN_SEED + 1)
    fold_pts = trn[fit_idx][rng_gen2.choice(len(fit_idx), n_syn, replace=False)]

    out_dir = SYNTH_ROOT / det / entity
    out_dir.mkdir(parents=True, exist_ok=True)
    rng_a = np.random.default_rng(GEN_SEED + 10)
    rng_b = np.random.default_rng(GEN_SEED + 11)
    rng_c = np.random.default_rng(GEN_SEED + 12)
    syn_sub_held = np.asarray(scorer(clf, gen_subanomaly(held_pts, rng_a)), dtype=np.float32)
    syn_sub_fold = np.asarray(scorer(clf, gen_subanomaly(fold_pts, rng_b)), dtype=np.float32)
    syn_noise_held = np.asarray(scorer(clf, gen_noise(held_pts, rng_c)), dtype=np.float32)
    np.save(out_dir / "S_syn_subanomaly_heldout.npy", syn_sub_held)
    np.save(out_dir / "S_syn_subanomaly_trainfold.npy", syn_sub_fold)
    np.save(out_dir / "S_syn_noise_heldout.npy", syn_noise_held)

    smeta = {
        "detector": det, "entity": entity, "granularity": "point-level (window=1)",
        "repro_ok": True, "repro_rel_max_diff": rel_max_diff,
        "n_train": n_train, "n_fit": int(len(fit_idx)), "n_heldout": int(n_held),
        "n_syn": int(n_syn), "gen_seed": GEN_SEED,
        "generators": {"subanomaly": {"frac": 0.3, "ops": ["spike", "scale", "shift"]},
                       "noise": {"k": 3.0}},
        "S_syn_subanomaly_heldout_range": [float(syn_sub_held.min()), float(syn_sub_held.max())],
        "S_normal_range_m1": meta["S_normal_range"],
        "note": "held-out=train pts NOT in m1 fit subsample; same detector (verified) -> same scale.",
    }
    (out_dir / "meta.json").write_text(json.dumps(smeta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  S_syn: sub_held{syn_sub_held.shape}[{syn_sub_held.min():.3f},{syn_sub_held.max():.3f}] "
          f"sub_fold{syn_sub_fold.shape} noise_held{syn_noise_held.shape} -> {out_dir}")
    return {"det": det, "entity": entity, "repro_ok": True, "rel_max_diff": rel_max_diff, "n_syn": int(n_syn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--entities", default="machine-2-3", help="'all' | 逗号分隔实体名")
    ap.add_argument("--detectors", default="IForest,LOF,OCSVM")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    if args.entities == "all":
        sets = [{p.name for p in (M1_SCORES / d).glob("*") if p.is_dir()} for d in detectors
                if (M1_SCORES / d).exists()]
        entities = sorted(set.intersection(*sets)) if sets else []
    else:
        entities = [e.strip() for e in args.entities.split(",") if e.strip()]
    print(f"[synth] detectors={detectors} entities={len(entities)}")
    manifest = []
    for ent in entities:
        for det in detectors:
            r = process(det, ent, args)
            if r:
                manifest.append(r)
    SYNTH_ROOT.mkdir(parents=True, exist_ok=True)
    (SYNTH_ROOT / "synth_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    bad = [f"{m['det']}/{m['entity']}" for m in manifest if not m["repro_ok"]]
    print(f"\n[synth] done. {len(manifest)} cells. 重建失败: {bad if bad else 'NONE ✓'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
