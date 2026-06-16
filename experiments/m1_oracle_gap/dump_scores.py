#!/usr/bin/env python
"""里程碑① 阶段B — dump_scores.py

在 SMD 上跑通 classic 无监督检测器（IsolationForest / LOF / OCSVM），捕获并保存
SCT 取阈值所需的稳定输入：
  S_normal.npy : 检测器在【训练正常集】上的逐点分数（部署可得的正常分布）
  S_test.npy   : 检测器在测试集上的逐点分数
  y_test.npy   : 与 S_test 对齐的逐点标签 (0/1)
  meta.json    : 对齐元数据（窗口=1/stride=1/窗口↔点 1:1、归一化、检测器超参、π 等）

底座决策见 PLAN.md §0：CARLA 分数已清理且 CPU 重训命中红线④，故用 classic 检测器
（复现项目已在 SMD 28 实体跑通）。只读 `.复现项目`/OmniAnomaly 原始数据；所有产物落
SCT/experiments/m1_oracle_gap/scores/。

关键工程点（PLAN.md §3）：S_normal 与 S_test 必须【同尺度】——同一 fit 的检测器对
train/test 各自打【原始 decision 分数】，不做逐分数 z-norm（这样 θ 可从 S_normal 搬到
S_test）。特征侧按 train 统计量 z-score（与 eval_table3_classic.py 一致）。

用法:
  python dump_scores.py --entities machine-2-3
  python dump_scores.py --entities all          # 全 28 实体
  python dump_scores.py --entities machine-2-3,machine-1-1 --detectors IForest,OCSVM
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
SCORES_ROOT = HERE / "scores"
# 只读原始数据（与 eval_table3_classic.py 的 SMD 候选路径一致）
DATA_CANDIDATES = [
    Path("D:/科研/华为2012团队/其他传感器数据合成/code/OmniAnomaly/ServerMachineDataset"),
    Path("D:/科研/华为2012团队/其他传感器数据合成/code/.复现项目/data/raw/SMD"),
]
# 复现项目 classic_results.md 的 machine-* 参考 best-F1（仅作 meta 记录/外部核对，不参与计算）
REF_BESTF1 = {  # entity -> {det: bestF1}
    "machine-2-3": {"OCSVM": 0.5700, "LOF": 0.2293, "IForest": 0.4672},
}


def resolve_data_dir() -> Path:
    for c in DATA_CANDIDATES:
        if c.exists():
            return c
    raise FileNotFoundError(
        "找不到 SMD 原始数据，试过:\n  " + "\n  ".join(str(c) for c in DATA_CANDIDATES))


def load_entity(root: Path, entity: str):
    tr = np.loadtxt(root / "train" / f"{entity}.txt", delimiter=",", dtype=np.float32)
    te = np.loadtxt(root / "test" / f"{entity}.txt", delimiter=",", dtype=np.float32)
    lb = np.loadtxt(root / "test_label" / f"{entity}.txt", dtype=np.float32).ravel().astype(np.int8)
    if tr.ndim == 1:
        tr = tr[:, None]
    if te.ndim == 1:
        te = te[:, None]
    return tr, te, lb


def list_entities(root: Path):
    return sorted(p.stem for p in (root / "train").glob("*.txt"))


def zscore_fit(train: np.ndarray):
    mean = train.mean(axis=0).astype(np.float32)
    std = train.std(axis=0).astype(np.float32)
    std[std == 0.0] = 1.0
    return mean, std


# ---- 检测器：fit 在(下采样)train，对任意 X 打【原始】分数，越大越异常 -----------
def make_detector(name: str, args):
    if name == "OCSVM":
        clf = OneClassSVM(kernel="rbf", gamma="scale", nu=args.nu)
        return clf, lambda c, X: -c.decision_function(X)
    if name == "LOF":
        clf = LocalOutlierFactor(n_neighbors=args.lof_neighbors, novelty=True)
        return clf, lambda c, X: -c.score_samples(X)
    if name == "IForest":
        clf = IsolationForest(n_estimators=args.if_trees, random_state=args.seed, n_jobs=-1)
        return clf, lambda c, X: -c.score_samples(X)
    raise ValueError(f"unknown detector {name}")


DET_PARAMS = {
    "OCSVM": lambda a: {"kernel": "rbf", "gamma": "scale", "nu": a.nu},
    "LOF": lambda a: {"n_neighbors": a.lof_neighbors, "novelty": True},
    "IForest": lambda a: {"n_estimators": a.if_trees, "random_state": a.seed},
}


def dump_one(root: Path, entity: str, detectors, args) -> dict:
    tr, te, lb = load_entity(root, entity)
    mean, std = zscore_fit(tr)
    trn = ((tr - mean) / std).astype(np.float32)
    ten = ((te - mean) / std).astype(np.float32)
    rng = np.random.default_rng(args.seed)
    # fit 用下采样(提速，与 eval_table3_classic 同口径)，但【score 用全量 train】得 S_normal
    if args.train_cap and len(trn) > args.train_cap:
        fit_idx = rng.choice(len(trn), args.train_cap, replace=False)
        Xfit = trn[fit_idx]
    else:
        fit_idx = np.arange(len(trn))
        Xfit = trn
    pi = float(lb.mean())
    out = {"entity": entity, "pi": pi, "n_train": int(len(trn)), "n_test": int(len(ten)),
           "n_anom": int(lb.sum()), "detectors": {}}
    print(f"\n[{entity}] train{tr.shape}->fit{Xfit.shape} test{te.shape} "
          f"anom={lb.sum()}/{len(lb)} (π={100*pi:.2f}%)")
    for name in detectors:
        t0 = time.time()
        clf, scorer = make_detector(name, args)
        clf.fit(Xfit)
        s_norm = np.asarray(scorer(clf, trn), dtype=np.float32)   # 全训练集
        s_test = np.asarray(scorer(clf, ten), dtype=np.float32)
        # 落盘
        d = SCORES_ROOT / name / entity
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "S_normal.npy", s_norm)
        np.save(d / "S_test.npy", s_test)
        np.save(d / "y_test.npy", lb.astype(np.int8))
        meta = {
            "dataset": "SMD", "entity": entity, "detector": name,
            "window": 1, "stride": 1,
            "score_alignment": "point-level i<->i 1:1 (window=1)",
            "score_orientation": "higher=more_anomalous",
            "normalization": "feature zscore by TRAIN stats; detector decision scores NOT re-znormed (train/test same scale)",
            "detector_params": DET_PARAMS[name](args),
            "fit_subsample_train_cap": args.train_cap, "n_fit": int(len(Xfit)),
            "seed": args.seed,
            "n_train": int(len(s_norm)), "n_test": int(len(s_test)),
            "anom_ratio_pi": pi, "n_anom": int(lb.sum()),
            "data_root": str(root),
            "S_normal_range": [float(s_norm.min()), float(s_norm.max())],
            "S_test_range": [float(s_test.min()), float(s_test.max())],
            "ref_bestF1_classic_results_md": REF_BESTF1.get(entity, {}).get(name),
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        out["detectors"][name] = {
            "S_normal_range": meta["S_normal_range"], "S_test_range": meta["S_test_range"],
            "dt_s": round(time.time() - t0, 1)}
        print(f"  {name:8s} dumped S_normal{s_norm.shape} S_test{s_test.shape} "
              f"[{time.time()-t0:.1f}s] -> {d}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--entities", default="machine-2-3",
                    help="'all' | 逗号分隔实体名，如 machine-2-3,machine-1-1")
    ap.add_argument("--detectors", default="IForest,LOF,OCSVM")
    ap.add_argument("--train-cap", type=int, default=20000)
    ap.add_argument("--nu", type=float, default=0.5)
    ap.add_argument("--lof-neighbors", type=int, default=20)
    ap.add_argument("--if-trees", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    root = resolve_data_dir()
    print(f"[dump] data_root={root}")
    all_ents = list_entities(root)
    if args.entities == "all":
        entities = all_ents
    else:
        entities = [e.strip() for e in args.entities.split(",") if e.strip()]
        miss = [e for e in entities if e not in all_ents]
        if miss:
            raise ValueError(f"未知实体 {miss}；可用前几: {all_ents[:5]}")
    detectors = [d.strip() for d in args.detectors.split(",") if d.strip()]
    print(f"[dump] entities({len(entities)})={entities if len(entities)<=6 else entities[:6]+['...']}")
    print(f"[dump] detectors={detectors} train_cap={args.train_cap} seed={args.seed}")

    manifest = {"detectors": detectors, "entities": entities, "seed": args.seed,
                "results": []}
    for ent in entities:
        manifest["results"].append(dump_one(root, ent, detectors, args))
    SCORES_ROOT.mkdir(parents=True, exist_ok=True)
    (SCORES_ROOT / "dump_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[dump] done. manifest -> {SCORES_ROOT/'dump_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
