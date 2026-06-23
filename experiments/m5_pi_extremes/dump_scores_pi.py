#!/usr/bin/env python
"""里程碑⑤ — dump_scores_pi.py：UCR/SWAN(DCdetector npy) → S_normal/S_test/y_test（m1 同口径）

把 π 两端极端数据集接进经典检测器管线，产物格式与 m1 完全一致，供 oracle_gap / m3 calibrate 直接消费。
检测器配方复用 m2 `synth_scores.build_detector`（OCSVM/LOF/IForest，与 m1–m3 同）；labels 由
`labeled_anomalies.csv` 的 anomaly_sequences 展开（同 eval_table3_classic）。逐点(window=1)、特征按 train
z-score、原始 decision 分数不逐分数 z-norm、fit 子采样 train(seed42,cap2万) 后对全 train 打 S_normal、对 test 打 S_test。
本地 CPU，无 GPU。

用法: python dump_scores_pi.py --dataset UCR --entities all
      python dump_scores_pi.py --dataset SWAN --entities all
"""
from __future__ import annotations
import argparse, ast, csv, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
M2 = HERE.parent / "m2_synthetic_calibration"
sys.path.insert(0, str(M2))
from synth_scores import build_detector   # noqa: E402  复用 m1–m3 同款检测器配方
SCORES_ROOT = HERE / "scores"
DATA_ROOT = Path("D:/科研/华为2012团队/其他传感器数据合成/code/KDD2023-DCdetector/dataset")
SEED, TRAIN_CAP = 42, 20000


def labels_from_csv(csv_path, chan, n):
    lb = np.zeros(n, dtype=np.int8)
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r["chan_id"] == chan:
            for s, e in ast.literal_eval(r["anomaly_sequences"]):
                lb[max(0, s):min(n, e + 1)] = 1
            return lb
    raise KeyError(f"{chan} not in {csv_path}")


def list_entities(dataset):
    d = DATA_ROOT / dataset
    if dataset == "SWAN":
        return ["SWAN"]
    return sorted(p.stem for p in (d / "train").glob("*.npy"))


def load_entity(dataset, entity):
    d = DATA_ROOT / dataset
    if dataset == "SWAN":
        tr = np.load(d / "train" / "SWAN.npy").astype(np.float32)
        te = np.load(d / "test" / "SWAN.npy").astype(np.float32)
    else:  # UCR
        tr = np.load(d / "train" / f"{entity}.npy").astype(np.float32)
        te = np.load(d / "test" / f"{entity}.npy").astype(np.float32)
    if tr.ndim == 1:
        tr = tr[:, None]
    if te.ndim == 1:
        te = te[:, None]
    lb = labels_from_csv(d / "labeled_anomalies.csv", entity, te.shape[0])
    return tr, te, lb


def dump_one(dataset, entity, detectors):
    tr, te, lb = load_entity(dataset, entity)
    mean = tr.mean(0); std = tr.std(0); std[std == 0] = 1.0
    trn = ((tr - mean) / std).astype(np.float32); ten = ((te - mean) / std).astype(np.float32)
    rng = np.random.default_rng(SEED)
    Xfit = trn[rng.choice(len(trn), TRAIN_CAP, replace=False)] if len(trn) > TRAIN_CAP else trn
    pi = float(lb.mean())
    print(f"\n[{dataset}/{entity}] train{tr.shape}->fit{Xfit.shape} test{te.shape} "
          f"anom={int(lb.sum())}/{len(lb)} (π={100*pi:.2f}%)")
    for det in detectors:
        t0 = time.time()
        clf, scorer = build_detector(det, {}, SEED)
        clf.fit(Xfit)
        s_norm = np.asarray(scorer(clf, trn), dtype=np.float32)
        s_test = np.asarray(scorer(clf, ten), dtype=np.float32)
        d = SCORES_ROOT / det / entity
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "S_normal.npy", s_norm); np.save(d / "S_test.npy", s_test)
        np.save(d / "y_test.npy", lb.astype(np.int8))
        meta = {"dataset": dataset, "entity": entity, "detector": det, "window": 1, "stride": 1,
                "score_alignment": "point-level i<->i 1:1 (window=1)",
                "score_orientation": "higher=more_anomalous",
                "normalization": "feature zscore by TRAIN stats; decision scores NOT re-znormed",
                "seed": SEED, "fit_subsample_train_cap": TRAIN_CAP, "n_fit": int(len(Xfit)),
                "n_train": int(len(s_norm)), "n_test": int(len(s_test)),
                "anom_ratio_pi": pi, "n_anom": int(lb.sum()), "n_dims": int(tr.shape[1]),
                "data_root": str(DATA_ROOT / dataset)}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {det:8s} S_normal{s_norm.shape} S_test{s_test.shape} [{time.time()-t0:.1f}s]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=["UCR", "SWAN"])
    ap.add_argument("--entities", default="all")
    ap.add_argument("--detectors", default="IForest,LOF,OCSVM")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ents = list_entities(args.dataset) if args.entities == "all" else \
        [e.strip() for e in args.entities.split(",") if e.strip()]
    dets = [d.strip() for d in args.detectors.split(",") if d.strip()]
    print(f"[m5-dump] {args.dataset} entities={len(ents)} detectors={dets} data={DATA_ROOT/args.dataset}")
    for e in ents:
        dump_one(args.dataset, e, dets)
    print(f"\n[m5-dump] done -> {SCORES_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
