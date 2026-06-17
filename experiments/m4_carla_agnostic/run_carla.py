#!/usr/bin/env python
"""里程碑④ 阶段B — run_carla.py

把 m3 的抗漂移 π 估计（drift_excess / drift_synthEM / naive_excess）封装成**对任意检测器**
的 S_normal/S_test/(S_syn) 可调用入口。**复用 m3 `drift_robust_pi.calibrate`，不另写。**
用于：CARLA 分数回传后一键出表；本地用经典分数自测，保证回传即跑。

★真实标签隔离：标定全走 m3 calibrate（签名禁 y_test）；y_test 仅事后 F1/ORR + 诊断 π̂/π。
公平性铁律：θ 一律过 m1 `f1_at_threshold` 同一管线。

用法：
  自测（用经典分数复现 m3，证明封装无失真）：python run_carla.py --self-test
  CARLA（分数回传后）：python run_carla.py --scores-root scores --detectors CARLA_genias --entities machine-2-3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
M1 = HERE.parent / "m1_oracle_gap"
M2_SYNTH = HERE.parent / "m2_synthetic_calibration" / "synth"
M3 = HERE.parent / "m3_drift_robust_pi"
SCORES_ROOT = HERE / "scores"
RESULTS = HERE / "results"
sys.path.insert(0, str(M1))
sys.path.insert(0, str(M3))
from oracle_gap import f1_at_threshold, oracle_best_f1     # noqa: E402  公平性铁律
from drift_robust_pi import calibrate, MODES, selfcheck    # noqa: E402  复用 m3 标定（含隔离）


def _load_syn(cell_dir, syn_explicit=None):
    """S_syn 来源：显式路径 > cell_dir/S_syn.npy（CARLA 服务器产）> None（跳过 synthEM）。"""
    if syn_explicit and Path(syn_explicit).exists():
        return np.load(syn_explicit)
    p = Path(cell_dir) / "S_syn.npy"
    if p.exists():
        return np.load(p)
    return None


def evaluate_cell(detector, entity, cell_dir, syn_explicit=None):
    cell_dir = Path(cell_dir)
    S_normal = np.load(cell_dir / "S_normal.npy")
    S_test = np.load(cell_dir / "S_test.npy")
    y_test = np.load(cell_dir / "y_test.npy").astype(int)        # 仅评估/诊断
    S_syn = _load_syn(cell_dir, syn_explicit)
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
        r["pi_ratio"] = (cal["pi_hat"] / pi_true) if pi_true > 0 else None
        r["drift_a"] = cal["a"]; r["drift_b"] = cal["b"]
        methods[mode] = r
    return {"detector": detector, "entity": entity, "pi": pi_true, "auroc": auroc,
            "oracle_f1": orc_f1, "has_synth": S_syn is not None, "methods": methods}


def run(scores_root, detectors, entities, syn_explicit=None, tag="carla"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    allr = []
    for ent in entities:
        for det in detectors:
            cell = Path(scores_root) / det / ent
            if not (cell / "S_test.npy").exists():
                print(f"[skip] {det}/{ent}: 无分数 ({cell})  ← 待服务器回传？")
                continue
            r = evaluate_cell(det, ent, cell, syn_explicit)
            allr.append(r)
            print(f"\n[{det}/{ent}] π={100*r['pi']:.2f}% AUROC={r['auroc']:.3f} oracleF1={r['oracle_f1']:.4f} "
                  f"synth={'Y' if r['has_synth'] else 'N'}")
            for m, mm in r["methods"].items():
                pr = mm["pi_ratio"]
                print(f"    {m:14s} π̂={mm['pi_hat']:.4f} (π̂/π={pr:.2f}) θ={mm['theta']:.4g} "
                      f"F1={mm['f1']:.4f} ORR={mm['orr']:.3f} [b={mm['drift_b']:.2f}]")
    if allr:
        (RESULTS / f"{tag}_results.json").write_text(json.dumps(allr, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
        print(f"\n[run_carla] {len(allr)} cells -> {RESULTS/f'{tag}_results.json'}")
    else:
        print("\n[run_carla] 0 cells（CARLA 分数尚未回传；本脚本已就绪，回传后一键即跑）")
    return allr


def self_test():
    """用经典分数(m1)+m2 mixed 合成跑封装，复现 m3 drift_excess 数字 → 证明封装无失真、口径一致。"""
    selfcheck()  # m3 隔离断言
    m3res = json.loads((M3 / "results" / "m3_all_results.json").read_text(encoding="utf-8"))
    m3by = {(r["detector"], r["entity"]): r for r in m3res}
    checks = [("IForest", "machine-2-3"), ("OCSVM", "machine-2-3"), ("LOF", "machine-1-1")]
    print("=== self-test: 封装复现 m3 (drift_excess/naive_excess ORR & π̂) ===")
    ok = True
    for det, ent in checks:
        cell = M1 / "scores" / det / ent
        sdir = M2_SYNTH / det / ent
        syn = None
        if (sdir / "S_syn_subanomaly_heldout.npy").exists():
            syn = np.concatenate([np.load(sdir / "S_syn_subanomaly_heldout.npy"),
                                  np.load(sdir / "S_syn_noise_heldout.npy")])
            np.save(cell / "_tmp_syn.npy", syn)  # 临时给 _load_syn 用
        r = evaluate_cell(det, ent, cell, syn_explicit=str(cell / "_tmp_syn.npy") if syn is not None else None)
        (cell / "_tmp_syn.npy").unlink(missing_ok=True)
        ref = m3by[(det, ent)]["methods"]
        for mode in ["naive_excess", "drift_excess", "drift_synthEM"]:
            if mode not in r["methods"] or mode not in ref:
                continue
            got = r["methods"][mode]["orr"]; exp = ref[mode]["orr"]
            gp = r["methods"][mode]["pi_hat"]; ep = ref[mode]["pi_hat"]
            match = abs(got - exp) < 1e-6 and abs(gp - ep) < 1e-6
            ok = ok and match
            print(f"  {det}/{ent} {mode:14s} ORR got={got:.4f} exp={exp:.4f} π̂ got={gp:.4f} exp={ep:.4f} "
                  f"{'OK' if match else '❌MISMATCH'}")
    print("[self-test]", "PASS ✓ 封装与 m3 逐位一致，口径无失真" if ok else "FAIL ❌ 封装失真，需排查")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--scores-root", default=str(SCORES_ROOT))
    ap.add_argument("--detectors", default="CARLA_genias")
    ap.add_argument("--entities", default="machine-2-3")
    ap.add_argument("--syn", default=None, help="显式 S_syn 路径（CARLA synth 分数）")
    ap.add_argument("--tag", default="carla")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if args.self_test:
        return 0 if self_test() else 1
    selfcheck()
    dets = [d.strip() for d in args.detectors.split(",") if d.strip()]
    ents = [e.strip() for e in args.entities.split(",") if e.strip()]
    run(args.scores_root, dets, ents, syn_explicit=args.syn, tag=args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
