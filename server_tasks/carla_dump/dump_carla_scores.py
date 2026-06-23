#!/usr/bin/env python
"""里程碑① CARLA 线 · 服务器任务 — dump_carla_scores.py  （在 GPU 服务器上运行）

复现/训练 CARLA（默认 GenIAS+CARLA，可 --mode stock），捕获 CARLA 逐窗口分数并存成与
本地经典检测器【完全同格式】的产物，使本地 `experiments/m1_oracle_gap/oracle_gap.py` 可直接消费：
    <out-dir>/{S_normal.npy, S_test.npy, y_test.npy, meta.json}

红线①：只读 `.复现项目`，不改其中任何文件。GenIAS 注入与分数捕获全部走 SCT 侧 monkeypatch
（GenIAS 注入复用 .复现项目 自带的 carla_genias_hook；分数捕获用本目录 sct_carla_score_hook）。
本机（本地 CPU）严禁运行本脚本——它需 GPU/长训练，属服务器任务。

用法（在服务器 .复现项目 根目录的同级有本 SCT 仓库；按 RUN_ON_SERVER.md）：
  # GenIAS+CARLA（匹配文档 best-F1≈0.59；需 SMD GenIAS Stage-4 ckpt）
  python dump_carla_scores.py --mode genias \
      --repro-root /path/to/.复现项目 \
      --genias-ckpt outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt \
      --entity machine-2-3 \
      --out-dir /path/to/self-calibrating-threshold/artifacts/carla/machine-2-3
  # 或 stock CARLA（无需 GenIAS ckpt）
  python dump_carla_scores.py --mode stock --repro-root /path/to/.复现项目 \
      --entity machine-2-3 --out-dir .../artifacts/carla/machine-2-3
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repro-root", required=True,
                    help="服务器上 .复现项目（genias-repro）根目录绝对路径")
    ap.add_argument("--entity", default="machine-2-3")
    ap.add_argument("--fname", default=None, help="CARLA fname，默认 <entity>.txt")
    ap.add_argument("--mode", choices=["genias", "stock"], default="genias")
    ap.add_argument("--genias-ckpt", default=None,
                    help="mode=genias 必填：相对 repro-root 的 SMD GenIAS Stage-4 ckpt")
    ap.add_argument("--input-dim", type=int, default=38)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--config-env", default="configs/env.yml")
    ap.add_argument("--config-pretext", default="configs/pretext/carla_pretext_smd.yml")
    ap.add_argument("--config-classification",
                    default="configs/classification/carla_classification_smd.yml")
    ap.add_argument("--out-dir", required=True, help="产物落盘目录（建议 .../artifacts/carla/<entity>）")
    ap.add_argument("--require-gpu", action="store_true",
                    help="无 GPU 直接报错退出（防止误在本地 CPU 跑）")
    ap.add_argument("--gpu", default=None,
                    help="手动指定 GPU index（覆盖自动选卡）；不传则自动选最空闲卡（见 pick_gpu.py）")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    repro = Path(args.repro_root).resolve()
    carla_root = repro / "third_party" / "CARLA"
    if not carla_root.exists():
        print(f"[FATAL] CARLA not found at {carla_root}", file=sys.stderr)
        return 2
    fname = args.fname or f"{args.entity}.txt"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 自动选卡：在 import torch 前设 CUDA_VISIBLE_DEVICES（选最空闲卡，避开被占用的）----
    sys.path.insert(0, str(HERE))
    from pick_gpu import auto_select_gpu
    auto_select_gpu(args.gpu)

    import torch
    if args.require_gpu and not torch.cuda.is_available():
        print("[FATAL] --require-gpu 但 torch.cuda 不可用（本脚本不许在 CPU 上跑深度训练）",
              file=sys.stderr)
        return 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[carla-dump] device={device} mode={args.mode} entity={args.entity}")

    # sys.path：repro 根 + src + CARLA（与 run_smd_genias_carla.py 一致）
    sys.path.insert(0, str(repro))
    sys.path.insert(0, str(repro / "src"))
    sys.path.insert(0, str(carla_root))
    sys.path.insert(0, str(HERE))  # 本目录的 sct_carla_score_hook

    # ---- 安装 hooks（务必在 import/runpy CARLA 脚本前）----
    ckpt_cfg = {}
    if args.mode == "genias":
        if not args.genias_ckpt:
            print("[FATAL] mode=genias 需 --genias-ckpt", file=sys.stderr)
            return 2
        from src.baseline_backbone.carla_genias_hook import apply_carla_genias_patch
        ckpt_path = str((repro / args.genias_ckpt))
        if not Path(ckpt_path).exists():
            print(f"[FATAL] GenIAS ckpt 不存在: {ckpt_path}\n"
                  f"  需先在服务器训练 Stage-4（见 RUN_ON_SERVER.md），或改 --mode stock", file=sys.stderr)
            return 2
        ckpt_cfg = apply_carla_genias_patch(genias_ckpt_path=ckpt_path,
                                            input_dim=args.input_dim, tau=args.tau,
                                            carla_root=str(carla_root))
        print(f"[carla-dump] GenIAS hook installed (ckpt={ckpt_path})")
    import sct_carla_score_hook as cap
    cap.install(str(carla_root))

    # ---- runpy: pretext + classification（cwd=CARLA_ROOT）----
    original_cwd = os.getcwd()
    try:
        os.chdir(str(carla_root))
        print(f"[carla-dump] === pretext (fname={fname}) ===")
        sys.argv = ["carla_pretext.py", "--config_env", args.config_env,
                    "--config_exp", args.config_pretext, "--fname", fname]
        runpy.run_path(str(carla_root / "carla_pretext.py"), run_name="__main__")
        print(f"[carla-dump] === classification (fname={fname}) ===")
        sys.argv = ["carla_classification.py", "--config_env", args.config_env,
                    "--config_exp", args.config_classification, "--fname", fname]
        cls_ns = runpy.run_path(str(carla_root / "carla_classification.py"), run_name="__main__")
    finally:
        os.chdir(original_cwd)

    reported_best_f1 = cls_ns.get("best_f1", None)

    # ---- 取回捕获快照，计算 S_normal/S_test/y_test ----
    snap = cap.get_captured()
    if snap is None:
        print("[FATAL] 未捕获到 pr_evaluate 快照（分类阶段可能未跑或 hook 失配）", file=sys.stderr)
        return 3
    maj = snap["majority_label"]
    S_test = np.asarray(snap["test_scores"], dtype=np.float32)
    y_test = np.asarray(snap["test_labels"], dtype=np.int8)
    if snap["train_probs"] is None:
        print("[FATAL] 未捕获到训练窗口 probs（S_normal 无法计算）。"
              "可能训练集 targets 非全 0（非 SMD？）或 get_predictions 调用顺序异常。", file=sys.stderr)
        return 3
    train_probs = np.asarray(snap["train_probs"])
    S_normal = (1.0 - train_probs[:, maj]).astype(np.float32)

    np.save(out_dir / "S_normal.npy", S_normal)
    np.save(out_dir / "S_test.npy", S_test)
    np.save(out_dir / "y_test.npy", y_test)
    pi = float(y_test.mean())
    meta = {
        "dataset": "SMD", "entity": args.entity, "detector": f"CARLA_{args.mode}",
        "window": 200, "stride": 5,
        "score_alignment": "window-level (CARLA per-window); S_normal=train windows, S_test=test windows",
        "score_orientation": "higher=more_anomalous (1 - probs[:,majority_label])",
        "majority_label": maj,
        "normalization": "CARLA internal (per its data loaders); scores are P(anomaly)-like in [0,1]",
        "mode": args.mode, "genias_ckpt": args.genias_ckpt, "genias_ckpt_config": ckpt_cfg,
        "tau": args.tau, "input_dim": args.input_dim,
        "n_train": int(S_normal.shape[0]), "n_test": int(S_test.shape[0]),
        "anom_ratio_pi": pi, "n_anom": int(y_test.sum()),
        "captured_best_f1": snap["best_f1"], "captured_best_threshold": snap["best_threshold"],
        "carla_reported_best_f1": (float(reported_best_f1)
                                   if reported_best_f1 is not None else None),
        "device": device, "repro_root": str(repro),
        "note": "SCT-side monkeypatch capture; SMD train-all-normal assumption. NOT locally verified.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- self-check（服务器侧立即核对）----
    print("\n===== CARLA dump self-check =====")
    print(f" S_normal {S_normal.shape} range[{S_normal.min():.4f},{S_normal.max():.4f}]")
    print(f" S_test   {S_test.shape} range[{S_test.min():.4f},{S_test.max():.4f}]")
    print(f" y_test   {y_test.shape} π={100*pi:.2f}% anom={int(y_test.sum())}")
    print(f" majority_label={maj}")
    print(f" captured best_f1={snap['best_f1']:.4f}  CARLA-reported best_f1={reported_best_f1}")
    try:
        from sklearn.metrics import roc_auc_score
        au = roc_auc_score(y_test, S_test)
        print(f" AUROC(S_test,y_test)={au:.4f}  (应>0.5；接近文档 best-F1≈0.59 时 AUROC 应明显>0.5)")
        if au < 0.5:
            print(" ⚠ AUROC<0.5：分数方向可能反了，检查 majority_label / scores 定义")
    except Exception as e:
        print(f" AUROC check skipped: {e}")
    consistent = (reported_best_f1 is None or abs(snap["best_f1"] - float(reported_best_f1)) < 1e-3)
    print(f" 一致性(captured vs reported best_f1): {'OK' if consistent else '⚠ 不一致，复核 hook'}")
    print(f"[carla-dump] saved -> {out_dir}")
    print("[carla-dump] 下一步：把本目录 scp/rsync 回本地 artifacts/carla/<entity>/，"
          "本地用 oracle_gap.py 消费（见 RUN_ON_SERVER.md 末尾）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
