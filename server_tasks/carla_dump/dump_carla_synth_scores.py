#!/usr/bin/env python
"""里程碑④ (iii) synth-prior 翻身 · 服务器任务 — dump_carla_synth_scores.py  (GPU 服务器运行)

产出 **真 GenIAS 合成异常经 CARLA 打分的 S_syn**，与 CARLA 的 S_normal/S_test 同尺度(1−probs[:,maj])，
供本地 m4 测 sim-to-real gap 与 drift_synthEM 是否翻身（m2 经典底座被 sim-to-real 拖成低估）。

红线①：只读 `.复现项目`，全程 SCT 侧调用其 API、不改其文件。本机零训练（仅服务器跑）。

做法（复用 CARLA 真组件，最小重构）：
  1. create_config → p；按 carla_classification.py 的 SMD 分支建 train_dataset（拿 CARLA 归一化后窗口）。
  2. get_model + 载入分类阶段 ckpt p['classification_model']（**不重训**）。
  3. 迭代 train dataloader 收集【CARLA 归一化后】训练窗口 → 取子集。
  4. GenIASAdapter.from_checkpoint(genias_ckpt) 对这些窗口 generate_anomaly → 合成异常窗口（同归一化）。
  5. 复刻 get_predictions 核心：model(x,forward_pass='return_all')['output'] → softmax → probs；
     S_syn = 1 − probs[:, majority_label]（maj 取自主 dump 的 meta.json）。
  6. 存 S_syn.npy 到 out-dir（= artifacts/carla/<entity>/）。

⚠⚠ 本脚本**本地无法验证**（无 GPU/CARLA）；服务器侧请按 §verify 核对：S_syn shape、范围∈[0,1]、
   median(S_syn) 应明显高于 median(S_normal)（合成偏异常）。CARLA dataset/模型 API 若与此处假设不符，
   按报错微调（最可能在 step1 建 dataset 与 step3 取窗口字段名 'ts_org'/'anchor'）。若失配，里程碑④的
   (i)(ii)（dump_carla_scores.py）不受影响，(iii) 可延后。

用法:
  python dump_carla_synth_scores.py --repro-root $REPRO --entity machine-2-3 \
     --genias-ckpt outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt \
     --out-dir $SCT/artifacts/carla/machine-2-3 --require-gpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repro-root", required=True)
    ap.add_argument("--entity", default="machine-2-3")
    ap.add_argument("--fname", default=None)
    ap.add_argument("--genias-ckpt", required=True, help="相对 repro-root 的 SMD GenIAS Stage-4 ckpt")
    ap.add_argument("--input-dim", type=int, default=38)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--config-env", default="configs/env.yml")
    ap.add_argument("--config-classification", default="configs/classification/carla_classification_smd.yml")
    ap.add_argument("--out-dir", required=True, help="= artifacts/carla/<entity>/（与主 dump 同目录）")
    ap.add_argument("--n-syn", type=int, default=5000)
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--gpu", default=None,
                    help="手动指定 GPU index（覆盖自动选卡）；不传则自动选最空闲卡（见 pick_gpu.py）")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    repro = Path(args.repro_root).resolve()
    carla_root = repro / "third_party" / "CARLA"
    fname = args.fname or f"{args.entity}.txt"
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 自动选卡：在 import torch 前设 CUDA_VISIBLE_DEVICES（选最空闲卡，避开被占用的）----
    _here = Path(__file__).resolve().parent
    sys.path.insert(0, str(_here))
    from pick_gpu import auto_select_gpu
    auto_select_gpu(args.gpu)

    import torch
    if args.require_gpu and not torch.cuda.is_available():
        print("[FATAL] --require-gpu 但无 CUDA（本脚本禁在 CPU 跑深度推理）", file=sys.stderr); return 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # maj label：取自主 dump 的 meta.json
    maj = 0
    meta_p = out_dir / "meta.json"
    if meta_p.exists():
        maj = int(json.load(open(meta_p, encoding="utf-8")).get("majority_label", 0))
    print(f"[synth] device={device} entity={args.entity} majority_label={maj}")

    sys.path.insert(0, str(repro)); sys.path.insert(0, str(repro / "src")); sys.path.insert(0, str(carla_root))
    # GenIAS 注入（与主 dump 一致，保证生成器=训练时同一个）
    from src.baseline_backbone.carla_genias_hook import apply_carla_genias_patch
    from src.baseline_backbone.adapter import GenIASAdapter
    ckpt_path = str(repro / args.genias_ckpt)
    if not Path(ckpt_path).exists():
        print(f"[FATAL] GenIAS ckpt 不存在: {ckpt_path}", file=sys.stderr); return 2
    apply_carla_genias_patch(genias_ckpt_path=ckpt_path, input_dim=args.input_dim,
                             tau=args.tau, carla_root=str(carla_root))

    orig_cwd = os.getcwd()
    try:
        os.chdir(str(carla_root))
        from utils.config import create_config
        from utils.common_config import (get_train_transformations, get_val_transformations1,
                                          get_train_dataset, get_aug_train_dataset,
                                          get_val_dataloader, get_model, inject_sub_anomaly)
        import torch.nn.functional as F

        class _A:  # 复刻 carla_classification.py 的 args
            config_env = args.config_env; config_exp = args.config_classification; fname = fname
        p = create_config(args.config_env, args.config_classification, fname)

        # ---- step1: train_dataset（SMD 分支，对齐 carla_classification.py L52/L123）----
        train_tf = get_train_transformations(p)
        sanomaly = inject_sub_anomaly(p)                 # = GenIASAdapter（已被 patch）
        train_dataset = get_aug_train_dataset(p, train_tf, to_neighbors_dataset=True)
        # base_dataset 提供 mean/std（与分类阶段一致）
        base_dataset = get_train_dataset(p, train_tf, sanomaly, to_augmented_dataset=True)

        # ---- step2: 载入分类 ckpt（不重训）----
        model = get_model(p, p["pretext_model"]); model = torch.nn.DataParallel(model).to(device)
        ck = torch.load(p["classification_model"], map_location="cpu")
        model.module.load_state_dict(ck["model"]); model.eval()
        if "normal_label" in ck:
            maj = int(ck["normal_label"])
            print(f"[synth] majority_label 改用 ckpt normal_label={maj}")

        # ---- step3: 收集 CARLA 归一化后训练窗口 ----
        tr_dl = get_val_dataloader(p, train_dataset)
        wins = []
        for batch in tr_dl:
            ts = batch["anchor"] if "anchor" in batch else batch["ts_org"]
            ts = torch.as_tensor(ts).float()
            wins.append(ts)
            if sum(w.shape[0] for w in wins) >= args.n_syn:
                break
        X = torch.cat(wins, 0)[: args.n_syn]              # (N, W, D) 归一化窗口
        print(f"[synth] collected train windows X={tuple(X.shape)}")

        # ---- step4: GenIAS 生成合成异常（同归一化空间）----
        gen, _ = GenIASAdapter.from_checkpoint(ckpt_path, input_dim=args.input_dim, map_location="cpu")
        gen.tau = args.tau; gen.to(device)
        Xa = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 256):
                xb = X[i:i + 256].to(device)
                xa = gen(xb)                              # GenIASAdapter.__call__ → generate_anomaly
                Xa.append(torch.as_tensor(xa).float().cpu())
        Xa = torch.cat(Xa, 0)                            # (N, W, D) 合成异常窗口

        # ---- step5: 复刻 get_predictions 核心打分 ----
        probs_all = []
        with torch.no_grad():
            for i in range(0, Xa.shape[0], 256):
                xb = Xa[i:i + 256].to(device)
                bs, w, h = xb.shape
                res = model(xb.view(bs, h, w), forward_pass="return_all")
                out0 = res["output"][0]                   # 第 0 个聚类头
                probs_all.append(F.softmax(out0, dim=1).cpu().numpy())
        probs = np.concatenate(probs_all, 0)
        S_syn = (1.0 - probs[:, maj]).astype(np.float32)
    finally:
        os.chdir(orig_cwd)

    np.save(out_dir / "S_syn.npy", S_syn)
    info = {"entity": args.entity, "detector": "CARLA_genias", "n_syn": int(S_syn.shape[0]),
            "majority_label": maj, "S_syn_range": [float(S_syn.min()), float(S_syn.max())],
            "S_syn_median": float(np.median(S_syn)), "genias_ckpt": args.genias_ckpt,
            "note": "GenIAS-synthetic anomalies scored by CARLA classifier; same scale as S_normal/S_test (1-probs[:,maj])."}
    (out_dir / "S_syn_meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== synth dump self-check (服务器侧) =====")
    print(f" S_syn {S_syn.shape} range[{S_syn.min():.4f},{S_syn.max():.4f}] median={np.median(S_syn):.4f}")
    sn_p = out_dir / "S_normal.npy"
    if sn_p.exists():
        sn = np.load(sn_p)
        print(f" median(S_syn)={np.median(S_syn):.4f} vs median(S_normal)={np.median(sn):.4f} "
              f"{'OK(合成更异常)' if np.median(S_syn) > np.median(sn) else '⚠ 合成未更异常，复核'}")
    print(f"[synth] saved -> {out_dir}/S_syn.npy ; scp 回本地 artifacts/carla/<entity>/ 后 run_carla.py 自动用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
