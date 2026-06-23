#!/usr/bin/env python
"""GPU 自动选卡助手（服务器多卡场景，如 8×4090）。

策略：在 **import torch 之前**，若 `CUDA_VISIBLE_DEVICES` 未显式设置，则调用
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits
选 **剩余显存最多**（并列时 **GPU 利用率最低**，再并列取 index 最小）的一张卡，export 到
`CUDA_VISIBLE_DEVICES`。这样最空闲的卡成为本进程可见的 cuda:0，自动避开被占用的卡
（例如 machine-3-9 那次被挤过的 GPU7——它 free 显存少，自然不会被选中）。

两种用法：
  (a) shell：`export CUDA_VISIBLE_DEVICES=$(bash pick_gpu.sh)` 后照常跑命令（也用于
      `.复现项目` 里 `train_stage4.py --device cuda` 这类不能改的脚本）。
  (b) python：脚本在 import torch 前调用 `auto_select_gpu()`（本目录 dump 脚本已内置）——
      用户**照常跑命令即自动选卡**，无需任何额外操作。

行为约定：
  - `CUDA_VISIBLE_DEVICES` 已显式设置（含空串=主动禁 GPU）→ 尊重，不覆盖。
  - 传入 prefer（如 `--gpu 3`）→ 直接用它，跳过查询。
  - nvidia-smi 不存在 / 查询失败 / 无 GPU → 静默跳过（交由 torch 默认；`--require-gpu` 仍会兜底报错）。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys


def query_gpus():
    """返回 [(index, free_mib, util_pct), ...]；nvidia-smi 不可用/解析失败返回 []。"""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=15,
        ).decode("utf-8", "replace")
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpus.append((int(parts[0]), int(float(parts[1])), int(float(parts[2]))))
        except ValueError:
            continue
    return gpus


def pick_freest(gpus):
    """剩余显存最多 → 并列取利用率最低 → 再并列取 index 最小。返回 index(int) 或 None。"""
    if not gpus:
        return None
    return sorted(gpus, key=lambda g: (-g[1], g[2], g[0]))[0][0]


def auto_select_gpu(prefer=None, verbose=True):
    """在 import torch 前设 `CUDA_VISIBLE_DEVICES`。返回选中的 index 字符串或 None。"""
    if prefer is not None and str(prefer) != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(prefer)
        if verbose:
            print(f"[pick_gpu] CUDA_VISIBLE_DEVICES={prefer}（--gpu 手动指定）")
        return str(prefer)
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        if verbose:
            print(f"[pick_gpu] 沿用已设的 CUDA_VISIBLE_DEVICES="
                  f"{os.environ['CUDA_VISIBLE_DEVICES']!r}，不自动选卡")
        return os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = query_gpus()
    idx = pick_freest(gpus)
    if idx is None:
        if verbose:
            print("[pick_gpu] 无法查询 nvidia-smi / 无 GPU → 跳过自动选卡（交由 torch 默认）")
        return None
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
    if verbose:
        chosen = next(g for g in gpus if g[0] == idx)
        allgpu = ", ".join(f"#{g[0]}:{g[1]}MiB/{g[2]}%" for g in gpus)
        print(f"[pick_gpu] 自动选卡 GPU{idx}（free={chosen[1]}MiB, util={chosen[2]}%）｜全部: {allgpu}")
    return str(idx)


if __name__ == "__main__":
    # CLI：仅向 stdout 打印选中的 index（供 `export CUDA_VISIBLE_DEVICES=$(python pick_gpu.py)`）。
    # 所有诊断信息走 stderr，保持 stdout 干净。
    _gpus = query_gpus()
    _idx = pick_freest(_gpus)
    if _idx is None:
        print("[pick_gpu] 无 nvidia-smi / 无 GPU，回退打印 0", file=sys.stderr)
        print("0")
        sys.exit(1)
    print(f"[pick_gpu] 选中 GPU{_idx}｜全部: "
          + ", ".join(f"#{g[0]}:{g[1]}MiB/{g[2]}%" for g in _gpus), file=sys.stderr)
    print(_idx)
