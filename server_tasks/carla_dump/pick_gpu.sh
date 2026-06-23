#!/usr/bin/env bash
# pick_gpu.sh — 打印 8 卡里最空闲的一张 GPU 的 index。
#   策略：剩余显存最多；并列时 GPU 利用率最低；再并列取 index 最小。
#   这样自动避开被占用的卡（如 machine-3-9 那次被挤的 GPU7：它 free 显存少，不会被选中）。
#
# 用法：
#   export CUDA_VISIBLE_DEVICES=$(bash pick_gpu.sh)   # 之后照常跑任何命令（含 .复现项目 train_stage4.py）
#   python dump_carla_scores.py ... --require-gpu      # dump 脚本会沿用已设的 CUDA_VISIBLE_DEVICES
#
# 与 pick_gpu.py 同策略；本 .sh 纯靠 nvidia-smi+awk/sort，不依赖 python 环境，便于在任何脚本前先 export。
# 无 nvidia-smi / 无 GPU 时：打印 0 并以非零码退出（调用方可自行回退）。
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[pick_gpu.sh] 无 nvidia-smi，回退打印 0" >&2
  echo "0"
  exit 1
fi

# 列：index, memory.free(MiB), utilization.gpu(%)
# 排序：-k2 数值降序（free 多优先），-k3 数值升序（util 低优先），最后取第一行的 index。
best=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu \
                  --format=csv,noheader,nounits \
       | sed 's/,/ /g' \
       | awk '{print $1, $2, $3}' \
       | sort -k2,2nr -k3,3n -k1,1n \
       | head -n1)

if [ -z "${best}" ]; then
  echo "[pick_gpu.sh] nvidia-smi 无输出，回退打印 0" >&2
  echo "0"
  exit 1
fi

idx=$(echo "${best}" | awk '{print $1}')
echo "[pick_gpu.sh] 选中 GPU${idx}（${best} = index free(MiB) util(%)）" >&2
echo "${idx}"
