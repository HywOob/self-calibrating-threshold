#!/usr/bin/env bash
# run_with_retry.sh — 抗挤运行：自动选最空闲卡跑命令；进程被 SIGKILL(137,OOM-killer/被挤) 或 SIGTERM(143)
#   中途杀掉时，换一张当前最空闲的卡重试（默认重试 2 次）。真代码错误(rc=1/2/段错误139)不重试。
#
# 为什么：8 卡共享机很挤，dump 曾被 OOM-killer 杀在 ep50（rc=137，非代码 bug）。被挤≠出错，应换卡再来。
#
# 用法：
#   bash run_with_retry.sh [--retries N] [--log FILE] -- <要跑的命令...>
# 例：
#   bash server_tasks/carla_dump/run_with_retry.sh --retries 2 --log artifacts/dump.log -- \
#       python server_tasks/carla_dump/dump_carla_scores.py --mode genias --require-gpu --repro-root "$REPRO" \
#       --genias-ckpt outputs/stage4_extended/machine-2-3_beta0.1_ep1000/ckpt_final.pt \
#       --entity machine-2-3 --out-dir "$SCT/artifacts/carla/machine-2-3"
#
# 机制：本包装器选卡后 export CUDA_VISIBLE_DEVICES=<idx>；dump 脚本会"尊重已设的 CUDA_VISIBLE_DEVICES、
#   不再自动选"（见 pick_gpu.py），故二者协同：包装器负责换卡+重试，脚本负责跑。
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RETRIES=2; LOG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --retries) RETRIES="$2"; shift 2;;
    --log) LOG="$2"; shift 2;;
    --) shift; break;;
    *) echo "[run_with_retry] 未知参数 $1（命令请放在 -- 之后）" >&2; exit 2;;
  esac
done
[ $# -ge 1 ] || { echo "用法: run_with_retry.sh [--retries N] [--log F] -- <cmd...>" >&2; exit 2; }

log(){ local m="[run_with_retry $(date '+%F %T')] $*"; echo "$m" >&2; [ -n "$LOG" ] && echo "$m" >> "$LOG" || true; }

attempt=0
while :; do
  attempt=$((attempt+1))
  gpu="$(bash "$HERE/pick_gpu.sh" 2>/dev/null || true)"
  if [ -n "$gpu" ]; then
    log "尝试 $attempt/$((RETRIES+1))：选中 GPU=$gpu 运行：$*"
    CUDA_VISIBLE_DEVICES="$gpu" "$@"
  else
    log "尝试 $attempt/$((RETRIES+1))：pick_gpu 无果，不设 CVD 直接运行（脚本内 auto_select 兜底）：$*"
    "$@"
  fi
  rc=$?
  if [ "$rc" -eq 0 ]; then log "成功 (rc=0)"; exit 0; fi
  # 137=SIGKILL(OOM-killer/被挤), 143=SIGTERM —— 视为"被挤"，换卡重试；其余(真错误)不重试
  if { [ "$rc" -eq 137 ] || [ "$rc" -eq 143 ]; } && [ "$attempt" -le "$RETRIES" ]; then
    log "rc=$rc（被杀/被挤，非代码错误）→ 5s 后换最空闲卡重试"
    sleep 5; continue
  fi
  log "rc=$rc → 停止（真错误，或重试已用尽）。被杀请看是否仍被挤；真错误看上方脚本日志。"
  exit "$rc"
done
