#!/usr/bin/env bash
# run_all.sh — 一键重跑里程碑1–6 经典线（本地 CPU，零训练深度模型），固化 master 总表口径。
# 深度线(里程碑4 CARLA / 高π攻坚)需 GPU，不在本地一键流程内（见 REPRODUCE.md 服务器可选项）。
#
# 用法：
#   PY=/path/to/python bash scripts/run_all.sh           # 指定 python（需 numpy/scipy/sklearn/matplotlib）
#   bash scripts/run_all.sh --dry-run                    # 只打印将执行的步骤，不跑
#
# 口径固化：所有脚本内部已用固定 seed=42、train_cap=20000、同一 f1/ORR/calibrate 管线；零真实标签选 θ。
# 前置数据（见 REPRODUCE.md）：SMD=OmniAnomaly ServerMachineDataset(txt)；UCR/SWAN=DCdetector(npy) 于
#   code/KDD2023-DCdetector/dataset/。缺数据则对应里程碑跳过并报错提示。
set -uo pipefail
PY="${PY:-python}"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="$ROOT/experiments"
run(){ echo "── $*"; [ "$DRY" = "1" ] && return 0; ( cd "$1" && shift && "$PY" "$@" ); }

echo "=== run_all: PY=$PY  ROOT=$ROOT  dry=$DRY ==="

echo "### 里程碑1 oracle-gap (SMD 28×3)"
run "$EXP/m1_oracle_gap" dump_scores.py --entities all
run "$EXP/m1_oracle_gap" oracle_gap.py --entities all
run "$EXP/m1_oracle_gap" make_table.py

echo "### 里程碑2 合成标定 + 诊断 (SMD)"
run "$EXP/m2_synthetic_calibration" synth_scores.py --entities all
run "$EXP/m2_synthetic_calibration" synth_calibration.py --entities all
run "$EXP/m2_synthetic_calibration" analysis.py
run "$EXP/m2_synthetic_calibration" make_reports.py

echo "### 里程碑3 抗漂移 π 估计 (SMD)"
run "$EXP/m3_drift_robust_pi" drift_robust_pi.py --entities all
run "$EXP/m3_drift_robust_pi" make_m3_reports.py

echo "### 里程碑5 UCR/SWAN π 极端"
run "$EXP/m5_pi_extremes" dump_scores_pi.py --dataset UCR --entities all
run "$EXP/m5_pi_extremes" dump_scores_pi.py --dataset SWAN --entities all
run "$EXP/m5_pi_extremes" run_m5.py

echo "### 里程碑6 π-自适应去漂移 (SMD+SWAN)"
run "$EXP/m6_adaptive_drift" adaptive_drift.py

echo "=== run_all done. 关键产物："
echo "  m1 oracle_gap_table.md | m2 m2_results_table.md+sim_to_real_report.md | m3 m3_results_table.md+drift_analysis.md"
echo "  m5 m5_results_table.md+pi_extremes_report.md | m6 m6_results_table.md+report.md | 汇总 docs/master_results_table.md"
