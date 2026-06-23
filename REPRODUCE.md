# REPRODUCE — 一键复现 SCT master 总表（里程碑1–6 经典线，本地 CPU）

## 1. 环境
- Python ≥3.9，含 `numpy(<2)`、`scipy`(需 `scipy.stats.genpareto`)、`scikit-learn`、`matplotlib`、`statsmodels`。
- 本项目实测用 conda env（numpy1.26/scipy1.15/sklearn1.7）。**注意**：勿用 numpy≥2 配旧 scipy（会 DLL/ABI 崩）。
- 无需 GPU（经典检测器 OCSVM/IForest/LOF 纯 CPU）。

## 2. 数据放哪
| 数据集 | 用于 | 路径（脚本内置候选）| 格式 |
|---|---|---|---|
| SMD (OmniAnomaly ServerMachineDataset) | 里程碑1–3,6 | `code/OmniAnomaly/ServerMachineDataset/{train,test,test_label}/*.txt` 或 `.复现项目/data/raw/SMD/` | txt(逗号分隔) |
| UCR / SWAN (DCdetector) | 里程碑5,6 | `code/KDD2023-DCdetector/dataset/{UCR,SWAN}/{train,test}/*.npy + labeled_anomalies.csv` | npy + csv |

> SMD 来源 OmniAnomaly repo；UCR/SWAN 来源 DCdetector 包（服务器 `GenIAS/data/raw/` 亦有）。缺数据则对应里程碑报错跳过。

## 3. 跑
```bash
PY=/path/to/python bash scripts/run_all.sh        # 全跑（OCSVM dump 较慢，SMD 28 实体约 20–30 min）
bash scripts/run_all.sh --dry-run                 # 先看步骤
```
口径已固化：`seed=42`、`train_cap=20000`、逐点(window=1, i↔i 1:1)、特征按 train z-score、检测器原始 decision 分数不 z-norm、
所有 θ 过同一 `oracle_gap.f1_at_threshold`、**零真实标签选 θ**（y_test 仅事后算 F1/ORR + 诊断）。

## 4. 预期产出（与 docs/master_results_table.md 对齐）
| 里程碑 | 产物 | 关键数字(AUROC≥0.7 median-ORR) |
|---|---|---|
| 1 | experiments/m1_oracle_gap/oracle_gap_table.md | champion(SMD) 0.637 |
| 2 | m2_synthetic_calibration/{m2_results_table,sim_to_real_report}.md | known-π(SMD) 0.934 |
| 3 | m3_drift_robust_pi/{m3_results_table,drift_analysis}.md | drift_excess(SMD) 0.721, π̂/π 10.2→1.64, corr +0.75 |
| 5 | m5_pi_extremes/{m5_results_table,pi_extremes_report}.md | SWAN known-π 0.953 / naive 0.610 / drift 0.160 |
| 6 | m6_adaptive_drift/{m6_results_table,report}.md | adaptive SMD 0.675(λ*1.0)/SWAN 0.130(λ*0.95) |

## 5. 深度线（服务器可选，不在一键本地流程）
- 里程碑4 CARLA detector-agnostic：`server_tasks/carla_dump/`（RUN_ON_SERVER.md，pick_gpu.sh+run_with_retry.sh 自动选卡/抗挤）。
  **注**：CARLA/SMD 经任务0 核验=R5 固有坍塌（复现忠实官方），非一键复现目标。
- 高π open problem 攻坚：`docs/openproblem_highpi_plan.md`（⏸ 待服务器，需训生成器锚上尾）。
