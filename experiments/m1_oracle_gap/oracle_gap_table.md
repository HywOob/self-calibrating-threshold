# 里程碑① — oracle-gap 表（SCT go/no-go）

> 底座：classic 无监督检测器（IForest/LOF/OCSVM），SMD。详见 PLAN.md。
> ORR = F1(method)/F1(Best-F1 oracle)。所有方法共用同一 θ→F1 管线（复刻 pr_evaluate），仅 θ 来源不同。
> 覆盖：3 检测器 × 28 SMD 实体 = 84 个 (检测器,实体)。

## 0. 不变量自检（管线没串味的证明）

- **AUROC/AUPR 跨所有取阈值方法逐位相等**（应恒等，因所有方法共享同一 S_test/y_test）：全部一致 ✓
- **oracle 与共用 f1_at_threshold 管线一致**（best_thr 经共用管线复现 oracle F1，容差 1e-6）：全部一致 ✓
- **分数方向正确**（AUROC≥0.5，越大越异常）：⚠ 方向异常: LOF/machine-1-3, LOF/machine-1-8, LOF/machine-3-2, LOF/machine-3-4

## 1. 主表 — machine-2-3（与文档主实体一致；π=1.14%）

| 方法 | IForest θ / F1 / ORR | LOF θ / F1 / ORR | OCSVM θ / F1 / ORR |
|---|---|---|---|
| oracle_bestF1 | 0.6407 / 0.5085 / 1.000 | 5.87 / 0.1908 / 1.000 | 4179 / 0.5696 / 1.000 |
| quantile_90 | 0.4699 / 0.0652 / 0.128 | 1.199 / 0.0281 / 0.147 | 1008 / 0.0438 / 0.077 |
| quantile_95 | 0.4988 / 0.0881 / 0.173 | 1.279 / 0.0294 / 0.154 | 2265 / 0.0900 / 0.158 |
| quantile_99 | 0.6067 / 0.4062 / 0.799 | 1.589 / 0.0300 / 0.157 | 4170 / 0.5627 / 0.988 |
| quantile_99.9 | 0.694 / 0.3430 / 0.675 | 3.82 / 0.1107 / 0.580 | 4279 / 0.4731 / 0.831 |
| 3sigma | 0.5497 / 0.1668 / 0.328 | 1.87 / 0.0250 / 0.131 | 3049 / 0.1598 / 0.281 |
| POT_q1e-2 | 0.6018 / 0.3778 / 0.743 | 1.594 / 0.0301 / 0.158 | 4192 / 0.5622 / 0.987 |
| POT_q1e-3 | 0.7111 / 0.2679 / 0.527 | 4.049 / 0.1548 / 0.811 | 4279 / 0.4358 / 0.765 |
| random | uniform_range / 0.1932 / 0.380 | uniform_range / 0.0161 / 0.084 | uniform_range / 0.1266 / 0.222 |

- **IForest**: oracleF1=0.5085, AUROC=0.9034, AUPR=0.4725, 参考 best-F1(classic_results.md)=0.4672
- **LOF**: oracleF1=0.1908, AUROC=0.6078, AUPR=0.1096, 参考 best-F1(classic_results.md)=0.2293
- **OCSVM**: oracleF1=0.5696, AUROC=0.9072, AUPR=0.5815, 参考 best-F1(classic_results.md)=0.57

## 2. 跨实体聚合（每检测器每方法 ORR over 全部实体）

ORR 统计 = mean±std (median; worst=min) over 实体。**worst-case 与 std 是稳健性的关键。**

### 2.x 全部实体

| 检测器 | 方法 | mean ORR | median | std | worst(min) | n实体 |
|---|---|---|---|---|---|---|
| IForest | quantile_90 | 0.533 | 0.460 | 0.291 | 0.035 | 28 |
| IForest | quantile_95 | 0.580 | 0.582 | 0.264 | 0.053 | 28 |
| IForest | quantile_99 | 0.676 | 0.720 | 0.250 | 0.169 | 28 |
| IForest | quantile_99.9 | 0.568 | 0.644 | 0.309 | 0.018 | 28 |
| IForest | 3sigma | 0.660 | 0.733 | 0.254 | 0.098 | 28 |
| IForest | POT_q1e-2 | 0.674 | 0.725 | 0.249 | 0.169 | 28 |
| IForest | POT_q1e-3 | 0.572 | 0.598 | 0.316 | 0.033 | 28 |
| IForest | random | 0.489 | 0.481 | 0.128 | 0.230 | 28 |
| LOF | quantile_90 | 0.356 | 0.295 | 0.283 | 0.017 | 28 |
| LOF | quantile_95 | 0.369 | 0.312 | 0.274 | 0.018 | 28 |
| LOF | quantile_99 | 0.382 | 0.300 | 0.296 | 0.020 | 28 |
| LOF | quantile_99.9 | 0.465 | 0.512 | 0.312 | 0.026 | 28 |
| LOF | 3sigma | 0.379 | 0.218 | 0.298 | 0.019 | 28 |
| LOF | POT_q1e-2 | 0.380 | 0.303 | 0.294 | 0.020 | 28 |
| LOF | POT_q1e-3 | 0.482 | 0.470 | 0.322 | 0.026 | 28 |
| LOF | random | 0.206 | 0.151 | 0.161 | 0.022 | 28 |
| OCSVM | quantile_90 | 0.445 | 0.394 | 0.264 | 0.055 | 28 |
| OCSVM | quantile_95 | 0.495 | 0.483 | 0.270 | 0.068 | 28 |
| OCSVM | quantile_99 | 0.673 | 0.717 | 0.294 | 0.098 | 28 |
| OCSVM | quantile_99.9 | 0.637 | 0.722 | 0.305 | 0.120 | 28 |
| OCSVM | 3sigma | 0.588 | 0.566 | 0.313 | 0.082 | 28 |
| OCSVM | POT_q1e-2 | 0.672 | 0.710 | 0.285 | 0.104 | 28 |
| OCSVM | POT_q1e-3 | 0.631 | 0.724 | 0.311 | 0.108 | 28 |
| OCSVM | random | 0.474 | 0.497 | 0.229 | 0.063 | 28 |

### 2.x 仅 AUROC≥0.7 子集

| 检测器 | 方法 | mean ORR | median | std | worst(min) | n实体 |
|---|---|---|---|---|---|---|
| IForest | quantile_90 | 0.538 | 0.489 | 0.303 | 0.035 | 20 |
| IForest | quantile_95 | 0.593 | 0.572 | 0.274 | 0.053 | 20 |
| IForest | quantile_99 | 0.742 | 0.813 | 0.231 | 0.169 | 20 |
| IForest | quantile_99.9 | 0.598 | 0.675 | 0.295 | 0.018 | 20 |
| IForest | 3sigma | 0.682 | 0.790 | 0.262 | 0.098 | 20 |
| IForest | POT_q1e-2 | 0.740 | 0.804 | 0.231 | 0.169 | 20 |
| IForest | POT_q1e-3 | 0.603 | 0.598 | 0.304 | 0.033 | 20 |
| IForest | random | 0.495 | 0.481 | 0.140 | 0.230 | 20 |
| LOF | quantile_90 | 0.225 | 0.157 | 0.195 | 0.017 | 16 |
| LOF | quantile_95 | 0.252 | 0.171 | 0.222 | 0.018 | 16 |
| LOF | quantile_99 | 0.298 | 0.227 | 0.261 | 0.020 | 16 |
| LOF | quantile_99.9 | 0.440 | 0.402 | 0.338 | 0.026 | 16 |
| LOF | 3sigma | 0.354 | 0.184 | 0.310 | 0.019 | 16 |
| LOF | POT_q1e-2 | 0.297 | 0.225 | 0.260 | 0.020 | 16 |
| LOF | POT_q1e-3 | 0.448 | 0.345 | 0.348 | 0.026 | 16 |
| LOF | random | 0.220 | 0.185 | 0.166 | 0.030 | 16 |
| OCSVM | quantile_90 | 0.368 | 0.354 | 0.212 | 0.055 | 22 |
| OCSVM | quantile_95 | 0.447 | 0.455 | 0.240 | 0.068 | 22 |
| OCSVM | quantile_99 | 0.677 | 0.717 | 0.288 | 0.098 | 22 |
| OCSVM | quantile_99.9 | 0.636 | 0.722 | 0.288 | 0.120 | 22 |
| OCSVM | 3sigma | 0.577 | 0.566 | 0.301 | 0.082 | 22 |
| OCSVM | POT_q1e-2 | 0.674 | 0.710 | 0.275 | 0.104 | 22 |
| OCSVM | POT_q1e-3 | 0.638 | 0.724 | 0.294 | 0.116 | 22 |
| OCSVM | random | 0.415 | 0.433 | 0.194 | 0.063 | 22 |

## 3. 诚实分析 — 可部署固定规则 vs 事后挑最好

> ⚠️ 关键陷阱：固定分位（如 99%）只在 **π 恰好匹配** 时逼近 oracle。一个真正可部署的无标签方法必须**先验固定一条规则**（不能看 π / 标签事后挑分位）。下面区分两者：

- **deployable champion**：对每个检测器，选 *跨实体平均 ORR 最高的单一固定规则*（一条规则打全 benchmark）——这是诚实可部署的简单法上限。
- **in-hindsight ceiling**：对每个实体，*事后挑该实体最好的简单规则* 的 ORR（偷偷用了 π/标签）——简单法的乐观天花板。

| 检测器 | 子集 | deployable champion(规则) | champion mean/median/worst ORR | in-hindsight ceiling mean/median/worst | oracleF1 mean |
|---|---|---|---|---|---|
| IForest | all | quantile_99 | 0.676/0.720/0.169 | 0.899/0.945/0.552 | 0.325 |
| IForest | AUROC≥0.7 | quantile_99 | 0.742/0.813/0.169 | 0.918/0.946/0.552 | 0.394 |
| LOF | all | POT_q1e-3 | 0.482/0.470/0.026 | 0.626/0.804/0.026 | 0.369 |
| LOF | AUROC≥0.7 | POT_q1e-3 | 0.448/0.345/0.026 | 0.543/0.627/0.026 | 0.498 |
| OCSVM | all | quantile_99 | 0.673/0.717/0.098 | 0.858/0.964/0.237 | 0.379 |
| OCSVM | AUROC≥0.7 | quantile_99 | 0.677/0.717/0.098 | 0.844/0.959/0.237 | 0.434 |

## 4. ORR–π 关系（固定分位为何不可部署的证据）

每实体：π、各检测器 oracle 选到的最佳固定分位类规则。看 best-fixed-rule 随 π 漂移。

| entity | π% | IForest best-rule | LOF best-rule | OCSVM best-rule |
|---|---|---|---|---|
| machine-1-1 | 9.46 | POT_q1e-3(0.98) | POT_q1e-3(0.80) | POT_q1e-3(0.96) |
| machine-1-2 | 2.29 | POT_q1e-2(0.99) | quantile_99(0.89) | 3sigma(0.94) |
| machine-1-3 | 3.45 | 3sigma(0.99) | 3sigma(0.95) | 3sigma(0.96) |
| machine-1-4 | 3.04 | quantile_99(0.94) | 3sigma(0.83) | quantile_99(1.00) |
| machine-1-5 | 0.42 | POT_q1e-3(0.93) | POT_q1e-3(0.30) | POT_q1e-3(0.83) |
| machine-1-6 | 15.65 | POT_q1e-3(0.90) | POT_q1e-3(0.95) | POT_q1e-3(0.50) |
| machine-1-7 | 10.12 | quantile_90(0.87) | quantile_95(0.70) | POT_q1e-2(1.00) |
| machine-1-8 | 3.22 | quantile_99(0.95) | POT_q1e-3(0.26) | quantile_99.9(0.97) |
| machine-2-1 | 4.94 | 3sigma(0.94) | quantile_99(0.97) | 3sigma(0.97) |
| machine-2-2 | 11.95 | quantile_90(0.80) | quantile_90(0.91) | quantile_90(0.72) |
| machine-2-3 | 1.14 | quantile_99(0.80) | POT_q1e-3(0.81) | quantile_99(0.99) |
| machine-2-4 | 7.15 | 3sigma(0.98) | 3sigma(0.56) | POT_q1e-2(1.00) |
| machine-2-5 | 4.14 | quantile_90(0.97) | POT_q1e-3(0.97) | quantile_99(0.96) |
| machine-2-6 | 1.48 | quantile_99.9(0.99) | quantile_99.9(0.21) | quantile_99.9(0.58) |
| machine-2-7 | 1.76 | POT_q1e-3(0.98) | POT_q1e-3(0.56) | quantile_99.9(0.99) |
| machine-2-8 | 0.68 | POT_q1e-3(0.55) | quantile_99.9(0.03) | quantile_99.9(0.74) |
| machine-2-9 | 6.11 | quantile_95(0.94) | quantile_99.9(0.91) | POT_q1e-3(1.00) |
| machine-3-1 | 1.07 | POT_q1e-3(0.81) | POT_q1e-3(0.05) | quantile_99.9(0.24) |
| machine-3-10 | 4.42 | quantile_99.9(0.90) | POT_q1e-3(0.87) | POT_q1e-2(1.00) |
| machine-3-11 | 0.69 | quantile_99.9(0.73) | 3sigma(0.17) | quantile_99.9(0.97) |
| machine-3-2 | 4.68 | quantile_90(0.96) | quantile_90(0.98) | quantile_90(0.80) |
| machine-3-3 | 2.67 | quantile_90(0.95) | quantile_99(0.95) | 3sigma(0.99) |
| machine-3-4 | 4.12 | quantile_95(0.96) | quantile_99.9(0.23) | quantile_99.9(1.00) |
| machine-3-5 | 1.80 | POT_q1e-3(0.65) | POT_q1e-3(0.21) | POT_q1e-3(0.77) |
| machine-3-6 | 4.16 | 3sigma(1.00) | POT_q1e-3(0.93) | POT_q1e-2(0.91) |
| machine-3-7 | 1.51 | POT_q1e-2(0.79) | quantile_99.9(0.50) | POT_q1e-3(1.00) |
| machine-3-8 | 4.78 | quantile_99(0.94) | 3sigma(0.99) | POT_q1e-3(0.97) |
| machine-3-9 | 1.06 | quantile_99.9(0.98) | POT_q1e-3(0.06) | quantile_99.9(0.30) |

## 5. 自动 go/no-go 结论

- 各检测器 deployable-champion 的 median-ORR（AUROC≥0.7 子集）：IForest=0.813(规则quantile_99,worst=0.169), LOF=0.345(规则POT_q1e-3,worst=0.026), OCSVM=0.717(规则quantile_99,worst=0.098)
- **跨检测器：deployable-champion median-ORR ≈ 0.717，worst-case ≈ 0.026**
- 对比 in-hindsight ceiling median-ORR ≈ 0.946（偷看 π 才能达到）

### 判据与结论：**GO（进里程碑②）**

- 判据：可部署单一固定规则的 *跨检测器 median-ORR ≥0.90 且 worst-case≥0.70* → gap 小（no-go）；否则 gap 大（go）。
- 结论：median-ORR=0.717<0.90，worst-case=0.026<0.70 → **gap 大 / 简单法不稳 → GO**。
- 即便事后挑最好的简单规则（ceiling，偷看 π），跨检测器 median 也只 ≈ 0.946，且可部署规则远低于此 → 自适应、无标签选 θ 有明确价值空间。

### 稳健性与推荐下一步（别在 n=1 上拍死）
- 已覆盖 SMD 28 实体 × 3 检测器（n=84），非单点结论。
- π 在 SMD 内已跨 ~0.4%→16%，固定分位规则的 best-rule 随 π 明显漂移（见 §4）→ 支撑"固定规则不可跨 π 部署"。
- 推荐：若进②，先在 SMD 上做 v0/v1，并补 **1–2 个 π 更极端的数据集**（UCR π≈0.6% / SWAN π≈32.6%）验证 π 鲁棒性；CARLA 底座待有 GPU 时再补（验证 detector-agnostic）。
