# 里程碑② — v0/v1 合成标定 结果表（与 m1 同口径可比）

> 覆盖 84 (检测器,实体)；headline 用 **AUROC≥0.7 子集**（58 cells）。
> ORR=方法F1÷Best-F1，逐点。所有 θ 经 m1 同一 f1_at_threshold 管线打分（公平性铁律）。
> v0/v1 标定**零真实标签**；y_test 仅用于事后算 F1/ORR。

## 1. 跨实体聚合 ORR（AUROC≥0.7 子集）

| 方法 | median-ORR | worst(min) | mean-ORR | mean-F1 |
|---|---|---|---|---|
| quantile_99 | 0.637 | 0.020 | 0.595 | — |
| POT_q1e-3 | 0.564 | 0.026 | 0.573 | — |
| 3sigma | 0.597 | 0.019 | 0.552 | — |
| **quantile_99** (deployable champion) | 0.637 | 0.020 | 0.595 | — |
| v0_intersect | 0.259 | 0.016 | 0.278 | 0.1040 |
| v0_synF1 | 0.565 | 0.024 | 0.545 | 0.2228 |
| v1 | 0.523 | 0.026 | 0.520 | 0.2240 |
| v1_testq | 0.546 | 0.029 | 0.511 | 0.2208 |
| **in-hindsight ceiling** (偷看 π) | 0.940 | 0.026 | 0.787 | — |

## 2. machine-2-3 明细（π=1.14%）

| 检测器 | oracleF1 | v0_intersect | v0_synF1 | v1 | v1_testq | quantile_99(参考) |
|---|---|---|---|---|---|---|
| IForest | 0.5085 | 0.072 | 0.184 | 0.159 | 0.173 | 0.799 |
| LOF | 0.1908 | 0.130 | 0.132 | 0.112 | 0.109 | 0.157 |
| OCSVM | 0.5696 | 0.053 | 0.985 | 0.891 | 0.572 | 0.988 |

## 3. 自动结论

- **deployable 固定规则 champion = quantile_99**，median-ORR=0.637；in-hindsight ceiling median=0.940。
- **最佳 m2 方法 = v0_synF1**，median-ORR=0.565，worst=0.024。
- **v0 最佳 = v0_synF1** median=0.565；v1 系 median≈0.546。

- (a) SCT(v0/v1) 相对 deployable 固定规则(0.637)：**未超过** （最佳 m2=0.565）；距 ceiling(0.940) 仍有差距。
- (b) v0→v1 增量：v1 系 median−v0 best ≈ +0.000。v1 边际有限，v0 已够（结合 sim_to_real_report 的 gap 判断是否值得复杂度）。
- (c) 推荐下一步见 sim_to_real_report.md 末尾与 journal。
