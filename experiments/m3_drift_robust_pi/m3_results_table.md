# 里程碑③ — 抗漂移无标签 π 估计 结果表

> AUROC≥0.7 子集（58 cells）。逐点 ORR，m1 同一 f1 管线。标定零真实标签；π̂/π 与 ORR 同口径。
> 两条标尺：**内部上界(已知-π)=0.934**；champion(quantile_99)=0.637；in-hindsight ceiling=0.940。

## 1. 主表（median-ORR / worst / mean-ORR / mean-F1 / π̂/π median）

| 方法 | median-ORR | worst | mean-ORR | mean-F1 | π̂/π |
|---|---|---|---|---|---|
| quantile_99 | 0.637 | 0.020 | 0.595 | — | — |
| v0_synF1 | 0.565 | 0.024 | 0.545 | — | — |
| v1 | 0.523 | 0.026 | 0.520 | — | — |
| naive_excess | 0.423 | 0.029 | 0.433 | 0.1641 | 10.21 |
| drift_synthEM | 0.366 | 0.003 | 0.465 | 0.2021 | 0.04 |
| **drift_excess** ← 主 | 0.721 | 0.083 | 0.661 | 0.2744 | 1.64 |
| 已知-π 内部上界 | 0.934 | — | — | — | 1.00 |
| in-hindsight ceiling | 0.940 | — | — | — | — |

## 2. 关键结论

- **drift_excess（主方法，零标签）median-ORR=0.721** vs champion 0.637（**超过**）、vs 内部上界 0.934。
- **回收率**：(drift_excess−champion)/(ceiling−champion)=**28%**；(drift_excess−v1)/(内部上界−v1)=**48%**（相对 m2 v1 的差回收）。
- **π̂/π：naive=10.21 → drift_excess=1.64**（目标 1）。漂移校正把高估收下来；ORR 改善与 π̂/π 改善同向（见 drift_analysis）。

## 3. 逐检测器（drift_excess vs known-π vs champion）

| 检测器 | drift_excess ORR | π̂/π | known-π | quantile_99 | n |
|---|---|---|---|---|---|
| IForest | 0.776 | 0.87 | 0.931 | 0.813 | 20 |
| LOF | 0.524 | 1.40 | 0.901 | 0.227 | 16 |
| OCSVM | 0.754 | 2.83 | 0.966 | 0.717 | 22 |

