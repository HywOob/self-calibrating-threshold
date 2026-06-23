# 相关工作（三条线 + 差异定位；文献多在 paper/，括号为 paper/ 文件名或 reading-list 链接）

## 线1：取阈值 / TSAD 评估争议（SCT 的动机与对手）
- **Best-F1 偷看标签被诟病**：Wu & Keogh TKDE'21（2021_TSAD-Benchmarks-Flawed）指 benchmark 制造"进步假象"；
  Kim et al. AAAI'22（2022_Rigorous-Eval-TSAD-PointAdjust）批 point-adjustment 虚高 → 我们主表 no-PA。
- **无标签取阈值对手**：POT/SPOT（2017_SPOT-EVT-Streaming，EVT 拟尾）、NASA 动态阈值（2018_NASA-Dynamic-Thresholding）；
  我们的 champion=quantile_99、并对照 3σ/POT。
- **阈值无关指标**（作不变量）：PATE（2024_PATE）、Affiliation（2022_Affiliation-Metrics）、VUS（2022_VUS）。
- **差异**：这条线多在"改指标使其阈值无关"或"给一个固定取阈值规则"；**SCT 不改指标，而是零标签自适应地选 θ 本身**，
  并用阈值无关指标作不变量证明增益只来自取阈值这一步。

## 线2：★PU learning / mixture-proportion-estimation (MPE) / class-prior（本工作的本质与新意）
- **本质**：SCT 的"零标签估异常占比 π̂"**就是 mixture-proportion-estimation**——测试分布是
  P_test=(1−π)P_normal+π·P_anom，估混合比 π 即 MPE / class-prior estimation。相关：
  2017_Class-Prior-Estimation-PU、2018_Flexible-MPE-PU、2016_ClassPrior-Posterior-NoisyPositives、
  2018_Recovering-Classifier-Performance-PU、2020_PU-Learning-Survey、2023_PULSNAR、2023_Contamination-Factor-Distribution。
- **★新意一句话**：**我们做的是"漂移下的 MPE"——经典 MPE 把已知正常(train)分布当锚来分离混合，但 TSAD 的
  train/test 概念漂移使该锚失真(π̂ 高估≈10×)；SCT 用零标签仿射去漂移先把 train-正常对齐到 test-正常、再估 π。**
- **诚实接口**：高π(SWAN) 的不可辨正对应 MPE 已知难例——无 anchor/irreducibility 假设时混合比不可识别；
  我们用诊断③把它定性为信息论障碍，与 MPE 理论一致，而非声称解决。
- **差异**：经典 MPE/PU 假设 train 与 test 同分布（仅缺标签）；SCT 处理**分布移位 + 缺标签**双重困难，且落在 TSAD 取阈值场景。

## 线3：conformal / 分布无关阈值
- 相关：2021_Conformal-pvalues-Outliers、2026_Conformal-AD-nonconform、2025_Robust-Conformal-Outlier-Contaminated、
  2021_Conformal-Prediction-TimeSeries。
- **关系与区别**：conformal 给分布无关的 p 值/覆盖保证，但**需校准集且假设可交换性**；在 TSAD 它控制误报率却
  **不直接解决"零标签下 π 未知 + train/test 漂移"**——仍要一个 π 或校准分位。SCT 与之**互补**：SCT 估 π̂ 定位 θ，
  conformal 可在其上加分布无关保证（未来工作）。

## 旁线：无标签模型/超参选择（区分定位）
2021_LabelFree-Model-Selection-TSAD、2023/2025 Unsup/SWSA-ModelSelection、2024_AutoTSAD、2025_TSAP-SelfTuning：
选**模型/超参**；SCT 选**判定阈值 θ**（正交、可叠加）。

> 待补：为线2 的 2–4 篇 MPE/PU 核心补 arXiv 链接进 reading-list（见该文件 P1/新增"MPE/PU"小节）。
