# reading-list：待读清单

链接均经联网检索确认（2026-06-16）。优先级：**P0=核心动机/直接对手，必读**；**P1=方法/指标，重要**；**P2=背景/综述，选读**。关系解读见 [../docs/related-work.md](../docs/related-work.md)。

## P0 — 核心动机与直接对手

- **Wu & Keogh (TKDE 2021)** — *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress*
  - arXiv: https://arxiv.org/abs/2009.13807 ｜ 也发表于 IEEE TKDE 2021
  - 为什么读：SCT 的**核心动机**——Best-F1 预言机正是"假象"之一。提出 UCR Anomaly Archive。

- **Siffer et al. (KDD 2017)** — *Anomaly Detection in Streams with Extreme Value Theory*（SPOT / DSPOT）
  - 官方（无 arXiv）: https://dl.acm.org/doi/10.1145/3097983.3098144 ｜ 开放获取 HAL: https://hal.science/hal-01640325
  - 为什么读：POT 取阈值，**主要竞争对手**。

- **Hundman et al. (KDD 2018)** — *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*
  - arXiv: https://arxiv.org/abs/1802.04431 ｜ 代码 telemanom（即 SMAP/MSL 数据来源）
  - 为什么读：NASA **动态阈值**，强工程基线 / 对手。

- **GenIAS (arXiv 2025/2026, 2502.08262)** — *GenIAS: Generator for Instantiating Anomalies in Time Series*
  - arXiv: https://arxiv.org/abs/2502.08262
  - 为什么读：SCT 的**默认标定源**；本项目建在其复现之上。重点看合成异常生成 + **ARP/EDI** 指标定义。

## P1 — 评估指标与方法

- **Kim et al. (AAAI 2022)** — *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*
  - arXiv: https://arxiv.org/abs/2109.05257 ｜ AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/20680
  - 为什么读：**point-adjustment 批评**——决定主表用 no-PA。

- **Ghorbani et al. (KDD 2024)** — *PATE: Proximity-Aware Time series anomaly Evaluation*
  - arXiv: https://arxiv.org/abs/2405.12096
  - 为什么读：SCT 主推的**阈值无关不变量**指标。

- **Paparrizos et al. (VLDB 2022)** — *Volume Under the Surface (VUS)*
  - 官方: https://dl.acm.org/doi/abs/10.14778/3551793.3551830 ｜ PDF: https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf
  - 为什么读：**阈值无关**精度度量，作不变量候选。

- **Huet et al. (KDD 2022)** — *Local Evaluation of Time Series Anomaly Detection Algorithms*（Affiliation metrics）
  - arXiv: https://arxiv.org/abs/2206.13167
  - 为什么读：affiliation precision/recall，补充评估视角。

- **Darban et al. (Pattern Recognition 2025)** — *CARLA: Self-supervised Contrastive Representation Learning for Time Series Anomaly Detection*
  - arXiv: https://arxiv.org/abs/2308.09296 ｜ 期刊 vol 157, 110874, DOI 10.1016/j.patcog.2024.110874
  - 为什么读：本项目的**基础检测器**；理解其分数怎么来（见 [../references-genias/genias-overview.md](../references-genias/genias-overview.md)）。

## P2 — 综述（背景）

- **Schmidl, Wenig & Papenbrock (VLDB 2022)** — *Anomaly Detection in Time Series: A Comprehensive Evaluation*（TimeEval）
  - PDF: https://www.vldb.org/pvldb/vol15/p1779-wenig.pdf ｜ 项目页: https://timeeval.github.io/evaluation-paper/
  - 注：PVLDB 文件名按第一作者 Wenig 命名（用户清单写作 "Schmidl et al."，同一篇）。

- **Zamanzadeh Darban et al. (ACM CSUR 2024)** — *Deep Learning for Time Series Anomaly Detection: A Survey*
  - arXiv: https://arxiv.org/abs/2211.05244 ｜ DOI 10.1145/3691338
  - 为什么读：深度 TSAD 全景；GenIAS/CARLA 同一作者群。

---

### 检索备注
- 所有 arXiv 链接均为检索结果中直接出现的 abs 页，未凭记忆杜撰 id。
- 仅 Siffer(SPOT)、Paparrizos(VUS)、Schmidl/Wenig 综述**无 arXiv 版本**，给的是官方/开放获取链接。
- GenIAS arXiv 标题大小写为 "...in time Series"（arXiv 原文如此）；作者含 Qizhou Wang（复现项目 README 记录了 "Mike Wang" vs "Qizhou Wang" 的署名不一致，见其 Citations 注）。

## 新增（里程碑8 相关工作）— MPE/PU 与 conformal（PDF 多在 paper/，链接待补处标注）

### ★MPE / PU / class-prior（SCT「零标签估π」的本质线；新意=漂移下的 MPE）
- 2017_Class-Prior-Estimation-PU（paper/）— class-prior/MPE 经典；本工作 π̂ 即此问题。
- 2018_Flexible-MPE-PU（paper/）— 灵活 MPE；对照"无漂移"假设。
- 2016_ClassPrior-Posterior-NoisyPositives（paper/）、2018_Recovering-Classifier-Performance-PU（paper/）。
- 2020_PU-Learning-Survey（paper/）— PU 综述（含 irreducibility/anchor 假设，呼应高π不可辨）。
- 2023_PULSNAR（paper/）、2023_Contamination-Factor-Distribution（paper/）— 近期 MPE/污染比估计。
- 关键差异（写入 docs/related_work.md 线2）：经典 MPE 假 train==test 同分布仅缺标签；SCT 处理 **分布移位+缺标签** 双困难。
- 待补：为上 2–4 篇补 arXiv/会议链接。

### conformal / 分布无关阈值（互补线）
- 2021_Conformal-pvalues-Outliers（paper/）、2026_Conformal-AD-nonconform（paper/）、
  2025_Robust-Conformal-Outlier-Contaminated（paper/）、2021_Conformal-Prediction-TimeSeries（paper/）。
- 区别：conformal 需校准集+可交换性、控误报率，但不解"零标签 π 未知+漂移"；与 SCT 互补（SCT 估 π̂ 定位 θ，conformal 加保证）。
