# Abstract（初稿，数字溯源 master_results_table.md）

## English (~230 words)
Time-series anomaly detectors output continuous scores; converting them to decisions requires a threshold θ, and
virtually all F1-based evaluations set θ via **Best-F1**—scanning the test set with ground-truth labels. This peeks at
labels unavailable at deployment, yielding a systematically optimistic oracle upper bound widely criticized in the field.
We propose **Self-Calibrating Threshold (SCT)**: a **zero-label, detector-agnostic** procedure that estimates the test
anomaly ratio π and sets θ as the (1−π) quantile of the test scores. We first show the thresholding **mechanism is
near-optimal across π regimes** (known-π Oracle-Recovery-Rate, ORR = method-F1 / Best-F1, **0.934 on SMD, 0.953 on SWAN**),
localizing the entire difficulty to **label-free π estimation**. We identify **train/test concept drift** as the cause of
π over-estimation (≈10×) and correct it with a zero-label **affine de-drift**: on SMD this lifts median-ORR to **0.721**
versus a deployable fixed-rule champion of **0.637**, with π̂/π collapsing from **10.2 to 1.64** and a per-cell correlation
of **+0.75** between π̂-accuracy gain and ORR gain—so the improvement is *attributable*, not incidental. The gain holds
across **three structurally different classic detectors** (isolation/density/boundary). We honestly delimit a boundary: at
very high π (SWAN, 32.6%) the upper-tail attribution—drifted-normal vs anomaly—is **information-theoretically unidentifiable**
from unlabeled low-quantile statistics, an open problem. SCT reframes label-free thresholding as
**mixture-proportion-estimation under distribution shift**, contributing a rigorous problem localization and an honest boundary
rather than a single leaderboard number.

## 中文（~230 字）
时序异常检测器只输出连续分数；要得到判定必须取阈值 θ，而几乎所有 F1 类评估都用 **Best-F1**——在测试集上用真实标签扫 θ，
偷看了部署拿不到的标签，是被领域诟病的系统性高估上界。我们提出 **自标定阈值 SCT**：一种**零真实标签、检测器无关**的方法，
估计测试异常占比 π，取 θ=测试分数的 (1−π) 分位。我们证明该**取阈值机制全 π 段近最优**（已知 π 时 ORR=方法F1÷Best-F1，
**SMD 0.934 / SWAN 0.953**），把全部难度锁定在**无标签估 π**。我们定位 π 高估(≈10×)源于 **train/test 概念漂移**，
并以零标签**仿射去漂移**修正：SMD 上 median-ORR 升至 **0.721**（vs 可部署固定规则 champion **0.637**），π̂/π 由 **10.2 收到 1.64**，
且 per-cell「π̂ 变准↔ORR 提升」相关 **+0.75**（增益可归因、非碰巧）；增益在**三种结构迥异经典检测器**（树/密度/边界）上成立。
我们诚实界定边界：极高 π（SWAN 32.6%）下"上尾=漂移正常还是异常"从无标签低分位**信息论不可辨**，属 open problem。
SCT 把无标签取阈值重新表述为**分布移位下的混合比估计**，贡献是严谨的问题定位与诚实边界，而非单一榜单数字。
