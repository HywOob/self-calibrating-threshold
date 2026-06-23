# SCT 主叙事（论文骨架，里程碑1–6 固化；诚实、不夸大）

> 数字均溯源自各里程碑结果表（见 [master_results_table.md](master_results_table.md)）；缺失处标「待补」，不编造。
> 一句话：**用零真实标签自动标定 TSAD 判定阈值 θ，替掉偷看测试标签的 Best-F1 预言机，且检测器无关。**

## 1. 问题（the gap）
TSAD 检测器对每点/窗输出连续异常分数 s；要二值判定必须取阈值 θ（ŷ=1[s≥θ]），所有 F1 类指标都依赖它。
学界普遍用 **Best-F1**：在**测试集**用**真实标签**扫 θ 取最优 F1——**偷看了部署时拿不到的测试标签**，是系统性高估的
预言机上界，被领域诟病（Wu & Keogh；Kim et al. point-adjustment 虚高）。复现实锤：CARLA `pr_evaluate` 即
`precision_recall_curve(labels,scores)` 取 argmax-F1（已核验复现忠实官方，见 references-genias/carla_code_audit.md）。

## 2. claim（定位）
**零真实标签自标定 θ + 检测器无关**：用「已知正常分数 S_normal + 测试无标签分布 S_test」估异常占比 π̂，
再 θ=Q₍₁₋π̂₎(S_test)。不碰 y_test 选 θ；只需检测器能对正常/测试打分 → 可套任意检测器。

## 3. 机制近最优（阈值机制不是瓶颈）
**已知 π 时 θ=Q₍₁₋π₎(S_test) 的 median-ORR：SMD 0.934 / SWAN 0.953**（UCR 检测器失明、不计）。
⇒ 跨 π 0.6%–32.6% 全段，「估 π→取 test 分位」机制都近 oracle。**全部难度集中在零标签 π̂。**

## 4. 瓶颈定位：零标签估 π
朴素超额密度 π̂ 在 SMD **高估≈10×**（π̂/π 10.21）。根因：**train/test 概念漂移**——test 正常分数整体高于
train（P(u_test>0.5)≈0.78，应 0.5；已排除检测器过拟合训练折），使"超额"被误计为异常。

## 5. 攻克（低-中π，SMD）
- **里程碑3 仿射去漂移**（用 S_test 低分位无监督估 (a,b) 重标定，零标签）：**drift_excess median-ORR 0.721 > champion 0.637**；
  **π̂/π 10.21→1.64**；**per-cell「π̂ 准确度↑ ↔ ORR↑」相关 +0.75**（增益可归因，非碰巧）。
- **里程碑6 adaptive**：λ-缩放去漂移 + 留出分位带交叉验证选 λ，SMD **自动选 λ*=1.00**（方向对），adaptive 0.675 > champion。
- 消融：naive(不去漂移) 0.423 < champion ⇒ 去漂移是 SMD 超越 champion 的关键。

## 6. detector-agnostic（通用性）
drift_excess 在 **3 种结构迥异经典检测器**（IForest 树 / LOF 密度 / OCSVM 边界）上均成立（里程碑1–3 全程 28 实体×3）。
⇒ 方法不依赖单一检测器内部机制，支撑"即插即用"定位。

## 7. 边界与 open problem（诚实声明）
- **高π（SWAN 32.6%）= 信息论 open problem**：known-π 满血(0.953)，但**无标签 π̂ 崩**——去漂移的尺度压缩把异常
  压回 train 量程，naive 又低估；**"上尾是漂移正常还是异常"从无标签低分位不可辨**（low-π-drift 与 high-π-anomaly 同形）。
  无单一固定/自适应配置在 SMD+SWAN 双超 champion（里程碑6）。攻坚思路（需合成先验锚上尾）见
  [openproblem_highpi_plan.md](openproblem_highpi_plan.md)，属服务器任务、本地搁置。
- **极低π（UCR）= 检测器限制**：点级 classic 对上下文/子序列异常失明（4/60 AUROC≥0.7），需窗口/时序检测器，非方法问题。
- **CARLA/SMD 深度线 = R5 固有搁置**：已逐字节核验复现忠实官方、坍塌系固有（GenIAS 注入太易 + 官方 CARLA 在 SMD 弱判别），无代码可修点。

## 8. 主结论（一句）
**「估 π→Q₍₁₋π₎(S_test)」零标签自标定框架在 π 全段机制近最优、检测器无关；低-中π 的零标签 π̂ 已用去漂移攻克
（超 champion、可归因）；高π 的无标签上尾归因是明确界定的 open problem。** 诚实、不夸大、退路清晰。

## 9. 投稿走向（受众/故事）
受众=关心**部署真实性**、批评 Best-F1 预言机者（呼应 Wu & Keogh / Kim et al.）。主线=标准 F1 + 零标签选 θ +
去漂移 π̂ + 阈值无关指标作不变量 + 诚实标注高π open。**核心论证见 [core_argument.md](core_argument.md)（逻辑链+三诊断）；
相关工作三条线见 [related_work.md](related_work.md)**——其中**新意一句话：本工作是"漂移下的 MPE"**（经典 mixture-proportion-estimation
假 train==test，TSAD 漂移使其失真，SCT 零标签去漂移修正；高π 不可辨对应 MPE 已知难例）。
