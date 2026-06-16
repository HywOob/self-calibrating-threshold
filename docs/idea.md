# idea：问题与 claim

## 1. 问题（the gap）

TSAD 检测器（CARLA / TranAD / USAD / 重建型 VAE 等）对每个时间点或窗口输出一个**连续异常分数** `s ∈ ℝ`。要得到"是否异常"的二值判定，必须取一个**阈值 θ**：`ŷ = 1[s ≥ θ]`。所有 F1 类指标（precision / recall / F1 / point-adjusted F1）都建立在这个判定之上——**没有 θ 就没有 F1**。

学界论文里压倒性常见的做法是 **Best-F1**：

> 在**测试集**上扫一遍所有可能的 θ，用**真实标签**算出每个 θ 的 F1，挑 F1 最高的那个 θ 报告出来。

这有一个根本问题：

- **它偷看了测试标签。** θ 的选择直接用到了测试集 ground-truth，而部署时这些标签根本拿不到。
- **它是预言机上界（oracle upper bound），系统性高估。** 报告的 Best-F1 是"假如你有一个完美的阈值神谕"才能达到的天花板，不是任何真实部署系统能复现的数字。
- **它被领域明确诟病。** Wu & Keogh (TKDE 2021) 指出现有 TSAD benchmark 存在系统性缺陷、制造"进步的假象"；point-adjustment + Best-F1 的组合尤其容易把弱方法刷到虚高（Kim et al. AAAI 2022）。

> **复现项目里的实锤**：这个 Best-F1 oracle 在我们引用的 GenIAS+CARLA 复现里就是 `third_party/CARLA/utils/evaluate_utils.py` 的 `pr_evaluate()`：它先算 `scores = 1 - probs[:, majority_label]`，再 `precision_recall_curve(labels, scores)` 在**测试标签**上取 argmax-F1 得到 `best_threshold`。换句话说，整条复现链路报告的 F1 都依赖这个预言机。详见 [../references-genias/genias-overview.md](../references-genias/genias-overview.md)。

## 2. claim（定位）

> **用 GenIAS 生成的合成异常，在没有任何真实标签的前提下自动确定 θ，去掉这个预言机依赖；并把它做成检测器无关的通用自标定模块，而非 GenIAS 的局部补丁。**

几个定位上的关键点：

1. **不是新检测器、不是新生成器，而是新的"取阈值这一步"。** 检测器和生成器都用现成的；我们攻击的是 score → decision 之间被预言机污染的那一步。
2. **检测器无关（detector-agnostic）。** 阈值模块只需要三个接口：
   - 一个**已训好的打分器** `f`（给窗口/时间点打分）；
   - 能对**正常样本和生成样本**调用同一个 `f` 打分；
   - 一个**异常生成器** `G`（GenIAS 是其中一种）。
   只要某个检测器能提供这三样，SCT 就能套上去——目标是在 ≥3 个结构不同的检测器上验证，升级成"通用即插即用模块"。
3. **合成异常是关键的额外信息源。** 纯无监督的混合分布拟合存在**不可辨识性（non-identifiability）**：只看测试集分数，无法唯一地把它拆成"正常成分 + 异常成分"。GenIAS 的合成异常给了异常成分一个**先验**，破解了这个不可辨识性（详见 [method.md](method.md) v1）。

## 3. 为什么现在能做（why now）

- GenIAS 这类生成器能产出**贴近真实分布的合成异常**（论文用 ARP/EDI 量化其真实性与多样性），使"合成异常分数分布 ≈ 真实异常分数分布"这一假设比早期规则注入（如高斯噪声、CutAddPaste）更站得住脚——这正是 v0→v1 的真实性旋钮（realism knob）。
- TSAD 评估争议（Wu & Keogh；Kim et al.；Huet et al. affiliation；Paparrizos VUS；Ghorbani PATE）已经把"Best-F1/point-adjustment 不可信"摆上台面，但**几乎没有人正面解决"部署时如何无标签取 θ"**——大多数应对是改指标（让指标阈值无关），而不是改取阈值方法。SCT 填的是这个空。

## 4. 成功长什么样（success criteria）

- 在 GenIAS 的 9 个 benchmark 上，SCT 的 **ORR（= SCT-F1 ÷ Best-F1）** 显著高于所有现有无标签取阈值法（分位数 / 3σ / POT-SPOT / NASA 动态阈值），且**跨数据集稳健**（最差情形和方差也要好看）。
- **不变量验证通过**：AUROC / AUPR / PATE 这些阈值无关指标在各取阈值方法下几乎不变——证明 SCT 的增益**纯粹来自取阈值这一步**，没有偷偷改变检测器的判别能力。
- 至少在 **3 个结构不同的检测器**上复现这一增益 → 支撑"通用模块"的定位。

## 5. 边界与诚实声明

- 真实标签**只在分析阶段**使用（量化 sim-to-real gap、画 oracle-gap 表、报告 ORR 的分母 Best-F1），**绝不进入 θ 的选择回路**。这条红线决定了消融设计（见 [experiment-plan.md](experiment-plan.md) 的泄漏消融）。
- 若某检测器在分数空间里正常/异常根本分不开（弱检测器），SCT 也救不了——这种情况要**老实界定适用范围**，不强行声称通用（见 [risks-and-milestones.md](risks-and-milestones.md)）。
