# related-work：相关工作梳理

> 与待读清单 [../literature/reading-list.md](../literature/reading-list.md) 配套：这里讲"它们和 SCT 的关系/差异"，清单里放"链接和优先级"。

SCT 处在三条线的交叉点：**(I) 无标签取阈值**、**(II) TSAD 评估争议**、**(III) 合成异常生成**。SCT 的新意是把 (III) 当作 (I) 的工具，来回应 (II) 提出的问题。

## I. 无标签取阈值方法（直接竞争对手）

| 工作 | 做法 | 与 SCT 的关系 |
|---|---|---|
| **Siffer et al., SPOT/DSPOT (KDD 2017)** | 极值理论（POT）拟合分数尾部，按风险水平 q 定动态阈值 | **主要对手**。纯统计、只看分数尾部，不用任何"异常长什么样"的信息。SCT 的差异：引入合成异常先验，显式建模异常成分而非只拟合正常尾部。 |
| **Hundman et al., NASA 动态阈值 (KDD 2018)** | 非参数动态阈值 + 误差平滑 + 剪枝，逐通道自适应 | 强工程基线。同样不利用异常先验；SCT 想证明"有先验"比"纯启发式尾部规则"更稳。 |
| 分位数 / 3σ | 正常分数的固定分位/标准差倍数 | 最朴素基线，作下界参照。 |

> 这些方法**几乎都只建模"正常分数"**（尾部或分位），异常侧靠假设。SCT 的赌注是：GenIAS 的合成异常能给异常侧一个**数据驱动的先验**，从而把 θ 定得更准。

## II. TSAD 评估争议（核心动机来源）

| 工作 | 指出的问题 | 对 SCT 的意义 |
|---|---|---|
| **Wu & Keogh (TKDE 2021)** | 现有 benchmark 有系统缺陷、"制造进步假象"；提出 UCR Anomaly Archive | SCT 的**核心动机**：Best-F1 这类预言机正是"假象"的一部分。 |
| **Kim et al. (AAAI 2022)** | point-adjustment 会让弱方法虚高 F1，评估不严谨 | 决定 SCT **主表用 no-PA**，PA 仅附录。 |
| **Huet et al., Affiliation (KDD 2022)** | 提出基于时间邻近的 affiliation precision/recall | 候选的补充指标；与 PATE 同属"更合理的检测质量度量"。 |
| **Paparrizos et al., VUS (VLDB 2022)** | Volume Under Surface：**阈值无关**的精度度量 | SCT 的**不变量**之一（证明增益只来自取阈值）。 |
| **Ghorbani et al., PATE (KDD 2024)** | Proximity-Aware 评估，阈值无关、对齐容差更合理 | SCT 主推的**阈值无关不变量**。 |

> **关键空白**：这条线几乎全在"改指标让评估阈值无关"，**没有人正面解决"部署时如何无标签地把分数变成判定"**。SCT 不改指标，而是改**取阈值方法**，并用这些阈值无关指标当不变量来证明自己干净。这是 SCT 的定位缝隙。

## III. 合成异常生成（SCT 的工具）

| 工作 | 做法 | 与 SCT 的关系 |
|---|---|---|
| **GenIAS (arXiv 2502.08262)** | TCN-VAE 在潜空间扰动 + deviation-based patching 生成贴近真实的合成异常；用 **ARP（真实性）/ EDI（多样性）** 评估 | SCT 的**默认标定源**。本项目即建在其复现之上。 |
| CARLA SubAnomaly (PR 2025) | 规则式子序列异常注入（5 类变体），用于对比学习的负样本 | 真实性旋钮的"中"档；`SubAnomalyAdapter` 已现成。 |
| 高斯噪声 | 加噪 | 真实性旋钮的"低"档，对照下界。 |

> SCT 不发明新生成器；它把"生成器真实性"当成一个**可调旋钮**，用 ARP 把旋钮量化，研究"标定源越真实 → 无标签取阈值越准"的因果关系。

## IV. 综述（背景定位）

- **Schmidl, Wenig & Papenbrock (VLDB 2022)**：TSAD 方法大规模实证评估（TimeEval）。
- **Zamanzadeh Darban et al., Deep Learning for TSAD: A Survey (ACM CSUR 2024)**：深度 TSAD 全景综述（GenIAS/CARLA 同一作者群）。

## 一句话差异化总结

> 评估争议派**改指标**绕开 Best-F1；统计取阈值派（POT/动态阈值）**只建模正常**。SCT 两者都不是：它**保留标准 F1 指标**、**正面无标签地选 θ**，靠的是把**合成异常作为异常成分的先验**注入一个**身份可辨识的混合模型**——并用阈值无关指标证明增益纯粹来自取阈值这一步。
