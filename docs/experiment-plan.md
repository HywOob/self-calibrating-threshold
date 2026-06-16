# experiment-plan：实验设计

## 1. 数据集（沿用 GenIAS 的 9 个 benchmark）

splits 现成（CARLA 的 data loader 已实现 `msl/smap/smd/yahoo/kpi/swat/wadi/gecco/swan/ucr`）。除 Yahoo 外，train 都是 unlabeled-normal，test 带标签。完整 Table 1（GenIAS 论文）：

| # | Benchmark | # entities | # dims | AR%（异常比例） | 备注 |
|---|---|---:|---:|---:|---|
| 1 | MSL | 27 | 55 | 10.72 | MTS |
| 2 | SMAP | 55（CSV-unique 54） | 25 | 13.13 | MTS；CARLA pretext 在 E-2/P-1 **塌缩**（见风险） |
| 3 | SMD | 28 | 38 | 4.16 | MTS；复现里**可用**（machine-2-3 best-F1≈0.59） |
| 4 | SWaT | 1 | 51 | 12.33 | MTS |
| 5 | GECCO | 1 | 9 | 1.10 | MTS |
| 6 | SWAN | 1 | 38 | **32.6** | AR 上界 |
| 7 | UCR | 250 | 1 | **0.6** | AR 下界；UTS |
| 8 | Yahoo-A1 | 67 | 1 | 1.76 | UTS；train/test 都有标签（例外） |
| 9 | KPI | 29 | 1 | 1.87 | UTS |

> **π 鲁棒性的天然测试床**：AR% 从 0.6%（UCR）到 32.6%（SWAN）跨两个数量级，正好检验 v1 的 π 估计在极稀疏和极稠密两端是否还稳。

## 2. 对照方法（全部是"无标签取阈值法"）

所有方法**共用同一个已训好的检测器和同一组分数**，只在"如何由分数定 θ"这一步不同——这样才能把增益归因到取阈值本身。

**主竞争对手（无标签）**：

| 方法 | 一句话 | 关键超参 |
|---|---|---|
| 分位数 (99%) | θ = 正常分数的 99 分位 | 分位点 q |
| 3σ | θ = μ + 3σ（正常分数） | 倍数 k |
| POT / SPOT | 极值理论拟合尾部定 θ（Siffer KDD'17，主要对手） | 风险水平 q、初始分位 |
| NASA 动态阈值 | 非参动态阈值（Hundman KDD'18） | 平滑窗口、剪枝系数 z |
| **v0（本工作）** | 合成异常 + 正常 两堆定 θ（交点/合成 best-F1） | KDE 带宽 |
| **v1（本工作）** | 合成先验锚定的混合拟合 + 贝叶斯分界 | 正则权重、混合族 |

**上下界（参照系，不是竞争对手）**：

- **Best-F1（上界 / 预言机）**：在测试标签上扫 θ，即 ORR 的分母。
- **随机 θ（下界）**：在分数范围内随机取 θ，多次平均。

## 3. 指标体系

### 主指标：Oracle Recovery Rate（ORR）

```
ORR(method) = F1(method) / F1(Best-F1 oracle)
```

ORR ∈ [0, 1]，越接近 1 越好；它直接回答"在拿不到标签时，你能追回预言机多少 F1"。报告时**同时给 F1 绝对值**，避免分母波动误导。

### 不变量（invariants）：阈值无关指标

**AUROC / AUPR / PATE**（必要时加 VUS）。这些指标**不依赖 θ**，因此在所有取阈值方法下应**几乎不变**（它们只取决于分数本身和检测器）。

> **用途**：作为"对照实验的不变量"。如果某方法的 AUROC 也变了，说明它偷偷动了分数或检测器，增益不纯；只有当 AUROC/AUPR/PATE 持平、而 F1/ORR 提升时，才能干净地声称"增益只来自取阈值这一步"。

### 评估口径要钉死的两件事

1. **point-adjustment 用不用**：PA 会系统性虚高 F1（Kim et al.）。建议**主表用 no-PA（raw point/window F1）**，PA 结果放附录并标注。复现项目的 `classic_results.md` 已经在用 no-PA 的 pooled/mean best-F1，保持一致。
2. **逐点 vs 逐窗口**：当前分数是逐窗口的（见 method.md 工程现实）。要么加 window→timestep 聚合做逐点评估，要么全程窗口级——**全套方法用同一口径**，否则 ORR 不可比。

## 4. 必做分析（核心卖点的支撑实验）

### (A) sim-to-real gap 量化
画出**合成异常分数分布 `S_syn`** vs **真实异常分数分布 `S_real_anom`** 的对比（KDE / QQ 图 / Wasserstein 距离）。

> ⚠️ **红线**：这里**唯一**允许用真实标签——但**只用于分析、绝不用于选 θ**。这条分析解释 v0 为何不够、v1 的精修为何必要。

### (B) π（异常比例）鲁棒性
在 9 个数据集（AR% 0.6%→32.6%）上对比 v1 估出的 `π̂` 与真实 AR%，并看 ORR 随真实 π 的变化。重点看两端：UCR（极稀疏）和 SWAN（极稠密）。

### (C) 生成器真实性旋钮（realism knob）
把标定源 `G` 换成不同真实性档位，看 ORR 如何随之变化：

| 档位 | 生成器 | 预期真实性 |
|---|---|---|
| 高 | **GenIAS**（`generate_anomaly`） | 最高 |
| 中 | **CutAddPaste / CARLA SubAnomaly**（`SubAnomalyAdapter`） | 中 |
| 低 | **高斯噪声** | 最低 |

把真实性挂回 GenIAS 论文的 **ARP 指标**（`scripts/eval_table2.py:arp()`，越高越真实）：预期 **ARP 越高 → v1 的 ORR 越高**，画出 ARP–ORR 散点，证明"标定源真实性"是因果旋钮，而不只是 GenIAS 这一个点的偶然。

### (D) 泄漏消融（leakage ablation）——**必做、决定可信度**
SCT 的合成异常**必须来自"未参与检测器训练"的留出集**。

- 正确做法：检测器在 `train` 上训练；SCT 用 `train` 的**留出折**生成合成异常来标定。
- 消融对照：故意用"参与了训练的窗口"生成 → 若 ORR 虚高，说明存在信息泄漏，反衬正确做法的必要性。
- 工程注意：复现项目**没有现成的留出 API**，`eval_table2.py` 用 `seed` + `stride_gen` 采样训练窗口。里程碑实现时要显式切出 held-out 折并固定 seed。

## 5. 检测器泛化（支撑"通用模块"定位）

至少 3 个结构不同的检测器，验证 ORR 增益不是 CARLA 专属：

| 检测器 | 类型 | 分数来源 |
|---|---|---|
| **CARLA** | 对比表示 + 自监督聚类 | `1 - probs[:, majority_label]`（现成） |
| **TranAD / USAD** | Transformer / AE 对抗重建 | 重建误差（需接 `score` 适配器） |
| **重建型 VAE** | 概率重建 | 负对数似然 / 重建误差 |

每个检测器只要实现 method.md 的三接口契约即可挂上 SCT。

## 6. 报告矩阵（最终主表设想）

行 = {分位数, 3σ, POT, NASA, v0, v1, Best-F1(上界), 随机(下界)}；列 = 9 个数据集的 {F1, ORR}；附 {AUROC, AUPR, PATE}（应跨方法持平，作不变量栏）。外加：sim-to-real gap 图、π̂-vs-AR 图、ARP–ORR 散点、泄漏消融表。
