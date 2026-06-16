# method：v0 → v1（含伪代码）

> 记号：`f` = 已训好的打分器（detector 的 scoring 接口）；`G` = 异常生成器（GenIAS / SubAnomaly / 噪声…）；`s = f(x)` = 某窗口/时间点的异常分数（约定**越大越异常**）；`θ` = 判定阈值；`π` = 测试集中真实异常比例。三个接口的具体落点见 [../references-genias/genias-overview.md](../references-genias/genias-overview.md)。

## 共用的三样信息

1. **已知正常（known-normal）**：训练集按惯例视为全正常（GenIAS/CARLA 的 9 个数据集除 Yahoo 外都是 train=unlabeled-normal）。对正常窗口打分得到 `S_norm = f(X_norm)`，由它**钉死正常成分 `P_normal`**。
2. **合成先验（synthetic prior）**：用 `G` 把**留出的**正常窗口变成合成异常 `X_syn = G(X_norm^held)`，打分得到 `S_syn = f(X_syn)`，由它得到异常成分的**先验 `P_anom^0`**。
3. **无标签混合（unlabeled mixture）**：测试集分数 `S_test = f(X_test)` 本身是"正常 + 真实异常"的混合，**不带标签**，提供 π 和 `P_anom` 的精修信号。

**全程不使用任何真实标签。**

---

## v0：朴素版（单独不够，但要做，作为消融下界）

**思路**：手里有两堆分数——正常分数 `S_norm` 和合成异常分数 `S_syn`——直接在它们之间定 θ。

两种等价实现：

- **(a) 交点法**：估计 `KDE(S_norm)` 与 `KDE(S_syn)`，取两条密度曲线的交点作 θ。
- **(b) 合成验证集法**：构造带"伪标签"的验证集 `{(S_norm, 0)} ∪ {(S_syn, 1)}`，在其上扫 θ 最大化 F1。

```text
function v0_threshold(f, X_norm, X_norm_held, G):
    S_norm = f(X_norm)                       # 已知正常分数
    X_syn  = G(X_norm_held)                   # 合成异常（用留出正常）
    S_syn  = f(X_syn)                         # 合成异常分数
    # 方式 (a)：密度交点
    θ = crossing_point(kde(S_norm), kde(S_syn))
    # 或方式 (b)：合成验证集 best-F1
    # θ = argmax_θ F1_on({(S_norm,0),(S_syn,1)}, θ)
    return θ
```

**为什么单独不够（致命弱点）**：v0 隐含假设 **`dist(S_syn) ≈ dist(S_real_anom)`**（合成异常分数分布 = 真实异常分数分布）。一旦 `G` 偏"易"（合成异常太显眼），`S_syn` 整体偏高 → θ 被定得偏高 → **漏掉隐蔽的真实异常**（recall 崩）。这正是 sim-to-real gap 的危害，也是 v1 要修的核心。

---

## v1：核心创新——合成先验锚定的混合分布拟合

**关键观察**：测试集分数是一个**两成分混合**：

```
P_test(s) = (1 − π) · P_normal(s) + π · P_anom(s)
```

- 第一成分 `P_normal`：**由已知正常数据钉死**（不再自由估计）；
- 第二成分 `P_anom`：**用合成异常分布 `P_anom^0` 初始化 / 正则化**，再用无标签测试混合**精修**；
- `π`：异常比例，由混合拟合**估出**。

这样就同时用上了三样信息。最后 θ 取**贝叶斯分界**：在 `P(异常 | s) = 0.5` 处。

```text
function v1_threshold(f, X_norm, X_norm_held, G, X_test):
    # 1) 钉死正常成分
    S_norm = f(X_norm)
    P_normal = fit_density(S_norm)             # 固定，不再更新

    # 2) 合成先验
    X_syn = G(X_norm_held)
    S_syn = f(X_syn)
    P_anom0 = fit_density(S_syn)               # 异常成分先验

    # 3) 在无标签测试分数上做"半固定"两成分混合拟合
    S_test = f(X_test)
    π, P_anom = constrained_EM(
        data        = S_test,
        comp1       = P_normal,                # 锚定：冻结
        comp2_init  = P_anom0,                 # 用合成先验初始化
        comp2_prior = P_anom0,                 # 正则：精修后的 P_anom 不许跑离先验太远
    )
    # P_test(s) = (1−π)·P_normal(s) + π·P_anom(s)

    # 4) 贝叶斯分界 θ*：后验异常概率 = 0.5
    posterior(s) = π·P_anom(s) / ((1−π)·P_normal(s) + π·P_anom(s))
    θ_star = solve_for_s( posterior(s) == 0.5 )    # 最小的 s 使 posterior ≥ 0.5
    return θ_star, π
```

### v1 为什么能破"不可辨识性"

纯无监督的两成分混合拟合（只给 `S_test`、不给任何先验）是**不可辨识**的：把同一条曲线拆成"正常+异常"的方式有无穷多种，EM 收敛到哪个解取决于初始化，没有理由相信它对应真实的正常/异常划分。v1 用两个锚点消除这个自由度：

- **`P_normal` 被已知正常数据钉死** → 第一成分不能乱动；
- **`P_anom` 被合成先验初始化并正则** → 第二成分有了"长什么样"的指引。

于是"合成异常"不只是 v0 里定 θ 的一堆样本，更是**让无监督混合拟合变得良定（well-posed）的先验**。这是 v1 相对 v0 的本质升级，也是相对"纯混合模型阈值法"的本质区别。

### v1 对 sim-to-real gap 的鲁棒性

即便 `P_anom^0`（合成）和真实 `P_anom` 有偏差，v1 仍允许 `P_anom` 在**无标签测试混合**的约束下精修——只要合成先验把它放进了正确的"盆地"，精修就能把它拉向真实异常分布。这就是 v1 比 v0 更抗"合成偏易"的机制。正则强度（`comp2_prior` 的权重）是一个旋钮：太强 → 退化回 v0；太弱 → 退回不可辨识。这个权衡要在实验里扫（见 [experiment-plan.md](experiment-plan.md)）。

---

## 检测器无关的接口契约

SCT 不关心 `f` 内部是重建误差、对比表示距离还是分类概率，只要求：

| 接口 | 签名（概念） | 在 GenIAS+CARLA 复现里的落点 |
|---|---|---|
| `score(X) -> s` | 给一批窗口/时间点打分，越大越异常 | CARLA：`get_predictions()` → `1 - probs[:, majority_label]`；本地 baseline：`sigmoid(Conv1DAnomalyClassifier(x))` |
| `score_normal / score_synthetic` | 对正常 / 生成样本调用同一个 `score` | 同上，喂不同输入即可 |
| `generate(X_norm) -> X_anom` | 正常窗口 → 合成异常窗口（同形状） | `GenIASAdapter.__call__` → `GenIAS.generate_anomaly(x, tau)`；可换成 `SubAnomalyAdapter` |

> ⚠️ **两个工程现实（来自接口探查，必须在 v0/v1 实现时处理）**：
> 1. **当前分数是逐窗口（per-window）的，不是逐点（per-timestep）的**。窗口大小 200，stride 因数据集而异（SMAP/MSL=1，SMD=5，Yahoo=1）。idea 里说的"逐点分数"需要在里程碑 ① 增加 **window→timestep 聚合**（重叠窗口取平均/取最大），或者干脆在窗口级别定义 θ 并对应窗口级标签——两种口径都要在论文里讲清楚。
> 2. **分数默认不落盘**（只在内存里，`trainer.py` 的 `all_scores` / CARLA 的 `get_predictions`）。里程碑 ① 要加一个 dump 步骤把 `S_norm / S_syn / S_test` 存成 `.npy`，SCT 才有稳定输入。

这两点不是 SCT 方法本身的缺陷，而是复现项目的现状；记录在此以免实现时被绊到。详见 [../references-genias/genias-overview.md](../references-genias/genias-overview.md)。
