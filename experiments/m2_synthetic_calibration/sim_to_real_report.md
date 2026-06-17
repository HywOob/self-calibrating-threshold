# 里程碑② — sim-to-real / 估计准确性 / 泄漏 报告

> AUROC≥0.7 子集（58 cells）。u=PIT(以 S_normal 经验 CDF)，跨检测器可比。

## 1. sim-to-real gap（S_syn vs 真实异常分数，u 空间）

| 生成器 | Wasserstein(median) | KS(median) | median u_syn | (参考)median u_real |
|---|---|---|---|---|
| subanomaly_heldout | 0.033 | 0.487 | 0.999 | 0.998 |
| noise_heldout | 0.035 | 0.639 | 1.000 | 0.998 |
| mixed | 0.033 | 0.506 | 1.000 | 0.998 |

- 真实异常 median_u=0.998, frac>0.99(median)=0.68。
- gap 显著性：KS/Wasserstein 越大 → 合成与真实异常分数差异越大 → v1 精修越必要。

## 2. v1 π 估计准确性（诊断）

- |π̂−π| median=0.1883，π̂/π median=4.98（≫1 ⇒ 高估）。
- 真实 π median=0.0324，π̂ median=0.2213。

## 3. 泄漏消融（v0_synF1：train-fold 合成 vs held-out 合成）

- ORR(train-fold合成)−ORR(held-out合成) median=+0.0000。≈0 ⇒ 此底座泄漏影响小，held-out 做法稳健。
- 合成分数均值 fold vs held：median(fold)=8.213 vs median(held)=8.115。

## 4. ★关键诊断：瓶颈是否纯在「无标签 π 估计」

- **已知真实 π → θ=Q_(1-π)(S_test) 的 median-ORR = 0.934**（≈ ceiling 0.940）。
  即：若 π 已知，仅用 test 自身分布取顶端 π 分位（抗漂移）即可逼近 oracle。
- 对比 v1 实际 median≈0.546（见结果表）：v1 与该天花板的差 **几乎全部来自 π̂ 估计误差**（π̂/π median=5.0）。
- **结论**：SCT「估 π→阈值」框架的**阈值机制正确且近 ceiling**；唯一瓶颈=**无标签 π 估计在 train/test 漂移下失真**。

## 5. 结论与推荐

- sim-to-real gap（mixed KS median=0.506）：显著（点级生成器分数分布与真实异常仍有差距，IForest 最甚）。
- v1 π̂ 高估（ratio median=5.0），根因=SMD train/test 漂移（test 正常分数整体高于 train）→ 基于 S_normal 的 π 估计失真。
- 泄漏：held-out vs train-fold 合成的 ORR 差 ≈0 → 此底座无泄漏，held-out 做法已验证稳健。
- **推荐下一步**：
  (1) **主攻无标签 π 估计的抗漂移化**（这是被诊断锁定的唯一瓶颈）：如显式建模 P_normal 平移/缩放、或用 test 自身低分位重标定正常基线，再 θ=Q_(1-π̂)(S_test)；
  (2) 补 π 极端数据集 UCR(0.6%)/SWAN(32.6%)（**当前本地仅 SMD，数据缺失 DATA-BLOCKED**，需下载/服务器）；
  (3) CARLA 深度检测器线（服务器）：验证 detector-agnostic + 看深度表示的漂移是否更小。
