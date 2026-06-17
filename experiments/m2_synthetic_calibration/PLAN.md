# 里程碑② — v0/v1 合成标定 · 阶段A 决策锁定（PLAN）

> 目的：在**零真实标签选 θ** 下，用 v0（朴素合成标定）/ v1（合成先验锚定混合拟合）把 ORR 从
> m1 的"可部署固定规则"水平（median≈0.717）推向"adaptive-ceiling"（median≈0.946）。
> 复用 m1 的 S_normal/S_test/y_test（同尺度同对齐）与 f1/ORR/不变量管线，只换"如何选 θ"。

---

## 0. 真实标签隔离（命根，物理隔离）

两类用途在代码里**物理分离**，绝不混用：
- **选 θ（标定）**：只用 `S_normal` + 合成异常分数 `S_syn` + `S_test` 的**无标签**分布。
  → 所有标定函数（v0/v1）**签名里不得出现 y_test/label**；模块内不得有 y_test 全局。
- **评估/诊断**：算最终 F1/ORR、sim-to-real gap、核对 π̂ —— **可用 y_test，仅事后**。
  → 放在 `analysis.py` 与 driver 的"评估阶段"，与标定阶段分离。

**隔离断言**（`synth_calibration.py:selfcheck()`，必须通过才继续）：
1. `inspect.signature` 检查每个标定函数无 `y_test/y/label*` 参数；
2. 向标定函数传 `y_test=<tripwire>` 必须抛 `TypeError`（签名根本不接受标签）；
3. 标定模块无名为 `y_test/labels` 的全局。

---

## 1. 标定用合成异常怎么造（held-out synthetic，防泄漏）

**粒度 = 与 m1 完全一致：逐点（window=1），38 维 z-score 特征空间。**

- **留出正常数据来源**：m1 的 `dump_scores.py` 用 `rng=default_rng(seed=42)` 抽 `fit_idx =
  rng.choice(n_train, train_cap=20000)` 拟合检测器，再对**全训练集**打分得 S_normal。
  → **held-out 正常 = 训练集中未进 fit_idx 的点**（约 n_train−20000 个，检测器**没见过**）。
  用 meta.json 里记录的 `seed`/`fit_subsample_train_cap` **精确复现** fit_idx，取补集即 held-out。
- **同尺度保证（关键，防红线②类口径问题）**：S_syn 必须与 S_normal/S_test 同尺度。做法：
  **用 meta.json 的 seed/params/fit_idx 确定性重建 m1 检测器**，先**核对重建**（重打全训练集
  ≈ m1 的 S_normal，逐点容差）→ 通过后，对合成异常打分得 S_syn（必然同尺度）。
  > ⚠️ **ASSUMPTION**：m2 为产出 S_syn 这一**新产物**，确定性重拟合 classic 检测器（本地、轻、
  > 用户已明确 classic 属本地范畴）。**m1 的 S_normal/S_test/y_test 原样复用、不改不重 dump。**
  > 重建核对就是"口径对齐"的证明；若某 cell 重建对不上 S_normal（不该发生），跳过并标注。
- **生成器 G（realism knob 档位；经典底座无配套 GenIAS）**：
  | 档位 | 生成器 | 点级实现 |
  |---|---|---|
  | 中（**主**） | `subanomaly` | 随机选 ~30% 维，施加 {spike/scale/shift} 之一（仿 CARLA SubAnomaly 的特征级版） |
  | 低（消融） | `noise` | 全维加 N(0,(kσ)²)（z 空间 k=3），整体推离正常流形 |
  | 高 | **GenIAS** | 仅适用 CARLA 窗口级，留给服务器 CARLA 线（见 server_tasks）；经典点级不适用 |
  主结果用 `subanomaly`；`noise` 作 realism-knob 消融。生成数量 N_syn = min(held-out 大小, 5000)。

---

## 2. v0：朴素合成标定（两判据，标定只用合成标签）

记 `S_norm=S_normal`，`S_syn`。两判据都**不碰 y_test**：
- **(a) 交点法**：`kde_n=gaussian_kde(S_norm)`、`kde_s=gaussian_kde(S_syn)`，在 [median(S_norm),
  median(S_syn)] 区间网格上找 `kde_s(s) ≥ kde_n(s)` 的最小 s（密度交点 / 等先验似然比边界）= θ。
- **(b) 合成验证集 best-F1**：构造 `{(S_norm, 0)} ∪ {(S_syn, 1)}`，扫 θ 最大化 F1
  —— 此处 F1 用**合成标签**（0=正常,1=合成异常），**绝非 y_test**。复用 m1 `f1_at_threshold`
  喂合成 (scores,labels) 即可。θ = argmax-F1。

## 3. v1：合成先验锚定混合拟合 + 贝叶斯分界

模型 `P_test(s) = (1−π)·P_normal(s) + π·P_anom(s)`，在 S_normal 的标准化空间内拟合（数值稳健，
θ 再反变换回原尺度）：
- **P_normal 钉死**：`gaussian_kde(S_norm_std)`，全程冻结。
- **P_anom 参数化 + 合成先验初始化/正则**：高斯 `N(μ_a,σ_a²)`，初值 `μ0=mean(S_syn_std),
  σ0=std(S_syn_std)`；EM 的 M 步把 μ_a,σ_a **收缩拉向 (μ0,σ0)**（权重 λ，realism 旋钮）。
- **EM 在无标签 S_test_std 上**（不碰 y_test）：
  - E：`r_i = π·P_anom(s_i) / [(1−π)·P_normal(s_i)+π·P_anom(s_i)]`
  - M：`π=mean(r_i)`；`μ_a=(Σr_i s_i+λμ0)/(Σr_i+λ)`；`σ_a²=(Σr_i(s_i−μ_a)²+λσ0²)/(Σr_i+λ)`
  - π 裁剪到 [1e-4,0.5]；迭代至收敛或 200 步。
- **θ = 贝叶斯分界**：后验 `P(异常|s)=0.5` ⇔ `π·P_anom(s)=(1−π)·P_normal(s)`；在标准化网格上
  取正常 bulk 之上的最小交点 s\*，再 `θ_raw = s\*·σ_norm+μ_norm`。
- **可辨识性**：P_normal 被已知正常**锚定**冻结 + P_anom 被合成先验**初始化并正则** → 破解纯无监督
  两成分拟合的不可辨识（method.md v1 论证）。λ：太大→退化回 v0；太小→退回不可辨识。默认 λ 适中，
  作为旋钮记录（消融可扫）。

## 4. 对照方法（与 m1 同口径，逐点 ORR）

行 = m1 全部基线 `{quantile_90/95/99/99.9, 3σ, POT_q1e-2/q1e-3, random}` + `oracle(Best-F1, 分母)`
+ **`v0_intersect`、`v0_synF1`、`v1`**。主指标 `ORR=方法F1÷Best-F1`，逐点；headline 用 **AUROC≥0.7 子集**
的 median-ORR / worst-case / F1。**所有 θ 经 m1 `f1_at_threshold` 同一管线打分。**

## 5. 必做分析（口径）

- **sim-to-real gap**：S_syn 分布 vs **真实异常分数分布**（`S_test[y_test==1]`，仅分析用 y_test）。
  量化散度：Wasserstein-1 + KS 统计量。gap 显著 → 支撑 v1 的精修必要性。
- **v1 估计准确性**：v1 无标签估的 `π̂` vs 真实 `π=y_test.mean()`；`P̂_anom` 的 (μ̂,σ̂) vs 真实异常分数的
  (μ,σ)。报误差。仅诊断。
- **泄漏消融**：用 `S_syn(held-out)` vs `S_syn(train-fold，参与拟合的点生成)` 标定，比较 θ 与 ORR，
  量化泄漏抬分多少、对 θ/ORR 的影响。
- **π 鲁棒性**：跨 28 实体（π 天然不同）看 v1 的 ORR 方差/worst 是否优于最佳固定分位；画 ORR–π 与 m1 对比。

## 6. 产物

- `synth_scores.py` → `synth/<DET>/<entity>/{S_syn_subanomaly_heldout.npy, S_syn_subanomaly_trainfold.npy,
  S_syn_noise_heldout.npy, meta.json}`（+ 重建核对结果）。
- `synth_calibration.py` → `results/<entity>_m2.json`（v0/v1 的 θ/F1/ORR，每检测器；隔离断言结果）。
- `analysis.py` → `analysis/{sim_to_real.json, leakage.json, pi_robust.json}` + 图。
- `m2_results_table.md`、`sim_to_real_report.md`、journal 追加。

## 7. 自动结论（阶段C）

(a) v1（及 v0）相对 m1 最佳固定规则（median 0.717）的提升是否成立、多大，是否逼近 ceiling(0.946)；
(b) v0→v1 增量是否值得 v1 复杂度（若 sim-to-real gap 小、v0 已够 → 老实说 v1 边际有限）；
(c) 推荐下一步：是否补 π 极端数据集（UCR 0.6%/SWAN 32.6%）、是否进里程碑③（多检测器 + 服务器 CARLA 线）。
