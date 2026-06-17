# 里程碑③ — 抗漂移无标签 π 估计 · 阶段A 决策锁定（PLAN）

> 唯一目标：攻克 m2 诊断锁定的瓶颈——**train/test 漂移下的无标签 π 估计**。把 v1 的 median-ORR
> 从 0.52 推向内部上界 **0.934**（已知-π 诊断），且 **π̂/π 从 ~5 收向 1**。
> 复用 m1/m2 的 S_normal/S_test/y_test 与同一 f1/ORR 管线，不重 dump、不另写对齐。

---

## 0. 两条贯穿标尺（每个方法都对照）

- **A. 内部上界 = 0.934**（已知真实 π 时 θ=Q₍₁₋π₎(S_test)）。新方法的 median-ORR 与它比，报"回收了
  champion(0.637)→ceiling(0.934) 这段差的百分之几"。
- **B. π̂/π 收敛**：报每方法 π̂/π median（当前 naive≈5–10），目标 →1。**ORR 改善必须能被 π̂/π 改善解释**，
  否则疑似过拟合/碰巧，需查清。

## 1. 根因复述（含证据）

m2 证据：用 **train 经验 CDF** 把 S_test 映到 PIT 空间时，**test 正常分数整体高于 train**
（实测 `P(u_test>0.5)≈0.78`，理想 0.5；且 held-out 正常≈fit 折 → 排除"检测器过拟合训练折"，
是真·概念漂移）。于是 test 正常点被误判为"超额质量"→ **π̂ 系统性高估 ~5–10×**。
m2 已证 θ=Q₍₁₋π₎(S_test) 机制近最优（0.934）；**唯一短板是 π̂**。

## 2. 候选方法（均**零真实标签**；只用 S_normal + S_test 无标签分布 + 合成先验 S_syn）

> 共同的抗漂移基件 = **仿射漂移校正**：假设 test 正常成分是 train 正常的平移/缩放
> `P_normal^test(s)=P_normal^train((s−a)/b)`。用 **S_test 的低分位区 p∈[0.1,0.5]**（π 小→低区几乎全正常，
> 这是"异常分数高"的**结构先验**，**非**标签）最小二乘拟合 `Q_p(S_test)=a+b·Q_p(S_normal)` 得 (a,b)。
> 校正后 `u=F_train((S_test−a)/b)` 使 **test 正常→近 Uniform**（原型实测：校正后正常 frac u>0.9=0.077≈0.1，
> 异常 median u=0.898，信号保留）。**全程无 y_test。**

| 方法 | π̂ 怎么估 | 用到的无标签信息 | 备注 |
|---|---|---|---|
| **M1 drift+excess（主，已验证）** | 校正后 u 空间，`π̂=∫₀¹ (g(u)−1)⁺ du`（g=KDE(u)，正常密度=1，积全部超额密度） | S_normal, S_test | **不依赖合成先验**，绕开 sim-to-real gap |
| M2 drift+synthEM | 校正后 u 空间，以合成先验 KDE(u_syn) 为 P_anom 做 1 参 EM 估 π | + S_syn | 受 sim-to-real gap 影响（合成偏 u≈1，原型 π̂ 偏低）；作对照 |
| M0 naive+excess（消融） | **不校正**，直接 u=F_train(S_test) 上的 ∫(g−1)⁺ | S_normal, S_test | 证明漂移校正的必要性（π̂/π~10） |
| M3 sensitivity（诊断） | 报 ORR 随假设 π̂ 的曲线 + 对 π̂ 误差不敏感的稳健 θ | S_test | 量化机制对 π̂ 的敏感度 |

**θ 选取（复用 m2 v1_testq 机制，抗漂移）**：`θ=Q₍₁₋π̂₎(S_test)`（用 test 自身分位，天然抗漂移）。
**只替换"π 怎么估/基线怎么重标定"这一被诊断锁定的部件，其余不动。**

## 3. 隔离纪律（扩展到 m3 全部新函数）

- 漂移估计 `estimate_affine_drift(S_normal, S_test)`、π 估计、重标定、θ 选取——**签名禁含 y_test**。
- `selfcheck()` 三连断言（inspect 签名无 y/label / 传 y_test 抛 TypeError / 无标签全局），覆盖 m3 全部标定函数。
- y_test 仅用于：事后 F1/ORR；**仅诊断**地核对 π̂/π、漂移 (a,b) 准不准。注释标明用途类别。
- "低分位区是正常"是**结构先验（异常分数高）**，不是 y_test 筛选——不碰标签。

## 4. 评估口径（与 m1/m2 完全一致）

逐窗口（点级 window=1）、AUROC≥0.7 子集、median-ORR/worst/F1 + **π̂/π**。对照组固定：
quantile_99(champion 0.637)、in-hindsight ceiling(0.940)、**已知-π 诊断(0.934, 内部上界)**、
m2 v0_synF1(0.565)/v1(0.523)，+ m3 各方法。所有 θ 经 m1 `f1_at_threshold` 同一管线打分。

## 5. 成功判据（自定，可调）

某**不偷看标签**的方法：(i) median-ORR **显著 > 0.637** 且明显向 0.934 收敛；(ii) **π̂/π median 明显向 1 收**；
(iii) ORR 改善可由 π̂/π 改善解释。**原型已初步达成**（M1：ORR 0.721>0.637，π̂/π 10→1.64）；阶段B 正式化 + 跑全。

## 6. 产物

- `drift_robust_pi.py`（M0/M1/M2 + 漂移校正 + 隔离断言）→ `results/<entity>_m3.json`
- `analysis`（漂移 (a,b) 诊断、校正前后 PIT、ORR-by-π̂ 敏感性、π̂/π）
- `m3_results_table.md`、`drift_analysis.md`、journal 追加、`DATA_REQUEST.md`（UCR/SWAN）。

## 7. 受阻/待服务器（不阻塞 m3 主线）

- UCR(0.6%)/SWAN(32.6%) 仍 **DATA-BLOCKED**（本地仅 SMD）→ 产 `DATA_REQUEST.md`。
- CARLA 深度线 ⏸ 待服务器：双重价值（验 detector-agnostic + 看深度表示漂移是否更小→π̂ 可能天然更准）。
  分数回传后用同一套 m3 代码跑一遍作第二证据。
