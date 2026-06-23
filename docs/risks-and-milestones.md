# risks-and-milestones：风险与里程碑

## 风险与退路（pre-registered fallbacks）

提前写好"如果打不过，故事怎么讲"，避免事后找补。

| # | 风险 | 触发判据 | 退路 / 重新定位 |
|---|---|---|---|
| R1 | **打不过 POT/SPOT** | 在多数数据集上 v1 的 ORR ≤ POT | 主打**跨数据集稳健性**：报告最差情形（worst-case ORR）和方差，论证"POT 在某些 AR/分布下崩，SCT 不崩"。把卖点从"平均更高"转成"更可靠、方差更小"。 |
| R2 | **增益只在阈值相关指标显现** | AUROC/AUPR/PATE 持平（如预期），但只有 F1/ORR 提升 | 这其实是**预期且正面**的结果——正好坐实"Best-F1 是预言机、部署真实性被忽视"。把受众定位到**关心部署真实性**的人，而不是刷 leaderboard 的人。 |
| R3 | **弱检测器在分数空间分不开** | 某检测器正常/异常分数分布高度重叠（AUROC≈0.5） | 老实**界定适用范围**：SCT 的前提是检测器本身有判别力；分不开时谁都救不了。把它写成"适用条件"，不强行声称通用。 |
| R4 | **sim-to-real gap 太大，v1 精修也救不回** | `S_syn` 与 `S_real_anom` 分布差异巨大且 v1 ORR 接近 v0 | 退到"真实性旋钮"叙事：用 ARP–ORR 曲线说明"需要多真实的生成器才够"，把结论变成对生成器质量的要求（对 GenIAS 这类工作反而是利好）。 |
| R5 | **CARLA pretext 固有坍塌/弱判别**（SMAP **及 SMD**） | SMAP/E-2、P-1 表示塌缩、F1=NaN；SMD machine-2-3 GenIAS+CARLA pretext loss=0、classification loss 焊死、effective_rank≈1.1。**任务0 已对官方逐项核验：复现 CARLA 与官方 zamanzadeh/CARLA@600d4f2a 逐字节一致（服务器仅 4 个 torch2.5/py3.13/单卡/路径兼容垫片，非逻辑改动），pr_evaluate 忠实（无红线②）** → 坍塌系**官方/数据固有、非复现 bug**（见 `references-genias/carla_code_audit.md`，结论 A）。 | **CARLA/SMD 深度线放心搁置**（无代码可修点）：detector-agnostic 主证据靠 m1–m3 三种结构迥异经典检测器；深度线若要 → 换官方 CARLA 本就 work 的数据集(MSL/SMAP 论文域)或换深度检测器(TranAD/USAD)，不在 SMD 修 CARLA。 |
| R6 | **逐点/逐窗口口径混乱导致 ORR 不可比** | 不同方法用了不同评估粒度 | 全套方法**统一口径**（见 method.md / experiment-plan.md），在论文里显式声明；这是纪律问题不是研究风险，但必须前置约定。 |
| R7 | **泄漏导致 ORR 虚高** | 合成异常用了参与训练的窗口 | 强制 held-out 折 + 固定 seed；泄漏消融本身作为证据展示（见 experiment-plan.md (D)）。 |

## 里程碑（按"先证伪、最便宜的先做"排序）

> 顺序原则：**最能快速证伪/定生死的步骤排最前**。里程碑 ① 最便宜，直接决定这条路能不能走。

### ① 复现 GenIAS+CARLA、dump 分数、建 oracle-gap 表 ★最便宜，直接定生死
- 在**可用数据集**上跑通 GenIAS+CARLA（先 SMD machine-2-3，避开 SMAP 塌缩）。
- 加 **dump 步骤**把 `S_norm / S_test`（必要时 `S_syn`）落成 `.npy`（当前默认不落盘）。
- 决定并实现**逐点 vs 逐窗口**口径（window→timestep 聚合或窗口级）。
- 建 **oracle-gap 表**：对比 {Best-F1（上界）, 现有无标签法, 随机（下界）} 的 F1/ORR。
- **go/no-go**：若 oracle-gap 很小（现有简单法已逼近 Best-F1），则 SCT 价值有限，及早止损；若 gap 大，继续。

### ② 实现 v0 + sim-to-real gap 分析
- 实现 v0（交点法 / 合成验证集 best-F1）。
- 画 `S_syn` vs `S_real_anom` 分布对比（仅分析用真实标签）。
- 验证 v0 的失败模式（合成偏易 → θ 偏高 → recall 崩），为 v1 提供动机证据。

### ③ 实现 v1 稳健混合
- 实现合成先验锚定的两成分混合拟合（冻结 `P_normal` + 正则 `P_anom`）+ 贝叶斯分界 θ。
- 扫正则权重；做 π 鲁棒性（UCR 0.6% ↔ SWAN 32.6%）。
- 对比 v0/POT/NASA，给出 ORR 主表（单检测器）。

### ④ 泛化到 2–3 个检测器
- 把 SCT 套到 TranAD/USAD/重建型 VAE（各实现三接口契约）。
- 证明 ORR 增益跨检测器成立 → 支撑"通用即插即用模块"定位。

### ⑤ 理论 + 全套消融
- 理论：θ 选择的**后悔界（regret bound）**；混合模型的**可辨识性（identifiability）**论证（合成先验如何保证良定）。
- 全套消融：泄漏消融、真实性旋钮（ARP–ORR）、point-adjustment 有无、不变量（AUROC/AUPR/PATE 持平）验证。

### ⑥ 写作 + 投稿
- 目标受众：关心**部署真实性**、批评 Best-F1 预言机的群体（呼应 Wu & Keogh / Kim et al.）。
- 故事主线：标准 F1 指标 + 无标签选 θ + 合成先验破不可辨识 + 阈值无关指标作不变量。

## 进度看板（粗略）

| 里程碑 | 状态 | 备注 |
|---|---|---|
| ① 复现/dump/oracle-gap | **经典线已完成 → GO**（SMD 28实体×3检测器；CARLA 线⏸待服务器） | `experiments/m1_oracle_gap/oracle_gap_table.md`：可部署固定规则 median-ORR≈0.72/worst≈0.03 vs ceiling≈0.95；不变量全过 |
| ② v0 + v1 + gap 分析 | **已完成（SMD classic）** | `experiments/m2_synthetic_calibration/`：v0/v1 未超最佳固定规则、距 ceiling 仍有差距；**决定性诊断**：已知-π 时 θ=Q_(1-π)(S_test) median-ORR=0.934≈ceiling → 唯一瓶颈=无标签 π 估计在 train/test 漂移下失真（π̂ 高估~5×）。隔离断言通过 |
| ③ 抗漂移无标签 π 估计 | **已完成（SMD classic）→ 瓶颈实质攻克** | `experiments/m3_drift_robust_pi/`：仿射漂移校正+超额密度积分 π̂，零标签 **drift_excess median-ORR=0.721 超 champion 0.637**，π̂/π 10.2→1.64，回收 champion→ceiling 差 28%；ORR 改善由 π̂ 改善解释(corr +0.75)。未达内部上界 0.934（非仿射残差/低π/弱检测器）|
| ④ CARLA detector-agnostic | **本地部分完成；CARLA 三问 ⏸ 待服务器分数** | `experiments/m4_carla_agnostic/`：口径核对过(非红线②)、`run_carla.py`(封装 m3，自测逐位复现)、`m4_analysis.py`(经典锚点+三问报告就绪)、`server_tasks/carla_dump/dump_carla_synth_scores.py`(S_syn)。回传后一键出三问(agnostic/漂移更小?/synth-prior 翻身?) |
| ⑤ 非仿射漂移 + UCR/SWAN | 未开始 | 攻 m3 残留 0.21；UCR/SWAN 验 π 极端(DATA-BLOCKED, DATA_REQUEST.md) |
| ④ 多检测器 | 未开始 | |
| ⑤ 理论 + 消融 | 未开始 | |
| ⑥ 写作 | 未开始 | |
