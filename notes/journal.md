# 调研日志（journal）

按日期记录调研进展。建议正序（早→晚）追加。每条用下面的模板。

## 模板（复制使用）

```
### YYYY-MM-DD
- **做了什么**：
- **发现 / 结论**：
- **遇到的问题 / 待解**：
- **下一步**：
- **关联**：（idea.md / method.md / 里程碑 ? / 某 commit / 某文件）
```

---

### 2026-06-16
- **做了什么**：建立 SCT 调研工作区（`code\self-calibrating-threshold`，与 GenIAS 复现项目 `.复现项目` 同级）；只读探查 GenIAS+CARLA 复现项目的关键接口；整理 idea 入档；确认 9 个 benchmark 与 11 篇待读文献链接。
- **发现 / 结论**：
  - **Best-F1 oracle 的实锤位置**：`.复现项目/third_party/CARLA/utils/evaluate_utils.py:pr_evaluate`（L171）——`scores = 1 - probs[:, majority_label]`（L182）→ `precision_recall_curve(labels, scores)`（L186）→ argmax-F1 取 `best_threshold`（L201）。这正是 SCT 要替换的对象；项目已用 `get_last_best_threshold()` 把它捕获出来。
  - **异常分数接口**：CARLA 走 `get_predictions()`→`pr_evaluate()`；本地 baseline 走 `sigmoid(Conv1DAnomalyClassifier)`（`src/baseline_backbone/`）。
  - **GenIAS 生成器接口**：`src/genias/model.py:210 generate_anomaly(x, tau)`，由 `GenIASAdapter`（`adapter.py:48`）按 `AnomalyGenerator` Protocol 封装，可与 `SubAnomalyAdapter` 互换。
  - **三个工程现实**（影响里程碑 ①）：① 分数当前是**逐窗口**非逐点；② 分数**默认不落盘**；③ **CARLA pretext 在 SMAP/E-2、P-1 塌缩**，复现已 pivot 到 SMD（machine-2-3 best-F1≈0.59）。
  - **9 benchmark 的 AR%** 从 0.6%（UCR）到 32.6%（SWAN），天然支撑 π 鲁棒性实验。
- **遇到的问题 / 待解**：逐点 vs 逐窗口口径未定；held-out 合成集无现成 API（需 seed+折切分）。
- **下一步**：执行里程碑 ①——在 SMD 上跑通、加 dump、定口径、建 oracle-gap 表（go/no-go）。
- **关联**：[../docs/idea.md](../docs/idea.md)、[../docs/risks-and-milestones.md](../docs/risks-and-milestones.md) 里程碑 ①、[../references-genias/genias-overview.md](../references-genias/genias-overview.md)。

---

<!-- 在此之上/之下继续追加新条目 -->

### 2026-06-17 — 里程碑① 阶段A（PLAN + 决策锁定）

- **做了什么**：
  - 通读 SCT/docs 全部 + genias-overview，逐行读 `third_party/CARLA/utils/evaluate_utils.py:pr_evaluate`（L171–208）锁定真实对齐/F1 逻辑。
  - 排查"best-F1≈0.59 那次的 CARLA 分数能否复用"：**不能**——`outputs/stage5_smd_gamma_pivot/genias_carla/machine-2-3/summary.json`（含 F1=0.5895）已被清理，全仓无 CARLA ClusteringModel ckpt、无 testprobs/trainprobs CSV，只剩 pretext_features_{train,test}.npy（不足以重建 probs）。
  - 探查环境：torch=2.8.0+**cpu**（无 GPU）。`run_smd_genias_carla.py` 会从零重跑 CARLA pretext(对比学习)+classification（无 ckpt 复用），CPU 上数小时 → **命中红线④（显著耗时/耗算力），不自主重训**。
  - 写 `_validate_repro.py` 验证替代底座（classic 无监督检测器 IForest/LOF/OCSVM，复现项目已在 SMD 28 实体上跑通、分数落盘）：在 machine-2-3 上**复现 OCSVM best-F1=0.5696（参考 0.5700，几乎精确）**，LOF/IForest 因 sklearn 版本敏感有偏差但量级一致。**确认 S_normal（训练正常分数）可与 S_test 同尺度获得**（用原始 decision 分数，不做逐分数 z-norm）。
- **关键决策（ASSUMPTION）**：里程碑① 的 oracle-gap go/no-go **改用 classic 检测器底座**（IForest/LOF/OCSVM），而非重跑 CARLA。理由：(1) CARLA 分数已清理且重训命中红线④；(2) SCT 本就标榜 detector-agnostic，classic 检测器是合法打分器；(3) classic 底座可一次性覆盖 **SMD 28 实体 × 3 检测器**，远比单次 CARLA(n=1) 稳健，直接回应"别在 n=1 上拍死"。pr_evaluate 的对齐/F1 逻辑被**忠实复刻**；classic 为逐点(window=1)、score↔label 严格 1:1，比 CARLA 窗口级更干净，公平性铁律满足。全程只读 `.复现项目`，所有产物落 SCT/experiments/m1_oracle_gap/。
- **环境**：用 `D:/Anaconda/envs/S2A/python.exe`（numpy1.26.4/scipy1.15.3/sklearn1.7.2；base env 的 scipy/sklearn 因 numpy2.0.2 冲突损坏）。
- **下一步**：写 PLAN.md（本阶段产物）；然后 dump_scores.py / oracle_gap.py（阶段B）。
- **关联**：[../docs/method.md](../docs/method.md) 工程现实、[../docs/risks-and-milestones.md](../docs/risks-and-milestones.md) R5/里程碑①、experiments/m1_oracle_gap/PLAN.md。

### 2026-06-17 — 里程碑① 阶段B/C（跑完 + go/no-go）+ 双机协作脚手架

- **做了什么**：
  - 实现并自验 `dump_scores.py`（dump S_normal/S_test/y_test+meta，同尺度原始分数）、`oracle_gap.py`（全部 θ 法过同一 `f1_at_threshold`，oracle 与 sklearn 交叉核对，不变量自检）、`make_table.py`（聚合 + 诚实分析 + 自动 go/no-go）。
  - 本地跑通 **SMD 28 实体 × 3 检测器 = 84 个 (检测器,实体)**（经典检测器属本地范畴；OCSVM ~38s/实体，全程 ~20min）。产物 `experiments/m1_oracle_gap/{scores,results,oracle_gap_table.md}`。
- **不变量（管线没串味）**：AUROC/AUPR 跨所有取阈值方法**逐位恒等 ✓**；oracle 经共用管线复现 best-F1（容差1e-6）**全过 ✓**。**红线③未触发。** 旁注：4 个 LOF 实体 AUROC<0.5（弱/反向检测器，R3），已用 AUROC≥0.7 子集稳健化处理，非管线问题。
- **关键数字（go/no-go）**：
  - **可部署单一固定规则**（一条规则打全 benchmark，AUROC≥0.7 子集）：IForest=quantile_99 median-ORR=0.813、OCSVM=quantile_99=0.717、LOF=POT_q1e-3=0.345；**跨检测器 median-ORR≈0.717，worst-case≈0.026**。
  - **事后挑最好**（偷看 π 的 ceiling）：median≈0.946。**0.72→0.95 的差 = SCT 的价值空间。**
  - ORR–π 关系（表 §4）：best-fixed-rule 随 π 明显漂移（高 π 偏 quantile_90，低 π 偏 quantile_99.9/POT）→ 固定分位不可跨 π 部署。
- **结论：GO（进里程碑②）**。判据：可部署 median-ORR<0.90 且 worst-case<0.70 → gap 大、简单法不稳。n=84，非单点。
- **双机协作脚手架**：`.gitignore`（artifacts/+*.npy 等忽略，手动同步）、`artifacts/README.md`、`README.md` 双机约定；`git init`(main) + 首个 commit `78c6cfa` + `git remote add origin git@github.com:HywOob/...`。**首次 push 前停下（红线⑤）：远端为空仓，首推将是干净的 `git push -u origin main`，无冲突风险，待 user 确认。**
- **⏸ 待服务器执行：CARLA 分数 dump**（`server_tasks/carla_dump/`：`sct_carla_score_hook.py` 捕获 + `dump_carla_scores.py` 编排 + `RUN_ON_SERVER.md`）。在 GPU 服务器复现 GenIAS+CARLA（或 stock），捕获 CARLA 逐窗口 S_normal/S_test，产物落 `artifacts/carla/<entity>/`，scp 回本地后用 `oracle_gap.py --detectors CARLA_*` 跑同一套分析。**未本地验证**（无 GPU），服务器侧按 RUN_ON_SERVER §4 verify。
- **ASSUMPTIONS（本里程碑做出的不确定决策）**：
  1. **底座用经典检测器替代 CARLA**：CARLA 0.59 分数已清理 + 本地 CPU + 重训命中红线④ → 用经典检测器（更稳健，n=84），CARLA 转服务器并行任务。
  2. **同尺度分数**：用检测器原始 decision 分数（不逐分数 z-norm），保证 S_normal 的 θ 可搬到 S_test。best-F1/ORR 对单调变换不变。
  3. **POT/SPOT**：S_normal 超过 Q98 的超越量拟合 GPD 反推 θ；拟合失败回退 Q(1-q)（meta 标注 fallback）。
  4. **go/no-go 判据阈值**（median-ORR 0.90 / worst 0.70）为本里程碑自定，可由 user 调整。
  5. **CARLA dump 的 train/test 区分**靠"train 调用 targets 全 0"（仅 SMD train=normal 成立）。
  6. **首推策略**：远端空仓，建议 `git push -u origin main`（待确认）。
- **下一步**：等 user 确认首推；进里程碑②（v0 + sim-to-real gap）；CARLA 服务器任务并行。
- **关联**：experiments/m1_oracle_gap/{PLAN.md,oracle_gap_table.md}、server_tasks/carla_dump/、[../README.md](../README.md) 双机约定。

### 2026-06-17 — 里程碑② 阶段A（PLAN + 决策锁定）

- **做了什么**：读 m1 PLAN/表 + method.md 对齐口径；写 `experiments/m2_synthetic_calibration/PLAN.md`，锁定：真实标签隔离纪律、held-out synthetic 造法、v0 两判据、v1 锚定混合 EM、对照与分析口径。
- **口径对齐检查（防红线②）**：**通过**。S_syn 可与 S_normal/S_test 同尺度——用 m1 meta.json 记录的 seed/params/fit_idx **确定性重建检测器**，重打全训练集核对 ≈ m1 S_normal（容差），再对合成异常打分得 S_syn。生成器输入=检测器输入（38维 z 特征点），兼容。**不触红线②，继续阶段B。**
- **关键 ASSUMPTION**：为产出 **S_syn 这一新产物**，m2 确定性**重拟合 classic 检测器**（本地、轻，user 已明确 classic 属本地范畴）；**m1 的 S_normal/S_test/y_test 原样复用、不改不重 dump**。重建核对=口径对齐证明。若 user 本意是"连重拟合都不许"，需告知替代方式（但 S_syn 无法不经检测器获得）。
- **隔离设计**：标定函数签名禁含 y_test；`selfcheck()` 三连断言（inspect 签名 / 传 y_test 抛 TypeError / 无 label 全局）。
- **生成器**：主用 `subanomaly`（中档，仿 CARLA SubAnomaly 的特征级点版），`noise`（低档）作 realism 消融；GenIAS（高档）留 CARLA 窗口级服务器线。
- **下一步**：synth_scores.py（产 S_syn + 重建核对）→ synth_calibration.py（v0/v1 + 隔离断言）→ analysis.py。
- **关联**：experiments/m2_synthetic_calibration/PLAN.md、复用 m1 `oracle_gap.py:{f1_at_threshold,oracle_best_f1}`。

### 2026-06-17 — 里程碑② 阶段B/C（v0/v1 跑完 + 关键诊断）

- **做了什么**：synth_scores（28×3，重建 **bit-exact rel_max_diff=0**）；synth_calibration（v0_intersect/v0_synF1/v1/v1_testq，84 cells，**隔离断言通过 ✓**）；analysis（sim-to-real/π准确/泄漏/π鲁棒/已知-π天花板）；make_reports。产物 `experiments/m2_synthetic_calibration/{m2_results_table.md, sim_to_real_report.md, results/, analysis/}`。
- **关键数字（AUROC≥0.7, 58 cells, pooled median-ORR）**：quantile_99(deployable champion)=0.637、in-hindsight ceiling=0.940；**v0_synF1=0.565、v1=0.523、v1_testq=0.546、v0_intersect=0.259**。逐检测器中位：IForest v0synF1 0.553/v1 0.492（弱，q99 0.813 胜）；OCSVM v0synF1 0.692≈q99 0.717；**LOF v1 0.333 > q99 0.227**（弱检测器上 v1 反而有用）。v0_synF1 在 30/58 cell 上 > quantile_99（逐 cell 有竞争力，但 median 被 IForest 拖低）。
- **★决定性诊断**：**已知真实 π → θ=Q_(1-π)(S_test)（用 test 自身分布、抗漂移）median-ORR=0.934 ≈ ceiling 0.940**（IForest 0.931/LOF 0.901/OCSVM 0.966）。⇒ **SCT「估π→阈值」的阈值机制正确且近 ceiling；v1 与天花板的整段差几乎全部来自 π̂ 估计误差**。
- **根因**：SMD **train/test 概念漂移**（test 正常分数整体高于 train：P(u_test>0.5)≈0.78 而非 0.5；held-out 正常≈fit 折，排除"检测器过拟合训练折"的解释）→ 基于 S_normal 的无标签 π 估计高估 ~5×（π̂/π median≈5.0）。叠加 **点级 sim-to-real gap 显著**（mixed KS median≈0.51：合成异常"偏易"，几乎全落 u≈1，而真实异常 frac>0.99 仅 0.68，含被漏检的隐蔽异常）。
- **泄漏消融**：held-out vs train-fold 合成的 ORR 差 ≈0（此底座无过拟合→无泄漏，held-out 做法已验证稳健）。
- **隔离断言**：通过（签名禁 y_test / 传 y_test 抛 TypeError / 无标签全局）。**真实标签零进入选 θ。**
- **结论**：(a) 在 SMD classic 底座上，v0/v1 **未超过**最佳固定规则、距 ceiling 仍有差距；(b) v0→v1 增量≈0（v1 被漂移拖累，边际有限）——**但这不是框架失败**：诊断锁定唯一瓶颈=无标签 π 估计的抗漂移化；(c) 推荐：①主攻抗漂移 π 估计（显式建模 P_normal 平移/用 test 低分位重标定正常基线，再 θ=Q_(1-π̂)(S_test)）；②补 UCR(0.6%)/SWAN(32.6%)（本地仅 SMD，**DATA-BLOCKED**）；③CARLA 服务器线验 detector-agnostic + 看深度表示漂移是否更小。
- **ASSUMPTIONS/自主决策**：①为产 S_syn 重拟合 classic 检测器（bit-exact 复现核对，m1 分数不改）；②主合成先验改用 **mixed=subanomaly+noise**（subanomaly 对 IForest 偏弱，诊断后自主改，已记 PLAN/此处）；③v1 三轮迭代（raw-KDE→PIT指数超额→抗漂移约束）后定为 PIT+抗漂移，π̂ 仍受漂移限制属真实数据特性非 bug；④go/no-go 未"拍死"v1——用已知-π诊断给出精确瓶颈与路径。
- **关联**：m2_results_table.md、sim_to_real_report.md、analysis/{oracle_pi_testq,pi_robust,sim_to_real,leakage,pi_accuracy}.json + 图。

### 2026-06-17 — 里程碑③（抗漂移无标签 π 估计，攻克 m2 瓶颈）

- **做了什么**：5 轮原型定型方案 → 写 PLAN.md + `drift_robust_pi.py`（M0 naive_excess / M1 drift_excess / M2 drift_synthEM，**隔离断言通过 ✓**）+ `make_m3_reports.py` + `DATA_REQUEST.md`。SMD 28×3=84 cell 跑全。产物 `experiments/m3_drift_robust_pi/{m3_results_table.md, drift_analysis.md, results/}`。
- **方法**：仿射漂移校正——用 **S_test 低分位 p∈[0.1,0.5]**（结构先验：异常分数高→低区≈正常，**非标签**）最小二乘拟合 `Q_p(S_test)=a+b·Q_p(S_normal)` 得 (a,b)；校正后 `u=F_train((S_test−a)/b)` 使 test 正常→近 Uniform；π̂=**∫(g(u)−1)⁺**（超额密度积分，不依赖合成先验→绕开 sim-to-real）；θ=Q₍₁₋π̂₎(S_test)（复用 m2 v1_testq 抗漂移机制）。**全程零 y_test。**
- **关键数字（AUROC≥0.7, 58 cells, median-ORR）**：内部上界(已知-π)=0.934、champion(q99)=0.637、m2 v1=0.523。**drift_excess=0.721（worst 0.083, mean-F1 0.274）超 champion**；naive_excess(不校正)=0.423、drift_synthEM=0.366。**π̂/π：naive 10.21 → drift_excess 1.64**（IForest 0.87 / LOF 1.40 / OCSVM 2.83）。逐检测器 drift_excess ORR：IForest 0.776、LOF **0.524**(q99 仅 0.227)、OCSVM 0.754。
- **回收率**：champion→ceiling 差回收 **28%**；v1→内部上界 差回收 **48%**。
- **两条标尺**：(A) 距内部上界 0.934 仍差 0.21（未全达）；(B) **π̂/π 由 ~10 收向 1（=1.64）**；且 **per-cell「π̂ 准确度提升 vs ORR 提升」相关系数 +0.75** → ORR 改善确由 π̂ 改善驱动，非碰巧。
- **漂移建模诊断**：校正后 `P(u>0.5|正常)` 由 0.76–0.95 拉回 ≈0.485（≈0.5），异常 u_corr median 仍高(0.78–0.97) → 漂移被吸收且信号保留。median b：IForest 1.38 / LOF 7.08 / OCSVM 2.12（确有缩放漂移）。
- **结论**：(a) **瓶颈被实质攻克**——一个零标签方法首次**超过 deployable champion** 且把 π̂/π 从 ~10 收向 1，ORR 改善被 π̂ 改善解释。(b) **还差**：未达内部上界 0.934，残差来自 ①仿射只吸收平移/缩放，重尾/非仿射漂移有残留；②极低 π(machine-2-3 1.14%)/弱检测器(LOF) 上 π̂ 仍偏（识别困难）。(c) 下一可攻点：非仿射漂移校正 / 对 π̂ 残差更鲁棒的 θ；CARLA 深度线（看深度表示漂移是否更小→π̂ 更准）；UCR/SWAN 验 π 极端（DATA-BLOCKED）。
- **ASSUMPTIONS/自主决策**：①漂移=全局仿射(a,b)，由 S_test 低分位无监督估（结构先验非标签）；②π̂ 主用超额密度积分（不碰合成先验，避 sim-to-real），drift_synthEM 仅作对照（果然被 sim-to-real 拖低估）；③低分位"≈正常"假设在 π≤~30% 成立，SWAN(32.6%) 需复核 p_hi（记 DATA_REQUEST）；④5 轮原型属探索非 bug 修复，每步有 y_test 诊断佐证、未硬调。
- **隔离**：m3 全部标定函数（estimate_affine_drift/pi_excess_density/pi_synth_em/calibrate）签名禁 y_test，selfcheck 三连断言通过。**真实标签零进入选 θ/估漂移/估 π。**
- **关联**：experiments/m3_drift_robust_pi/{PLAN.md,m3_results_table.md,drift_analysis.md,DATA_REQUEST.md}、复用 m1 oracle_gap、m2 synth + oracle_pi_testq。

### 2026-06-17 — 里程碑④ 阶段A+B（本地部分；CARLA 三问待服务器分数）

- **新硬约束**：本地零训练——CARLA/GenIAS/任何 GPU/长时一律上服务器；本地只对回传分数做取阈值/估π/分析 + 备服务器脚本。
- **做了什么（本地，无需服务器）**：
  - 写 `experiments/m4_carla_agnostic/PLAN.md`：锁口径核对、三问、对照、服务器清单。
  - **★口径核对（红线②）：通过**。CARLA dump 产出 `S_test=1−probs[:,maj]`(=pr_evaluate 原样)、`y_test`=窗口标签、`S_normal=1−train_probs[:,maj]`，**逐窗口 i↔i 1:1、1−probs 未 z-norm**。与 m1–m3 唯一差异=粒度(窗口 vs 点)，**不破坏 ORR 同基准比**（ORR 是检测器内相对回收率，两条标尺各自在 CARLA 自身分数重算）；仅 F1/π 绝对值不跨粒度比，**比 ORR 与 π̂/π 比值**。→ 不触红线②，继续。
  - `run_carla.py`：把 m3 `calibrate` 封装成**任意检测器**入口；**自测通过——逐位复现 m3 drift_excess/synthEM/naive 的 ORR 与 π̂（IForest/OCSVM machine-2-3、LOF machine-1-1 全 OK）**，证明封装无失真、回传即跑。隔离三连断言通过。
  - `m4_analysis.py`：出经典锚点表（CARLA 要对照：经典合计 drift_excess median-ORR=0.721、π̂/π=1.64、champion=0.637、内部上界=0.934、median b=2.10）+ CARLA 待回传 stub；三问报告代码路径已用 pseudo-CARLA 自测跑通。
  - 扩展 `server_tasks/carla_dump/dump_carla_synth_scores.py`（dump 真 GenIAS 合成经 CARLA 打分的 S_syn，供 synth-prior 翻身测）+ 更新 `RUN_ON_SERVER.md`（加 3b synth 步 + 改本地消费走 m4 run_carla/m4_analysis）。
- **⏸ 待服务器执行**：①`dump_carla_scores.py`（machine-2-3 先行，再扩 2–3 实体；genias/stock）→ S_normal/S_test/y_test（问 i/ii）；②`dump_carla_synth_scores.py` → S_syn（问 iii，**本地未验证，服务器 verify**）；scp 回 `artifacts/carla/<entity>/`，本地复制到 `m4/scores/CARLA_genias/<entity>/` 后 `run_carla.py`+`m4_analysis.py` 一键出三问报告。
- **ASSUMPTIONS/自主决策**：①CARLA 用窗口级口径（pr_evaluate 原生），ORR 跨粒度可比（已论证非红线②）；②S_syn 服务器脚本载分类 ckpt+GenIAS 生成+直接打分（最小重构 CARLA），本地不可验、标注 server-verify，失配则 (iii) 延后不阻 (i)(ii)；③CARLA 无天然 held-out 折，S_syn 从 train 窗口生成（与 eval_table2 一致），泄漏经 m2 验≈0；④本地零训练，经典分数直接复用 m1–m3。
- **关联**：experiments/m4_carla_agnostic/{PLAN.md,run_carla.py,m4_analysis.py,m4_results_table.md}、server_tasks/carla_dump/{dump_carla_scores,dump_carla_synth_scores,sct_carla_score_hook,RUN_ON_SERVER}.*、复用 m3 drift_robust_pi。

### 2026-06-22 — 方向复述（写导师汇报前的对齐）+ 进展报告

- **方向复述（确认与文件一致后再动手）**：SCT = 用 GenIAS 风格的合成异常，在**零真实标签**下自动标定 TSAD 检测器的判定阈值 θ，替掉"偷看测试标签"的 Best-F1 预言机，并做成**检测器无关**的即插即用模块。当前事实状态：里程碑① oracle-gap 表给出 GO（可部署固定规则 median-ORR 远低于偷看 π 的 ceiling≈0.94，gap 大）；里程碑② 用**控制实验**证明阈值机制近最优（已知真 π 时 θ=Q₍₁₋π₎(S_test) median-ORR=0.934≈ceiling 0.940），并把唯一瓶颈精确锁定为"漂移下无标签估 π 高估≈5×"；里程碑③ 用零标签仿射去漂移 + 超额密度估 π̂，**首次让一个零标签方法 drift_excess median-ORR=0.721 越过 deployable champion 0.637**，π̂/π 从 10.21 收到 1.64，且 per-cell「π̂ 准↔ORR 升」相关 +0.75（改善可归因）；里程碑④ 正把方法迁到 CARLA 深度线（本地脚手架就绪，三问待服务器分数）。上述数字逐条来自 m1–m4 结果表与 docs，与基准事实一致。
- **做了什么（本地纯文档）**：通读 docs/* + m1–m4 全部结果表/报告 + journal + genias-overview + DATA_REQUEST + 复现项目 table3 baseline 表；写 `SCT汇报_20260622.md`（导师汇报，1–2 页叙事 + 汇总表 + 5 分钟口头提纲），所有数字引自文件，找不到的标「待补」。
- **下一步**：顺手给服务器 dump 脚本加 GPU 自动选卡（pick_gpu.sh + RUN_ON_SERVER 说明）；继续本地可做项（SMAP baseline 本地准备、m4 本地侧就绪）。
- **关联**：[../SCT汇报_20260622.md](../SCT汇报_20260622.md)、experiments/m1–m4、复现项目 outputs/table3_repro/results.md。

- **GPU 自动选卡（已完成，本地零训练，仅改脚本）**：新增 `server_tasks/carla_dump/pick_gpu.py`（在 import torch 前按 `nvidia-smi --query-gpu=index,memory.free,utilization.gpu` 选剩余显存最多→并列利用率最低→并列 index 最小的卡，export `CUDA_VISIBLE_DEVICES`，自动避开被占用的卡如曾被挤的 GPU7）+ `pick_gpu.sh`（同策略 shell 版，供 `.复现项目` train_stage4.py 等不能改的脚本 `export CUDA_VISIBLE_DEVICES=$(bash pick_gpu.sh)`）。两个 dump 脚本（dump_carla_scores.py / dump_carla_synth_scores.py）已在 import torch 前接入 `auto_select_gpu(args.gpu)` 并加 `--gpu N` 手动覆盖；已设 CUDA_VISIBLE_DEVICES 则尊重不覆盖。RUN_ON_SERVER.md 加 §1.5 说明。**自测**：py_compile 三脚本通过、`--gpu` 入两个 argparse、pick_freest 并列取舍正确、CLI 仅向 stdout 打 index（诊断走 stderr，`$(python pick_gpu.py)` 可直接用）。用户以后照常跑命令即自动选卡。
- **本地数据核查（确认 DATA-BLOCKED 仍成立）**：`code/KDD2023-DCdetector/dataset/` 仅 SMD；`.复现项目/outputs/table2_repro/{SMAP,UCR,SWAN}` 是 table2 的**逐实体 ARP/EDI 结果**（非 raw train/test/test_label），不可直接喂 m1–m3 经典管线；全盘无 SMAP/UCR/SWAN raw npy。⇒ UCR/SWAN/SMAP 经典线与 SMAP baseline 仍需先拿到 raw 数据（本地下载或服务器），m4 本地侧已就绪、待 CARLA 分数。本地无进一步可做的数据准备，未触红线、未去服务器。

### 2026-06-23 — 任务0：CARLA 复现 vs 官方代码核验（结论 A，纯本地）

- **做了什么**：解压官方 `CARLA-main.zip`(github.com/zamanzadeh/CARLA, main) → `references-genias/CARLA-official/`(gitignore)；对比"复现 CARLA(本地+服务器) vs 官方"。产物 `references-genias/carla_code_audit.md`。
- **关键发现**：
  - 复现 CARLA 是官方仓库的 **git submodule，pin=600d4f2a**（remote=官方）。
  - **本地** `.复现项目/third_party/CARLA` 干净；CR/空白归一化全树 diff（所有 .py/.yml）**真实差异=0 → 与官方逐字节一致**。
  - **服务器** 同 pin 但有 4 个改动文件——`mypath.py`(数据路径加 env-var 回退)、`collate.py`(torch._six→(str,bytes))、`common_config.py`(torchvision 缺失→纯py _LocalCompose, ts 路径行为等价)、`carla_classification.py`(单卡 DataParallel 守卫)——**全是 torch2.5/py3.13/单卡/路径 兼容垫片，非逻辑/损失/注入/模型改动**。
  - **pretext 全链路(carla_pretext/losses/SMD.py/custom_dataset/augment/models)+ pr_evaluate 本地&服务器均零改动==官方**。loss=0 发生在未改动的官方 pretext 上。
- **六类结论**：1 losses、2 注入(SMD/custom_dataset)、3 models、4 pretext循环、5 configs(smd)、6 pr_evaluate —— **全部 == 官方、零真实差异**。**无红线②**（pr_evaluate 忠实）。
- **总结论 = A（复现==官方）**：坍塌**不是复现 bug**，是 **GenIAS 注入合成异常对 CARLA 对比 margin 太易 → loss=0 → 表示坍塌** 的 GenIAS×官方CARLA 交互（+ 官方 CARLA 在 SMD 本就弱判别，effective_rank≈1.1）。**无 B 类可修点**。
- **R5 更新**：从"此 repro 普遍坍塌"→"**官方 CARLA 在 SMD 上固有弱/坍塌，已逐项核验复现忠实**；CARLA/SMD 深度线坍塌系固有现象、非复现缺陷，可放心不在 SMD 深耕 CARLA"。深度线若要 → 换官方 CARLA 本就 work 的数据集(MSL/SMAP 论文域)或换深度检测器，而非修代码。
- **本地↔服务器差异提醒**：服务器 CARLA 带 4 个兼容垫片、本地干净；行为等价但非逐字节同。已在 audit 记明。
- **下一步建议**：detector-agnostic 主证据已由 m1–m3 三经典检测器立住；CARLA/SMD 标 R5 固有受阻。把力气转向价值更高的 **UCR/SWAN π 极端验证**（强化主线抗漂移 π 结论）——但 raw 数据仍 DATA-BLOCKED（服务器 data/raw/ 有 UCR/SWAN，但格式非经典管线直读，需 loader 适配；见 DATA_REQUEST）。待用户定方向。
- **关联**：references-genias/carla_code_audit.md、CARLA-official/(gitignore)、m4/PLAN.md、risks-and-milestones R5。

### 2026-06-23 — 方向锚定 + 转里程碑⑤（UCR/SWAN π 极端）

- **SCT 一句话**：用**零真实标签**自动标定异常检测阈值 θ，替掉偷看测试答案的 Best-F1 预言机。
- **已验证**：阈值机制近最优（已知真 π 时 median-ORR≈0.934=内部上界）；瓶颈=train/test 漂移下无标签估 π 高估≈5×；里程碑③ 零标签**仿射去漂移→drift_excess median-ORR=0.721 首越 deployable champion(0.637)**，π̂/π 10.21→1.64，per-cell「π̂准↔ORR升」相关 +0.75（增益可归因）。
- **detector-agnostic**：已由 m1–m3 三种结构迥异经典检测器（IForest 树 / LOF 密度 / OCSVM 边界）立住。
- **CARLA/SMD 深度线 = R5 固有受阻**（任务0 核验：复现逐字节忠实官方、坍塌固有非 bug、pr_evaluate 一致无红线②）。
- **当前转向**：里程碑⑤ = 把 m1–m3 整套（oracle-gap 基线 + drift_excess）搬到 **π 两端极端** UCR(0.6%)/SWAN(32.6%)，验抗漂移 π 估计的 π-普适性。**SWAN 高 π 是压力测试**：m3「低分位≈全正常」假设会被戳破，需替代去漂移基线（见 m5/PLAN.md）。

### 2026-06-23 — 里程碑⑤ UCR/SWAN π 极端（本地经典底座，零标签）

- **做了什么**：写 m5/PLAN.md + dump_scores_pi.py(DCdetector npy loader, m1 同口径) + run_m5.py(复用 oracle_gap θ法 + m3 calibrate)。UCR(20实体 UTS, π med 0.67%) + SWAN(1实体 38d, π 32.6%) 本地 CPU dump+评估。m3 calibrate 加向后兼容 drift_p_lo/p_hi（默认不变，m1–m4 结果不动）。隔离断言通过。
- **关键数字（AUROC≥0.7, median-ORR / π̂/π）**：
  - **known-π 内部上界 π-普适 ✓**：SWAN 0.953 / SMD 0.934 → 「估π→θ=Q₍₁₋π₎(S_test)」机制高π端不退化。
  - **SWAN(32.6%)**：champion 0.479；**naive_excess 0.610(π̂/π0.34) 反超 champion**；**drift_excess(默认窗) 跌到 0.160(π̂/π0.05)——高π下去漂移有害**（"整体偏高"来自异常质量非协变量漂移，仿射去校正抹平异常超额，校正后正常 median-u 0.5→0.35）；drift_narrow(深窄窗) 0.368 部分回收但仍逊 naive。
  - **SMD(参照)**：drift_excess 0.721 > naive 0.423 > champion 0.637 →低-中π 去漂移必要有效。
  - **UCR(0.67%)**：点级 classic 检测器对其上下文/子序列异常**失明**（仅 4/60 AUROC≥0.7，连 known-π 都退化为 0=最高分点非异常）→ 极低π端**不可用此检测器类定论**（R3 检测器-异常类型不匹配，非方法问题）。
- **结论**：(a) **框架(估π→阈值)π-普适**（known-π 两端≈0.93–0.95）；(b) **π̂ 估计器非单一配置 π-普适**——SMD 要去漂移、SWAN 要不去漂移，**没有固定设置两端全赢**，但**每端都存在一个零标签配置超 champion**（SMD drift 0.72、SWAN naive 0.61）→ 差一个 **π-自适应去漂移强度** 的粘合；(c) 极低π(UCR)需窗口/时序检测器。
- **下一步**：①实现无标签 π-自适应去漂移强度（低π全去/高π不去），让单一方法跨 SMD+SWAN 都超 champion；②UCR 低端换时序检测器。主线 detector-agnostic(经典三检测器) 不变；CARLA/SMD 仍 R5 搁置。
- **ASSUMPTIONS/自主决策**：①UCR/SWAN 用点级 classic 同 m1 口径（UCR 因此对上下文异常失明，已诚实标注）；②SWAN 守卫两遍自适应 p_hi 因 naive π̂₀ 低估而未触发深窄回退→暴露"高π 该少去漂移"的更本质结论；③drift_synthEM 在 UCR/SWAN 标 N/A（无 GenIAS 合成，不阻塞主线）。
- **关联**：experiments/m5_pi_extremes/{PLAN.md,m5_results_table.md,pi_extremes_report.md}、复用 m1 oracle_gap + m3 calibrate。

### 2026-06-23 — 里程碑6 零标签 π-自适应去漂移（SMD✓ / SWAN✗，未双超）

- **做了什么**：experiments/m6_adaptive_drift/（PLAN + adaptive_drift.py：λ-缩放去漂移 a_λ=λa,b_λ=1+λ(b−1) + 留出分位带[0.45,0.6]交叉验证选 λ + 隔离断言）。在 SMD(28×3)+SWAN(1×3) 评估。复用 m1–m3/m5 管线。
- **关键数字（AUROC≥0.7 median-ORR）**：SMD champion 0.637 / adaptive 0.675(λ*=1.00) → ✓超；SWAN champion 0.479 / adaptive 0.130(λ*=0.95) → ✗（naive 0.610 才是 SWAN 赢家）。known-π 两端 0.934/0.953。
- **根因诊断**：去漂移的尺度压缩 b 在高π 把异常压回 train 量程 → 超额密度 π̂ 崩(0.05×)；留出带[0.45,0.6]属正常区、全去也对齐 → 选择器看不到"上尾被过压"→误选 λ≈1。**"上尾是漂移正常还是异常"从无标签低分位根本不可辨**（low-π-drift 与 high-π-anomaly 同形）。变体测试：full 仅 SMD 赢、naive/shift-only 仅 SWAN 赢——无单一固定配置双超。
- **结论**：未达成"单一 adaptive 双超 champion"。λ 机制本身可用（SMD 自动选对方向），但高π 端的无标签 π̂/区分仍是公开难点；阈值机制(known-π 0.93–0.95)无问题。
- **ASSUMPTIONS/自主决策**：①改用留出分位带 CV 选 λ（而非用户初拟的"λ 由 π̂ 直接定"——naive-π̂₀ 方向反了，已在 PLAN 说明）；②高π 需异常位置先验（合成生成器）才能区分上尾——接回生成器/深度线（CARLA R5 搁置→可换 work 数据集/检测器）；③诚实报告负结果（2 次主要尝试：CV-λ + shift/scale 变体均不双超），未硬凑。
- **推荐下一步**：高π 区分需合成先验锚定上尾；或换不依赖低分位仿射的 π 估计原理。λ 机制留作低-中π 自适应组件。
- **关联**：experiments/m6_adaptive_drift/{PLAN.md,adaptive_drift.py,m6_results_table.md,report.md}。

### 2026-06-23 — 里程碑7 收尾固化叙事（全本地写作，无实验）

- **做了什么**：抽各里程碑结果文件权威数字做一致性核对（里程碑6 逐位复现 1/2/3/5，**零不一致**）；产出 docs/narrative.md(论文骨架)、docs/master_results_table.md(全文唯一权威表)、docs/openproblem_highpi_plan.md(高π方案,⏸待服务器)；更新 SCT汇报_最新.md + risks-and-milestones 看板(1–6完成/7进行/高π open/CARLA R5)。
- **权威数字（AUROC≥0.7 median-ORR）**：SMD champion 0.637 / known-π 0.934 / naive 0.423(π̂/π10.2) / drift 0.721(1.64) / adaptive 0.675(λ*1.0)；SWAN champion 0.479 / known-π 0.953 / naive 0.610(0.34) / drift 0.160(0.05) / adaptive 0.130(λ*0.95)；UCR 4/60 退化(附注)。
- **一致性**：各里程碑表数字跨文件交叉核对一致，无需裁决。
- **⏸ 待服务器：高π攻坚**（docs/openproblem_highpi_plan.md）——合成先验锚上尾，需训生成器，换 MSL/SMAP 或 TranAD/USAD（CARLA/SMD R5 搁置），用 pick_gpu/run_with_retry。本轮只备不跑。
- **ASSUMPTIONS**：①叙事只固化已验证结论、高π/UCR/CARLA 诚实标 open/受限/搁置，不夸大；②master 表为全文唯一权威口径(AUROC≥0.7 median-ORR)，后续以它为准。
- **关联**：docs/{narrative,master_results_table,openproblem_highpi_plan,risks-and-milestones}.md、SCT汇报_最新.md。

### 2026-06-23 — 里程碑8 固化核心论证+相关工作+可复现性（全本地写作/脚本，无实验）

- **步骤1** docs/core_argument.md：逻辑链 + 三决定性诊断各挂数字（①known-π 0.93–0.95 排除"框架不行"；②per-cell corr +0.75 排除"碰巧/过拟合"；③SWAN known-π 0.953 但 π̂ 崩 排除"调参不足"=信息论不可辨）+ "非刷 SOTA"一句话。
- **步骤2** docs/related_work.md + reading-list 新增 MPE/PU+conformal 段 + narrative §9：三条线（取阈值/评估争议；★PU/MPE/class-prior；conformal）。**新意一句话=漂移下的 MPE**（经典 MPE 假 train==test，TSAD 漂移使锚失真，SCT 零标签去漂移修正；高π不可辨对应 MPE irreducibility 难例）。文献引 paper/ 现有 PDF。
- **步骤3** scripts/run_all.sh（一键重跑里程碑1–6 经典线，本地 CPU，固化 seed42/口径，支持 --dry-run，已 bash -n + dry-run 验过）+ REPRODUCE.md（环境/数据路径/预期产出数字对齐 master 表）。深度线(CARLA/高π)标服务器可选、不入一键。
- **一致性**：所有数字溯源 master_results_table.md；无改方法/改数字。
- **ASSUMPTIONS**：①MPE/PU 部分 arXiv 链接标"待补"（未联网逐一核），按 paper/ 文件名引；②run_all 未实际重跑（冗余+~30min；仅固化脚本，dry-run 验流程）；③SCT汇报_最新.md、paper/*.pdf 仍 gitignore（本地）。
- **⏸ 待服务器：高π攻坚** 维持不变（docs/openproblem_highpi_plan.md）。
- **关联**：docs/{core_argument,related_work,narrative,master_results_table}.md、literature/reading-list.md、scripts/run_all.sh、REPRODUCE.md。

### 2026-06-23 — 收尾：abstract+limitation + 决策清单 →「本地素材完备」里程碑达成（停）

- **任务1**：git untrack 全部 *.png（SCT汇报图 + m2 analysis 两图，留本地）+ .gitignore 加 *.png；仓库无二进制。
- **任务2**：docs/abstract.md（中英双版 ≤230 词，问题/claim/机制近最优/低中π可归因/高π open/detector-agnostic）；docs/limitations.md（5 条诚实边界，各配"为何不损主结论"）。数字溯源 master 表。
- **任务3**：docs/DECISIONS_FOR_ADVISOR.md（D1 投稿定位 / D2 高π攻坚 / D3 深度检测器扩展(性价比最高) / D4 UCR时序检测器 / D5 PA口径·算力·开源），每条 [选项·建议·成本·录用影响]。
- **状态冻结**：本地素材完备（narrative/core_argument/related_work/abstract/limitations/master表/REPRODUCE/run_all）。**本地无显著加分项；后续=决策驱动（D2/D3 需服务器）。停下等导师决策，不再自动打磨/开新本地任务。**
- **⏸ 待服务器：高π攻坚（D2）/ 深度检测器扩展（D3）** —— 均需机时与底座决策。
- **关联**：docs/{abstract,limitations,DECISIONS_FOR_ADVISOR}.md。
