# 里程碑⑤ — UCR/SWAN π 极端普适性验证 · 阶段A 决策锁定（PLAN）

> 目标：把 m1–m3 整套（oracle-gap 基线 + **drift_excess**：仿射去漂移→超额密度估 π̂→θ=Q₍₁₋π̂₎(S_test)，
> **全零标签**）搬到 **π 两端极端**——UCR(π≈0.6%) 与 SWAN(π=32.6%)，回答：抗漂移 π 估计在两端是否仍成立、
> drift_excess 是否仍越 champion、π̂/π 是否仍收敛。复用 m1–m3 对齐/F1/ORR/calibrate，不破口径（公平性铁律）。
> 本地零训练：classic 检测器(OCSVM/IForest/LOF) 属 CPU 轻量、**本地跑**；无需 GPU/服务器。

## 1. 数据接入（loader）

- **数据**：服务器 `GenIAS/data/raw/{UCR,SWAN}`（DCdetector 格式 npy + `labeled_anomalies.csv`），已下载到本地
  `code/KDD2023-DCdetector/dataset/{UCR,SWAN}`（3.2M/13M，scp，~6s）。
- **UCR**：20 实体，UTS。`train/<chan>.npy (T,1)`、`test/<chan>.npy (T,1)`；标签由 `labeled_anomalies.csv` 的
  `anomaly_sequences`（[start,end] 区间）在 test 上展开。实测 π：min 0.0002 / **median 0.0067** / max 0.0304 → **π 下端**。
- **SWAN**：1 实体，MTS 38 维。`train/SWAN.npy (60000,38)`、`test/SWAN.npy (60000,38)`；标签同上。**π=0.3260 → π 上端**。
- **口径与 m1 完全一致**：逐点(window=1, i↔i 1:1)；特征按 train 统计 z-score；classic 检测器
  （OCSVM nu=0.5 / LOF k=20 novelty / IForest 100树 seed42）在**下采样 train(cap2万,seed42)** 拟合，
  对**全 train 打分→S_normal**、对 test 打分→S_test，**原始 decision 分数不逐分数 z-norm**（越大越异常）。
  → 复用 m2 `synth_scores.build_detector` 同款检测器配方；labels 解析复用 `anomaly_sequences` 逻辑（同 eval_table3_classic）。
- **产物**：`experiments/m5_pi_extremes/scores/<DET>/<entity>/{S_normal,S_test,y_test}.npy + meta.json`（格式同 m1，
  使 oracle_gap/m3 calibrate 直接消费）。
- DATA_REQUEST.md 更新：UCR/SWAN 已在服务器 `data/raw/`、已下载本地；给出 scp 命令。

## 2. ★SWAN 高 π 专项复核（最关键）

m3 仿射去漂移用 **S_test 低分位 p∈[0.1,0.5] 估 (a,b)**，前提=「低分位区≈全正常」。该前提成立条件：
**异常分数高 → 占据上尾 → 低分位区落在正常区**，即需 **p_hi < (1−π)**。

- **判据**：UCR π≈0.6% → 1−π≈0.994，p_hi=0.5 trivially 安全。**SWAN π=0.326 → 1−π=0.674 > p_hi=0.5（留 0.17 余量）→ 假设仍成立**（前提：SWAN 检测器把异常打到上尾，即 AUROC>0.5）。
- **正面方案（不等跑崩）**：
  1. **两遍自适应 p_hi**：第一遍用 naive 经验 CDF 的超额质量出粗 π̂₀；设 `p_hi = min(0.5, 0.7·(1−π̂₀))`，
     保证低分位窗口始终在正常区内（π̂₀ 高则自动收窄）。SWAN：0.7·0.674≈0.47→p_hi≈0.47（几乎不收窄，符合"仍成立"）。
  2. **深低位回退**：若 π̂₀≥0.45（p_hi=0.5 风险大）或仿射拟合残差异常，回退到**深正常窗口 p∈[0.05,0.30]**
     （即便 π=0.45，底 30% 仍属正常）做 (a,b)；仍不行则退 naive（不去漂移）并在报告标注。
  3. **前提失守的诚实出口**：若 SWAN 检测器把异常**没**打到上尾（AUROC<0.7=弱检测器，R3），则"异常=高分"前提本身
     不成立，去漂移/估 π 无从谈起 → 按弱检测器论、计入 AUROC≥0.7 子集筛除，不强行出数。
- 实现：m3 `calibrate` 增**向后兼容可选参** `drift_p_lo/drift_p_hi`（默认 0.1/0.5＝原行为，m1–m4 结果不变），
  m5 据 π̂₀ 传自适应值。**这是"只替换基线重标定"那一环，不动 F1/对齐/ORR。**

## 3. 对照与指标（与 m1–m3 完全一致，每数据集各自重算两条标尺）

行：`quantile_99`(champion) / `in-hindsight ceiling` / **已知-π 内部上界(标尺A)** / **`drift_excess`(主)** /
`drift_synthEM`(对照，需合成先验；UCR/SWAN 无 GenIAS 合成→暂以 m2 点级 subanomaly+noise 生成或标 N/A) /
`naive_excess`(消融)。指标：median-ORR / worst / **π̂-over-π**（标尺B）。ORR=方法F1÷该数据集自身 Best-F1。

> 注：drift_synthEM 依赖合成先验 S_syn。UCR/SWAN 无 GenIAS（CARLA/深度线已搁置）。本里程碑主测 **drift_excess
> （不依赖合成先验）**；synthEM 用点级 subanomaly+noise 生成器（m2 同款，本地）作对照，或标 N/A——不阻塞主结论。

## 4. 本地 vs 服务器

classic 检测器在 UCR(UTS, 小)/SWAN(1 实体) 上 **CPU 轻量 → 全程本地**，无 ⏸ 待服务器项。
（若将来要深度检测器线在 UCR/SWAN：那才上服务器，按 RUN_ON_SERVER + 自动选卡；本里程碑不涉及。）

## 5. 成功判据（自定，可调；每数据集各判）

- **drift_excess median-ORR > champion** 且明显向内部上界(标尺A)收敛；**π̂/π median 明显向 1 收**；ORR 改善可由 π̂ 改善解释。
- **UCR（低 π）**：验抗漂移 π 估计在极稀疏端不崩（excess-density 在 π≈0.6% 是否仍抓得到微弱超额）。
- **SWAN（高 π）**：验低分位假设不被戳破 + drift_excess 在稠密端仍成立（压力测试）。
- 若某端不成立：明确"还差在哪"（如 UCR 超额太微难估、SWAN 检测器弱/低分位混入），给替代方案效果，不含糊。

## 6. 隔离纪律（延续）

m5 所有标定/估漂移/估 π 函数禁 y_test 入参（复用 m3 calibrate 的隔离断言 + 契约测试）；漂移由 S_test 低分位**无监督**估；
y_test 仅事后 F1/ORR + 仅诊断核对 π̂/π、(a,b)。隔离三连断言覆盖 m5 入口。

## 7. 产物

`dump_scores_pi.py`(loader+检测器 dump)、`run_m5.py`(复用 oracle_gap θ法 + m3 calibrate，出表)、
`m5_results_table.md`(UCR/SWAN drift_excess vs champion vs 内部上界 vs π̂/π，并排 SMD)、`pi_extremes_report.md`(两端是否成立 + SWAN 高π假设结论)、journal。
