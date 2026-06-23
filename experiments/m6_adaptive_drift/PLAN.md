# 里程碑6 — 零标签 π-自适应去漂移强度 · 步骤1（PLAN）

> 目标：单一零标签方法，自动决定去漂移强度 λ∈[0,1]（低π 全去 λ→1、高π 少去/不去 λ→0），
> 在 SMD 与 SWAN 上**都超各自 champion**（0.637 / 0.479），补里程碑5 结论(b)那"差一个粘合"。
> 复用 m1–m3/m5 对齐/F1/ORR/calibrate；隔离断言（标定/估λ/估π 禁 y_test）；红线①②③④⑤。本地零训练。

## λ-缩放去漂移（怎么按 λ 缩放）
仿射漂移 (a,b)（由低分位带估，里程碑3 法）**向恒等插值**：`a_λ=λ·a`，`b_λ=1+λ·(b−1)`；
`u_corr=F_train((S_test−a_λ)/b_λ)`。λ=0→恒等＝naive(不去漂移)；λ=1→full(里程碑3)。

## λ 怎么定（关键，零标签）
**不能直接用 π̂ 定 λ**：诊断显示 naive-π̂₀ 方向反了（SMD 因漂移 π̂₀≈0.3 偏大、SWAN π̂₀≈0.11 偏小），
按"π̂ 大→λ 小"会给 SMD 小λ、SWAN 大λ，全错。改用**留出分位带交叉验证**（更稳、仍零标签）：
- 在**拟合带** p∈[0.1,0.4] 估 (a,b)；在**留出带** p∈[0.45,0.60]（π<0.4 时仍属正常区）验证。
- 选 `λ* = argmin_λ  mean_{p∈留出带} |Q_p(去漂移后 test) − Q_p(S_normal)|`（按 S_normal 尺度归一）。
- 直觉：真漂移(SMD)→λ=1 同时对齐拟合带+留出带→选 λ≈1；无/非仿射漂移(SWAN)→λ=1 过校正使留出带错位→选 λ 小。
- π̂ = 超额密度(u_corr@λ*)，θ=Q₍₁₋π̂₎(S_test)。**全程只用 S_normal+S_test 无标签分布。**
> 适用 π<~0.4（留出带须 < 1−π）；SMD/SWAN 满足。π≥0.5 另需更深带，超本里程碑（附录注）。

## 对照与指标（SMD + SWAN 并排；UCR 附录标注，点级检测器失明）
行：champion(quantile_99) / known-π 内部上界 / naive_excess(λ=0) / drift_excess(λ=1 固定) / **adaptive(λ*)**。
列：median-ORR / worst / π̂/π / median λ*。AUROC≥0.7 子集。所有 θ 过 m1 f1_at_threshold 同管线。

## 成功判据
单一 adaptive 在 **SMD 与 SWAN 同时 > champion**；λ* 方向正确（SMD→≈1、SWAN→≈0）；π̂/π 不发散。

## 产物
`adaptive_drift.py`（λ 调度 + 自适应 calibrate + 隔离断言 + 评估）→ `m6_results_table.md` + `report.md` + journal。
