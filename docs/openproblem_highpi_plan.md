# Open Problem：高π 无标签上尾归因 · 攻坚方案（⏸ 待服务器，本轮只备不跑）

## 问题（里程碑5/6 定位）
高π（SWAN 32.6%）时，test 整体偏高既可能是 train/test 漂移（正常上移，应去漂移）也可能是异常质量
（应保留），**从无标签低分位仿射信息不可辨**（low-π-drift 与 high-π-anomaly 同形）。后果：去漂移的尺度压缩把
异常压回 train 量程 → 超额密度 π̂ 崩（0.05×）；naive 又低估（0.34×）。known-π 满血(0.953) 证明只差 π̂。

## 思路（核心：用合成先验锚定上尾）
给"上尾=异常"一个**位置先验**：用合成生成器从留出正常造异常、经检测器打分得 S_syn，其分布锚定异常应在的分数区，
据此把 test 上尾的"漂移 vs 异常"分开 → 估 π̂ 不再被尺度压缩误导。这正是里程碑2 synth-prior 路线在高π 的再启用
（彼时被点级生成器 sim-to-real gap 拖垮，需更逼真生成器）。

## 为何需服务器（训练）
- 逼真合成生成器（GenIAS 类）+ 能对其打分的检测器都需 GPU 训练；本地零训练。
- **CARLA/SMD 已 R5 固有搁置**（复现核验忠实官方、坍塌固有）→ 不在 SMD 修 CARLA；
  改用**官方 CARLA 本就 work 的数据集（MSL/SMAP 论文域）**或**换深度检测器（TranAD/USAD 重建型）**训生成器+检测器。

## 所需服务器步骤（脚本占位，待实现）
1. 选数据集/检测器（MSL/SMAP + CARLA，或 SMD + TranAD/USAD）；备 `server_tasks/highpi_synth/` 脚本（占位）。
2. 训生成器 + 检测器 → dump S_normal/S_test/y_test/**S_syn**（同 m1 口径：逐窗 i↔i、原始分数不 z-norm）。
3. 自动选卡 + 抗挤：`export CUDA_VISIBLE_DEVICES=$(bash server_tasks/carla_dump/pick_gpu.sh)`；
   或 `bash server_tasks/carla_dump/run_with_retry.sh --retries 2 --log <log> -- <训练/ dump 命令>`。
4. 产物 scp 回 `artifacts/highpi/<...>/`（gitignore，手动同步）；本地用 m2 synth-prior + m6 λ 机制消费验证。
5. RUN_ON_SERVER.md（待写）标注每步命令/产物路径/回传。

## 验收
高π 数据集上：synth-prior 锚定后 π̂/π → 1、drift/adaptive median-ORR 超 champion；与 SMD 合成单一方法双超。

## 状态
**⏸ 待服务器：高π攻坚**。本地只备方案，不实现、不训练、不阻塞里程碑7 收尾。
