# Self-Calibrating Threshold (SCT) — 调研工作区

> **一句话 pitch**：用 GenIAS 生成的合成异常，在**完全不接触真实标签**的前提下，为任意 TSAD（time-series anomaly detection）检测器自动确定判定阈值 θ，从而去掉 **Best-F1** 这个"偷看测试标签"的预言机（oracle）依赖——并把它做成**检测器无关（detector-agnostic）的即插即用自标定模块**，而不是 GenIAS 的局部补丁。

## 目标

TSAD 检测器输出的是连续异常分数 `s`，必须先取一个阈值 θ 才能把分数变成"是否异常"的判定；F1 类指标都依赖这个判定。学界普遍用 **Best-F1**：在测试集上扫 θ、用真实标签挑出 F1 最高的那条。这等于在部署时拿不到的标签上做选择，是一个**系统性高估的预言机上界**，且被领域明确诟病（Wu & Keogh）。

本项目要做的是：

1. **去掉预言机依赖**：用"已知正常分数 + 合成异常先验 + 测试集无标签混合"三样信息估计 θ，全程不碰真实标签。
2. **检测器无关**：阈值模块只依赖三个接口（已训好的打分器、能对正常/生成样本打分、一个异常生成器），可套 CARLA / TranAD / USAD / 重建型 VAE。
3. **诚实评估**：用自定义"预言机回收率（Oracle Recovery Rate, ORR = 你的 F1 ÷ Best-F1）"作主指标，并用阈值无关指标（AUROC / AUPR / PATE）作"不变量"证明增益只来自取阈值这一步。

详细动机与 claim 见 [docs/idea.md](docs/idea.md)；方法（v0→v1+伪代码）见 [docs/method.md](docs/method.md)。

## 与 GenIAS 的关系

- 本工作区与 GenIAS 复现项目**同级**：GenIAS 复现源码在 `D:\科研\华为2012团队\其他传感器数据合成\code\.复现项目`（仓库内部名 `genias-repro`）。
- **只读引用，绝不修改 GenIAS。** SCT 把 GenIAS 当作"标定源 / 异常生成器"，把 CARLA（或其它检测器）当作"打分器"。
- 注意：GenIAS **无官方代码发布**，`.复现项目` 是从论文逐条复现的实现；另有一个同级的 `GenIAS++/rl_branch`（RL 扩展），**与本 idea 无关**，不要混淆。
- 已探明的关键接口（异常分数怎么拿、生成器怎么调、数据集 split、ARP 指标）见 [references-genias/genias-overview.md](references-genias/genias-overview.md)。

## 目录结构

```
self-calibrating-threshold/
├── README.md                         # 本文件：pitch + 目标 + 目录 + 与 GenIAS 关系
├── docs/
│   ├── idea.md                       # 问题定义与 claim（定位）
│   ├── method.md                     # v0 朴素版 → v1 核心创新 + 伪代码
│   ├── experiment-plan.md            # 实验设计：数据集 / 对手 / 指标 / 消融
│   ├── related-work.md               # 相关工作梳理（配合 reading-list）
│   └── risks-and-milestones.md       # 风险与退路 + 6 个里程碑
├── literature/
│   └── reading-list.md               # 待读清单（含 arXiv / 官方链接）
├── notes/
│   └── journal.md                    # 按日期记的调研日志
└── references-genias/
    └── genias-overview.md            # GenIAS+CARLA 复现项目探查要点（路径 / 接口）
```

## 当前状态

**里程碑① 进行中**：已建 `experiments/m1_oracle_gap/`（PLAN + dump_scores + oracle_gap + make_table），在 SMD 经典检测器（IForest/LOF/OCSVM）上做 oracle-gap 表与 go/no-go。CARLA 深度检测器线作为**服务器任务**并行准备（见下「双机协作」）。进度详见 [notes/journal.md](notes/journal.md)。

## 双机协作约定（本地 CPU ↔ 服务器 GPU）

- **分工**：本地负责写代码/文档/轻量分析 + 经典检测器（IForest/LOF/OCSVM，CPU 几分钟）；**服务器**负责一切 GPU/长时深度训练与复现（CARLA、后续 TranAD/USAD/VAE）。**本地绝不跑深度训练。**
- **仓库**：`git@github.com:HywOob/self-calibrating-threshold.git`（SSH）。
- **走 git（push/pull）**：代码、脚本、配置、`RUN_ON_SERVER.md`、文档、小结果（`.json`/`.md`）。
- **手动同步（不进 git）**：大/二进制产物（深度模型 `.pt`/`.ckpt`、分数 `.npy`、日志）放 `artifacts/`（已 gitignore），用 `scp`/`rsync` 在两机间拷贝。本仓库**未启用 LFS**，故采用此方案，详见 [artifacts/README.md](artifacts/README.md)。
- **服务器任务流程**：本地写好「脚本 + `RUN_ON_SERVER.md`」→ commit/push → 服务器 pull、装环境、按文档跑、产物落 `artifacts/<task>/` → 本地 pull 代码 + 手动拉回产物 → 本地做取阈值/分析。待服务器执行的步骤在 journal 标注「⏸ 待服务器执行」。
- **服务器任务清单**：见 [server_tasks/](server_tasks/)（每个子目录含脚本 + `RUN_ON_SERVER.md`）。

> ⚠️ 红线：绝不修改 `.复现项目`（GenIAS 复现）；首次 push 远端 / 任何 force-push 前必须人工确认。

## 命名与缩写

- **SCT** = Self-Calibrating Threshold（本 idea / 本模块）。
- **θ** = 判定阈值；**π** = 测试集中真实异常比例（anomaly ratio）。
- **Best-F1 oracle** = 在测试标签上扫 θ 取最优 F1 的"预言机"做法（要去掉的对象）。
- **ORR** = Oracle Recovery Rate = SCT-F1 ÷ Best-F1（主指标）。
- **ARP** = GenIAS 论文里的 Anomaly Realism Proxy（合成异常真实性指标，复用为"生成器真实性旋钮"的度量）。
