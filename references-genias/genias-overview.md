# genias-overview：GenIAS+CARLA 复现项目探查要点

> **只读探查（2026-06-16）。本工作区绝不修改 GenIAS / 复现项目任何文件。** 所有 `file:line` 均为探查时所见，实现里程碑 ① 前应再核对一次（文件可能演进）。

## 0. 路径与免责

| 项 | 值 |
|---|---|
| GenIAS 复现源码（本 idea 的引用对象） | `D:\科研\华为2012团队\其他传感器数据合成\code\.复现项目`（内部名 `genias-repro`） |
| 与本工作区关系 | 同级（都在 `...\code\` 下） |
| **GenIAS 官方代码** | **无官方发布**；`.复现项目` 是按论文从零复现（README "Known deviations" #1 明确记录） |
| 易混淆项 | 同级还有 `GenIAS++\rl_branch`（RL 扩展，**与本 idea 无关**）；以及 `KDD2023-DCdetector` / `OmniAnomaly` 等其它复现，均非本 idea 引用对象 |
| CARLA 子模块 | `.复现项目\third_party\CARLA`（git submodule，pin `600d4f2a`，2025-03-18，MIT）。指**对比表示学习检测器**，**不是**自动驾驶模拟器 |

## 1. 目录结构（复现项目）

```
.复现项目/
├── src/
│   ├── genias/                 # GenIAS 生成器实现（TCN-VAE + 扰动 + patching）
│   │   ├── model.py            # GenIAS / Encoder / Decoder；generate_anomaly()
│   │   ├── tcn.py  losses.py  patching.py  data.py  trainer.py
│   ├── carla_integration/      # 适配层（占位/集成）
│   └── baseline_backbone/      # Path3/C1 基线 + CARLA 集成 hook
│       ├── adapter.py          # AnomalyGenerator Protocol + GenIASAdapter / SubAnomalyAdapter
│       ├── carla_genias_hook.py# monkey-patch 把 GenIAS 注入 CARLA + 捕获 best_threshold
│       ├── model.py trainer.py losses.py data.py
├── third_party/CARLA/          # CARLA 检测器（pretext + classification 两阶段）
├── configs/                    # smap.yaml / msl.yaml / smd.yaml / path3_c1.yaml ...
├── scripts/                    # 训练/评估/编排脚本（见 §5）
├── outputs/                    # 训练产物、stageN 结果、table3_repro（已有 oracle-gap 雏形）
└── data/                       # 数据（gitignored；见 data/README.md）
```

## 2. ★异常分数怎么拿（SCT 要 threshold 的接口）

这是 SCT 的核心输入。两条路径，**都产出"越大越异常"的分数**：

### 路径 A：CARLA 集成路径（主）
- `third_party/CARLA/utils/evaluate_utils.py:get_predictions()`（**L37**）→ 逐窗口 softmax 概率 `probabilities`，形状 `(N, num_classes)`，外加 `targets`。
- `third_party/CARLA/utils/evaluate_utils.py:pr_evaluate()`（**L171**）：
  - **异常分数** `scores = 1 - np.array(probs)[:, majority_label]`（**L182**），形状 `(N,)`，即 `P(anomaly | window)`。
  - **★Best-F1 oracle 就在这里**：`precision_recall_curve(labels, scores)`（**L186**）→ argmax-F1 → `best_threshold = thresholds[best_f1_index]`（**L201**）。**用到了测试标签**——SCT 要替换的正是这一步。

### 路径 B：本地 Path3/C1 baseline
- `src/baseline_backbone/model.py:Conv1DAnomalyClassifier.forward()`（**L58**）→ `(B,1)` logits；调用方 `sigmoid` → 逐窗口异常概率。
- `src/baseline_backbone/trainer.py`：`train_baseline()`（**L66**）；逐窗口分数 `sigmoid(backbone(x))`（**L185**）累积进 `all_scores`（L180–188）；`_best_f1_threshold()`（**L39**）在分数上扫 best-F1。

### best_threshold 捕获接口（已有）
- `src/baseline_backbone/carla_genias_hook.py`：`patched_pr_evaluate()`（**L88**）镜像 CARLA 逻辑、把 `best_threshold` 存到全局（**L111**）；`get_last_best_threshold()`（**L30**）取回。SCT 评估时可借此拿到"预言机 θ"作为 ORR 分母。

> **⚠️ 两个现实，里程碑 ① 必须处理**：
> 1. **逐窗口非逐点**：每个长度 200 的滑窗一个分数。要逐点需聚合重叠窗口（avg/max），代码里**没有现成的 window→timestep 重建**。stride：SMAP/MSL=1、SMD=5、Yahoo=1。
> 2. **分数默认不落盘**：只在内存（`all_scores` / `get_predictions` 返回值）。需自加 dump 到 `.npy`。

## 3. CARLA 逐点/逐窗口分数与 pipeline

- 两阶段：**pretext**（对比学习，`third_party/CARLA/carla_pretext.py`）→ **classification**（自监督聚类多头，`carla_classification.py`）。
- 模型：`third_party/CARLA/models/models.py` 的 `ContrastiveModel`（pretext）/ `ClusteringModel`（分类，多头 logits）。
- 窗口构造：`third_party/CARLA/data/SMD.py:convert_to_windows()`（**L69**，window=200/stride=5）、`data/MSL.py`（window=200/stride=1）、`data/Yahoo.py`（window=250/stride=1）。
- 评估聚合：`third_party/CARLA/metrics/metrics.py:combine_all_evaluation_scores()`（**L13**）汇总 PA-F1 / Affiliation / VUS 等——**当前在窗口级别**评估。

## 4. ★GenIAS 生成器怎么调（SCT 的标定源接口）

- 核心：`src/genias/model.py:GenIAS.generate_anomaly(x, tau=0.2)`（**L210**）。输入正常窗口 `(T,D)` 或 `(B,T,D)`，流程 **encode → 潜空间扰动（`z_tilde = mu + psi·sigma·eps`）→ decode → deviation_based_patch**，输出**同形状**的合成异常窗口。
- patching：`src/genias/patching.py:deviation_based_patch()`（**L20**），逐 (batch,dim) 若 RMSE 偏差 > `tau·(max-min)` 则替换为 `x_tilde`。
- 适配/封装：`src/baseline_backbone/adapter.py`
  - `AnomalyGenerator` Protocol（**L23**）：统一契约 `__call__(window)->window` + `.to(device)`，可互换 GenIAS / SubAnomaly。
  - `GenIASAdapter`（**L48**）：`__call__`（L64）转调 `generate_anomaly`；`from_checkpoint(ckpt, input_dim)`（**L78**）载入 Stage-4 ckpt（`model_state_dict`+`config`）。
  - `SubAnomalyAdapter`（**L160**）：包装 CARLA 规则式 `SubAnomaly`（真实性旋钮"中"档）。
- 注入 CARLA：`src/baseline_backbone/carla_genias_hook.py:apply_carla_genias_patch()`（**L37**）在 import 前 monkey-patch `utils.common_config.inject_sub_anomaly` → 返回 `GenIASAdapter`（替换 CARLA 的 SubAnomaly 槽）。
- 批量生成（供标定）：`scripts/eval_table2.py:gen_genias()`（**L326**）在 train 窗口上批量生成，返回 `(N,T,D)`。

### ARP 指标（真实性旋钮的度量）
- `scripts/eval_table2.py:arp()`（**L389**）：`ARP = 1/(1+mean_{v∈V_real}[min_{u∈V_gen}‖v-u‖₂])`（GenIAS 论文 Eq.24，embedding 空间）。**越高越真实**。`V_real` 来自**测试集异常窗口**，`V_gen` 来自 train 窗口过生成器。
- `scripts/eval_table2.py:edi_shared()`（**L424**）：EDI 多样性（Shannon 熵 / ln K，Eq.25+27）。
- SCT 用法：把 GenIAS / SubAnomaly / 高斯噪声的 ARP 当横轴，ORR 当纵轴，验证"标定源真实性 → 取阈值准确度"的因果。

### held-out 合成集（泄漏控制）
- **无显式 hold-out API**。`eval_table2.py` 靠 `seed`（`torch.manual_seed`）+ `stride_gen = max(1,(train_len-WINDOW)//n_gen)` 采样 train 窗口。
- 里程碑 ① 需显式切出"未参与检测器训练"的折并固定 seed（泄漏消融的前提，见 [../docs/experiment-plan.md](../docs/experiment-plan.md) (D)）。

## 5. 怎么训练 / 运行（关键入口）

| 目的 | 命令（在 `.复现项目` 下） |
|---|---|
| 训练 GenIAS 生成器（Stage 4，psi 解冻） | `python scripts/train_stage4.py --config configs/smap.yaml [--device cuda|cpu]` → `outputs/stage4_extended/<entity>/ckpt_final.pt` |
| CARLA 两阶段（手动） | `cd third_party/CARLA && python carla_pretext.py --config_env configs/env.yml --config_exp configs/pretext/carla_pretext_smd.yml --fname machine-2-3.txt` 然后 `python carla_classification.py ... carla_classification_smd.yml ...` |
| GenIAS+CARLA 端到端编排 | `python scripts/run_smd_genias_carla.py --genias-ckpt outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt --out-dir outputs/.../machine-2-3` → `summary.json`（含 best_f1 / best_threshold） |
| 评估 ARP/EDI | `python scripts/eval_table2.py --dataset SMAP --entity E-2 --genias-ckpt <ckpt>` |
| classic baseline（已建 oracle-gap 雏形） | `python scripts/eval_table3_classic.py`；产物见 `outputs/table3_repro/classic_results.md` |

Stage-4 ckpt 格式（`train_stage4.py` 保存）：`model_state_dict` + `config`(含 input_dim/latent_dim/hidden_channels/kernel_size/dropout/tau) + psi 快照/哈希。`GenIASAdapter.from_checkpoint` 据此重建。

## 6. 数据集位置与 train/test 划分

- 路径：`.复现项目\data\`（`raw/`、`processed/` 均 gitignored；见 `data/README.md`）。CARLA 各数据集 root 由 `third_party/CARLA/utils/mypath.py:db_root_dir()` 提供，支持 `{msl, smap, smd, power, yahoo, kpi, swat, wadi, gecco, swan, ucr}`。
- **划分约定**：除 **Yahoo** 外，所有数据集 **train = 无标签、按惯例视为全正常**；test 带标签。代码佐证：`MSL.py` 只在 test 造标签；`SMD.py` train 标签全零（L51）；`eval_table3_classic.py:20` 注释 "train treated as all-normal"。Yahoo train/test 都有标签（例外）。
- **9 个 benchmark（GenIAS 论文 Table 1）**：MSL(27e/55d/10.72%)、SMAP(55→54e/25d/13.13%)、SMD(28e/38d/4.16%)、SWaT(1e/51d/12.33%)、GECCO(1e/9d/1.1%)、SWAN(1e/38d/32.6%)、UCR(250e/1d/0.6%)、Yahoo-A1(67e/1d/1.76%)、KPI(29e/1d/1.87%)。AR% 跨 0.6%→32.6%。
- 获取：SMAP/MSL 走 Kaggle(`patrickfleith/...`)+telemanom CSV；SMD 来自 OmniAnomaly；Yahoo 需 Webscope 学术申请；SWAN/GECCO/UCR 来自 DCdetector Drive 包；KPI 来自 NetManAIOps。详见 `data/README.md`、`SERVER_DOWNLOAD.md`。

## 7. 复现底座的已知风险（影响里程碑 ①）

- **CARLA pretext 在 SMAP/E-2、P-1 内在塌缩**（表示 effective-rank≈1.4/5，分类 F1=NaN），且**与 torch 版本无关**（py3.10+torch1.13 复现同样塌缩）。复现项目已 **pivot 到 SMD**（machine-2-3 跑通，best_f1≈0.5895）。详见 `.复现项目/README.md` "CARLA integration — known issues" 与 `outputs/stage5_step0_retrospective.md`。
- **结论**：里程碑 ① 先在 SMD 上验证 SCT，SMAP 列为"已知不可复现"风险项（呼应 [../docs/risks-and-milestones.md](../docs/risks-and-milestones.md) R5）。

## 8. SCT 三接口 → 复现项目落点（速查）

| SCT 接口契约 | 落点 |
|---|---|
| 已训好的打分器 `score` | CARLA `get_predictions`→`1-probs[:,maj]`；或本地 `sigmoid(Conv1DAnomalyClassifier)` |
| 对正常/生成样本打分 | 同一 `score` 喂不同输入 |
| 异常生成器 `generate` | `GenIASAdapter`→`GenIAS.generate_anomaly`（可换 `SubAnomalyAdapter` / 噪声） |
| 要替换的"预言机 θ" | `evaluate_utils.py:pr_evaluate` 的 `precision_recall_curve`+argmax-F1（L186/L201）；经 `get_last_best_threshold()` 可取回作 ORR 分母 |
