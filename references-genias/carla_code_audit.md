# CARLA 复现 vs 官方代码 核验（任务0）

> 目的：R5"CARLA 在 SMD 普遍坍塌"只有在"复现代码==官方"时才成立。若复现偏离官方，坍塌可能是复现
> bug、深度线可修。本审计逐项比对，给 A/B/C 结论。**纯本地代码核验，无 GPU/训练。**

## (a) 官方版本来源
- 官方源码：`CARLA-main.zip`（下载自 https://github.com/zamanzadeh/CARLA ，main 分支），解压到
  `references-genias/CARLA-official/`（已 gitignore，只读参照）。
- 复现的 CARLA：`.复现项目/third_party/CARLA` 是该官方仓库的 **git submodule，pin = `600d4f2af3e625e63e0204617f8b29d227ca2973`**（remote = 官方 zamanzadeh/CARLA）。即复现本身就指向官方某 commit。

## (b) 本地 ↔ 服务器 是否一致
**不完全一致**（关键发现）：
- **本地** `.复现项目/third_party/CARLA`：`git status` 干净（仅未跟踪 `data/__pycache__`）。对 official-main 做
  **CR/空白归一化全树 diff（所有 .py/.yml）= 0 处真实差异** → 本地复现 CARLA 与官方**逐字节一致**。
- **服务器** `~/projects/GenIAS/third_party/CARLA`：同 pin `600d4f2a`，但有 **4 个本地改动文件**
  （`carla_classification.py`、`utils/collate.py`、`utils/common_config.py`、`utils/mypath.py`）。
  **逐一审阅 → 全部是环境兼容补丁，非逻辑/损失/注入/模型改动**（详见下）。
- **pretext 全链路（`carla_pretext.py`、`losses.py`、`data/SMD.py`、`data/custom_dataset.py`、`data/augment.py`、
  `models/*`）+ `pr_evaluate` 在本地与服务器均 == 官方、零改动。** 坍塌(loss=0)正发生在这条未改动的官方 pretext 上。

### 服务器 4 处改动逐项（均 benign，行为保持）
| 文件 | 改动 | 性质 |
|---|---|---|
| `utils/mypath.py` | smd/msl 数据根加 `os.environ.get('CARLA_SMD_ROOT'/'CARLA_DATA_ROOT', <原硬编码>)` | 仅数据路径可配置（让我们能 `export CARLA_SMD_ROOT`）。不碰逻辑。 |
| `utils/collate.py` | `from torch._six import string_classes` → `string_classes=(str,bytes)` | torch2.0 删了 `_six`；`(str,bytes)` 正是其在 py3 的原值。**字节等价**。 |
| `utils/common_config.py` | torchvision 在 torch2.5+py3.13 装不上 → `transforms=None` + 纯 py `_LocalCompose` 替 `transforms.Compose` | 仅 `ts`(时序)增广路径（SMD 用），`_LocalCompose` 顺序应用 callable，与 `Compose` **行为等价**；image 分支未触达。 |
| `carla_classification.py` | `DataParallel` 仅在 `device_count()>1` 时包装 + `_unwrap_model` 辅助存取 | 单卡兼容；不改训练/损失/打分数学。（早前"module. 前缀不匹配"崩溃 = 旧残留 ckpt 续训所致，已清理解决，非此改动 bug。） |

→ 服务器版 = 官方 + 4 个 torch2.5/py3.13/单卡/数据路径 兼容垫片，**SMD/ts 路径行为与官方一致**。

## (c) 六类逐项 diff 结论（高→低优先级）
| # | 文件 | 结论 |
|---|---|---|
| 1 | `losses/losses.py`（pretext 对比损失） | **本地&服务器均 == 官方，零差异**。loss=0 非损失函数实现 bug。 |
| 2 | `data/SMD.py` + `data/custom_dataset.py`（注入/正负对） | **== 官方，零差异**（`data/augment.py` 同）。注入逻辑=官方。 |
| 3 | `models/models.py` + `models/resent_time.py`（编码器/head） | **== 官方，零差异**。 |
| 4 | `carla_pretext.py`（pretext 训练循环） | **== 官方，零差异**。`carla_classification.py`：本地==官方；服务器仅单卡 DataParallel 守卫（非逻辑）。 |
| 5 | `configs/pretext/carla_pretext_smd.yml` + `…/classification/…smd.yml` | **== 官方，零差异**（CR 归一化后）。超参=官方。 |
| 6 | `pr_evaluate`（`utils/evaluate_utils.py` 与 `metrics/evaluate_utils.py`） | **== 官方，零差异 → 无红线②**。SCT 全线 ORR 对齐口径（窗口级 i↔i、argmax-F1）建立在与官方一致的 pr_evaluate 上。两份文件在两树均存在且相同；复现引用 `utils/` 版本，与官方语义一致。 |

> 方法：`diff -rq` 初筛（CRLF 噪声致几乎全标差异）→ Python 按"去 \r + 行 rstrip + 整体 strip"归一化重比，
> 所有 .py/.yml **真实差异计数 = 0**（本地↔官方）；服务器额外 4 文件经 `git diff` 逐行审阅。

## (d) 总结论：**A（复现 == 官方）**
- 复现 CARLA（本地逐字节一致；服务器仅 benign 环境垫片）**忠实于官方**。坍塌**不是复现 bug**。
- loss=0 的直接成因 = **GenIAS 注入的合成异常对 CARLA 对比 margin "太易"** → margin 轻易满足 → 表示坍塌；
  这是 **GenIAS × 官方CARLA 的交互**（文档 0.59 期同一动态），叠加 **官方 CARLA 在 SMD 上 pretext 本就弱**
  （effective_rank≈1.1，stock 也仅 1e-2 平台）。两者都是**官方/数据固有**，无代码可修点。
- **无红线②**（pr_evaluate 与官方一致）。**无 B 类可修 bug。**

### 对 R5 措辞的更新
R5 由"CARLA 在此 repro 普遍坍塌"**升级为**："官方 CARLA 在 SMD（及 SMAP/E-2、P-1）上 pretext 固有坍塌/弱判别；
GenIAS 注入进一步使对比损失=0。已对官方逐项核验、复现忠实，故 **CARLA/SMD 深度线坍塌是固有现象、非复现缺陷**，
可放心不在 SMD 上深耕 CARLA。" 深度线若要，应换 **官方 CARLA 本就 work 的数据集**（论文域 MSL/SMAP 等）或换深度检测器，
而非修复复现代码（无可修）。
