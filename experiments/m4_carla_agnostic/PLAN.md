# 里程碑④ — CARLA 深度检测器上的 detector-agnostic 验证 · 阶段A 决策锁定（PLAN）

> 目标：把 m3 已在经典底座验证的方法（**仿射去漂移 + 超额密度 π̂ + θ=Q₍₁₋π̂₎(S_test)，全零标签**）
> 原样迁到 **CARLA 深度检测器**，作为 detector-agnostic 第二条独立证据；并回答三问（见 §2）。
> 沿用全部约束 + 两条标尺（内部上界 0.934 类比量、π̂/π 收敛）。
> **本地零训练**：CARLA 训练/dump 全在服务器；本地只对回传分数做取阈值/估π/分析。

---

## 0. ★口径核对（红线②级；结论：通过，可同基准比 ORR）

复核 `server_tasks/carla_dump/{dump_carla_scores.py, sct_carla_score_hook.py}` 产出：
- `S_test = 1 − probs[:, majority_label]`（**= pr_evaluate L182 的 scores 原样**，越大越异常）；
  `y_test` = 逐窗口标签（pr_evaluate 的 labels）；`S_normal = 1 − train_probs[:, maj]`（训练窗口）。
- **逐窗口、i↔i 1:1**（窗口分数↔窗口标签）；**1−probs 是 CARLA 原始输出、未逐分数 z-norm**
  （类比经典的 `−decision_function` 原始分数）。meta：window=200/stride=5。

**与 m1–m3 唯一差异 = 粒度（CARLA 窗口级 vs 经典点级）。这不破坏 ORR 同基准比较**，因为：
- **ORR = 方法F1 ÷ 该检测器自身 oracle-F1**，是**检测器内部的相对回收率**（量纲无关），设计上就用来跨
  检测器/粒度比较"回收了多少自身可达上界"——正是 m1–m3 的口径。
- 两条标尺**各自在 CARLA 自身分数上重算**：CARLA 有自己的 oracle/champion/已知-π 内部上界/π。
- ⚠ 诚实标注：窗口级 π ≠ 点级 π（同实体下窗口级 π 偏高，因窗口含≥1 异常点即记异常）。故**π̂ 的绝对值
  不跨粒度比，但 π̂/π 比值仍可比**（都奔 1）。F1 绝对值也不跨粒度比，**只比 ORR 与 π̂/π**。

→ **不触红线②，继续。** 任何方法只换"如何选 θ/估 π"，复用 m1 `f1_at_threshold` 同一 F1 管线。

---

## 1. 真实标签隔离（延续）

CARLA 线所有标定/估漂移/估 π 函数禁 y_test 入参（复用 m3 `drift_robust_pi` 的隔离断言）。
y_test 仅事后算 F1/ORR、仅诊断核对 π̂/π 与漂移。CARLA 的 `S_normal/S_syn` 来自服务器（训练正常/GenIAS 合成），
本地不碰标签。

---

## 2. CARLA 线要回答的三问 + 怎么测

| # | 问题 | 怎么测（全在 CARLA 的 S_normal/S_test/(S_syn) 上） |
|---|---|---|
| (i) | **detector-agnostic** | 同一套 m3 `drift_excess` 代码**原样**套 CARLA 分数：median-ORR 是否同样**越过 champion**、π̂/π 是否同样**收向 1**？与经典三检测器并排。 |
| (ii) | **漂移是否更小** | 量化 CARLA 漂移：仿射 `b` 大小、`P(u_test>0.5\|正常)` 偏离 0.5 多少（诊断用 y_test 仅事后）。对比经典（IForest b=1.38 / LOF 7.08 / OCSVM 2.12；校正前 P(u>.5\|正常) 0.76–0.95）。**更小 ⇒ 深度表示天然更抗漂移、π̂ 更易估。** |
| (iii) | **synth-prior 翻身**（GenIAS 价值唯一实锤） | m2 `drift_synthEM` 在经典被 sim-to-real gap(KS≈0.51)拖成低估(π̂≈0.04, ORR 0.366)。用 CARLA 的**真 GenIAS** 合成异常分数 `S_syn` 重测：① sim-to-real gap（S_syn vs 真实异常分数，KS/Wasserstein，u 空间）是否显著变小？② `drift_synthEM` 的 π̂/π 与 ORR 是否不再被拖垮、能否逼近甚至超过 `drift_excess`？ |

## 3. 评估口径与对照（与 m1–m3 完全一致，全在 CARLA 分数上算）

行：`quantile_99`(champion) / `in-hindsight ceiling` / **已知-π 内部上界（标尺A）** / **`drift_excess`(主)** /
`drift_synthEM`(对照) / `naive_excess`(消融)。列：median-ORR / worst / mean-F1 / **π̂/π**。
AUROC≥0.7 子集；逐窗口；m1 同一 `f1_at_threshold`/`oracle_best_f1` 管线。
**并排经典底座结果**（m1–m3 已有）作 detector-agnostic 对比。

## 4. 服务器任务清单（本地零训练；产物 scp 回 artifacts/，不进 git）

**前置**：服务器有 `.复现项目`、SMD 数据、CARLA 依赖；GenIAS+CARLA 需 SMD GenIAS Stage-4 ckpt
（缺则训 Stage-4 或用 `--mode stock`）。

**步骤（core 实体 machine-2-3 先行，跑通再扩 machine-1-1 / machine-3-7 等 2–3 个）**：
1. `cd $SCT && git pull`
2. **dump S_normal/S_test/y_test**（问 i/ii）：
   `python server_tasks/carla_dump/dump_carla_scores.py --mode genias --require-gpu --repro-root $REPRO \
      --genias-ckpt outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt \
      --entity machine-2-3 --out-dir $SCT/artifacts/carla/machine-2-3`
   （或 `--mode stock`，无需 GenIAS ckpt）
3. **dump S_syn**（问 iii，GenIAS 合成异常的 CARLA 分数）：
   `python server_tasks/carla_dump/dump_carla_synth_scores.py --require-gpu --repro-root $REPRO \
      --genias-ckpt <同上> --carla-ckpt <step2 保存的 classification ckpt> \
      --entity machine-2-3 --out-dir $SCT/artifacts/carla/machine-2-3`
   （阶段B 准备；服务器侧 verify shape/AUROC/best_f1 一致后再回传）
4. **回传**：`scp -r <server>:$SCT/artifacts/carla/machine-2-3 ./artifacts/carla/`
5. **本地一键跑**：把分数复制到 `experiments/m4_carla_agnostic/scores/CARLA_genias/machine-2-3/`，
   `python experiments/m4_carla_agnostic/run_carla.py --detectors CARLA_genias --entities machine-2-3`
   → 自动出 m4_results_table.md + carla_agnostic_report.md（三问答案）。

## 5. 阶段划分（立即可出 vs 待服务器）

- **立即（无需服务器）**：本 PLAN；`run_carla.py`（封装 m3 drift_excess/synthEM/naive，detector-agnostic 入口，
  **在经典分数上自测通过**保证回传即跑）；`m4_analysis.py`（三问分析脚本，自测通过）；扩展
  `dump_carla_synth_scores.py` + 更新 RUN_ON_SERVER.md；journal + 服务器命令清单。
- **待服务器分数回传**：跑 CARLA 实跑 → m4_results_table.md / carla_agnostic_report.md / 最终结论。

## 6. 成功判据（自定，可调）

(i) CARLA 上 drift_excess median-ORR **>champion** 且 π̂/π 收向 1 → agnostic 成立。
(ii) CARLA 漂移 b、P(u>.5\|正常)偏离 **< 经典** → 深度表示更抗漂移。
(iii) CARLA 上 sim-to-real KS **< 经典 0.51** 且 drift_synthEM π̂/π 不再≈0 → GenIAS 让 synth-prior 翻身。

## 7. ASSUMPTIONS / 风险

- CARLA dump 的 train/test 区分靠"train targets 全 0"（SMD train=normal）——已在 hook 注释；非 SMD 需改。
- S_syn dump（dump_carla_synth_scores.py）需重载 CARLA 分类 ckpt + GenIAS 生成 + 打分，**本地无法验证**
  （无 GPU/CARLA），服务器侧按 verify 步骤核对；若失配，(iii) 可延后，(i)(ii) 不受影响。
- UCR/SWAN 仍 DATA-BLOCKED（DATA_REQUEST.md），不阻塞 CARLA 主线。
