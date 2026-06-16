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
