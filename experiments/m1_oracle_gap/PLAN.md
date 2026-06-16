# 里程碑① — oracle-gap 表 · 阶段A 决策锁定（PLAN）

> 目的：在**不碰任何真实标签选 θ** 的前提下，量化"无标签简单取阈值法"距 **Best-F1 预言机上界** 还有多远（oracle-gap），据此给 go/no-go：gap 小 → SCT 价值有限；gap 大 → 值得进里程碑②。
> 红线遵守：只读 `.复现项目`；所有产物落 `SCT/experiments/m1_oracle_gap/`；所有取阈值法复用同一套对齐/F1 管线，只换"如何选 θ"。

---

## 0. 底座决策（关键 ASSUMPTION，可被 user 否决）

**检测器底座 = classic 无监督 TSAD（IsolationForest / LOF / OCSVM），不重跑 CARLA。**

- **为什么不用 CARLA**：产生 best-F1≈0.59 的 CARLA 运行产物（`outputs/stage5_smd_gamma_pivot/genias_carla/machine-2-3/summary.json`）已被清理；全仓**无** CARLA 分类模型 ckpt、**无** testprobs/trainprobs CSV，仅剩 pretext_features（不足以重建 `probs`）。环境 **torch=2.8.0+cpu（无 GPU）**，`run_smd_genias_carla.py` 从零重跑 pretext(对比学习)+classification → CPU 上数小时 → **命中红线④（显著耗时/耗算力）**，故不自主重训。
- **为什么 classic 合法且更优**：(1) SCT 定位本就是 **detector-agnostic** 即插即用模块，classic 检测器是合法打分器；(2) 复现项目已在 **SMD 全 28 实体**上跑通 classic 并落盘分数（`outputs/table3_repro/scores/SMD/*.npz`），可一次性给 **28 实体 × 3 检测器 = 84 个 (检测器,实体)** 的 oracle-gap，远比单次 CARLA(n=1) 稳健 → 直接满足"别在 n=1 上拍死"。
- **公平性不受影响**：classic 为**逐点**(window=1)、score↔label 严格 1:1，比 CARLA 的窗口级更干净；pr_evaluate 的 F1 逻辑被忠实复刻（见 §1–§2）。
- **复现保真度已验证**：`_validate_repro.py` 在 machine-2-3 上复现 OCSVM best-F1=0.5696（参考 `classic_results.md` 0.5700，几乎精确）；LOF/IForest 因 sklearn 版本敏感有偏差但量级/排序一致。**ORR 分母（oracle）由本管线对同一组分数自算**，故外部参考值的小偏差不影响内部公平性。

> 若 user 坚持 CARLA：需先放开红线④（提供 GPU 或同意 CPU 数小时重训），届时 dump_scores.py 改走 `carla_genias_hook.py` 的 monkeypatch 捕获 `1-probs[:,maj]`，oracle_gap.py 不变（同一套 θ→F1 管线）。

---

## 1. ★pr_evaluate 的真实对齐/F1 逻辑（命根，逐行）

文件：`.复现项目/third_party/CARLA/utils/evaluate_utils.py`，函数 `pr_evaluate`（L171–208）。

```
head        = all_predictions[0]                         # L175  取第 0 个聚类头
targets     = head['targets']                            # L176  逐窗口标签 (N,)
probs       = head['probabilities']                      # L178  逐窗口 softmax 概率 (N, num_classes)
scores      = 1 - np.array(probs)[:, majority_label]     # L182  异常分数 = 1 - P(多数类)，越大越异常，(N,)
labels      = targets.cpu().numpy().tolist()             # L184  逐窗口标签 (N,)
precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)   # L186
f1_score    = 2*precision*recall / (precision+recall)    # L188（NaN→0，L189-190）
best_f1_index = np.argmax(f1_score)                      # L196
rep_f1      = f1_score[best_f1_index]                    # L198  ← 报告的 F1 = Best-F1 预言机
best_threshold = thresholds[best_f1_index]               # L201（仅 class_names=='Anom' 时取出）
```

**结论（用 file:line 钉死）**：

1. **粒度 = 逐窗口（per-window）**。`scores` 与 `labels` 都是长度 N 的窗口级向量，**索引 i↔i 严格 1:1 对齐**（同一窗口的分数与标签）。**没有 window→timestep 的反聚合，没有 point-adjustment**。F1 就是窗口级二值 F1。
2. **异常分数定义**：`scores = 1 - probs[:, majority_label]`（L182），约定**越大越异常**。
3. **Best-F1 预言机**：`precision_recall_curve` 在**测试标签**上扫遍所有阈值（= 不同分数取值），取 argmax-F1（L186/L196/L198）。`best_threshold = thresholds[best_f1_index]`（L201）对应判定 `ŷ = 1[score ≥ best_threshold]`。**这一步用到了测试 ground-truth → 正是 SCT 要替换的"如何选 θ"**。
4. **F1 公式**：`F1 = 2·P·R/(P+R)`，NaN→0（L188-190）。sklearn `precision_recall_curve` 的 (P[i],R[i]) 对应阈值 `thresholds[i]` 下"score ≥ thresholds[i] 判正"，故 best-F1 与"`ŷ=1[score≥θ]` 后算二值 F1"完全一致。

> **公平性铁律的落点**：把上述 (scores, labels, F1公式) 固定，**所有方法共享同一组 (scores=S_test, labels=y_test) 与同一个 F1 函数**，仅"θ 怎么来"不同：
> - oracle：θ = argmax-F1（扫 S_test 取值）；
> - 简单法：θ 来自 S_normal（分位/3σ/POT）或 S_test 范围（random）；
> - 所有方法最终都把各自的 θ 喂进 **同一个 `f1_at_threshold(S_test, y_test, θ)`** 打分。
> 这样 ORR 的分子分母同基准、可比。**没有发现任何会破坏公平性的对齐缺陷 → 红线②未触发。**（理由：对齐是 i↔i 恒等，与"窗口/逐点"无关；本里程碑 classic 底座更是逐点严格 1:1。）

### 本里程碑对 classic 底座的对齐复刻

classic 检测器逐点打分（window=1），`S_test[i]` 对应 `y_test[i]`（第 i 个测试时间点），严格 1:1。复刻 pr_evaluate 时把"`1-probs[:,maj]`"换成"检测器原始 decision 分数（已定向越大越异常）"，**F1 计算逻辑一字不改**。`oracle_gap.py` 内 oracle 与所有简单法共用同一个 `f1_at_threshold`，并与 sklearn `precision_recall_curve` 的 best-F1 交叉核对（见 §6 不变量）。

---

## 2. 标定粒度 与 π 的含义

- **标定粒度 ≡ 评估粒度 = 逐点（point-level，window=1）**，全套方法同口径。S_normal、S_test、y_test 全是逐点向量。
- **π（异常占比）**：在该粒度下 = `y_test.mean()` = 测试集中异常**时间点**的比例。SMD/machine-2-3 实测 π=269/23689=**1.14%**。π 是 POT/分位法选 θ 的隐含目标风险的参照（部署时未知，仅用于分析对照，**不进入选 θ**）。

---

## 3. 要 dump 的产物（dump_scores.py 输出，落 m1_oracle_gap/scores/<DET>/<entity>/）

| 产物 | 含义 | 形状/类型 |
|---|---|---|
| `S_normal.npy` | 检测器在**训练正常集**上的逐点分数（部署可得的正常分布；用全训练集打分） | (N_train,) float32 |
| `S_test.npy` | 检测器在测试集上的逐点分数 | (N_test,) float32 |
| `y_test.npy` | 与 S_test 对齐的逐点标签（0/1） | (N_test,) int8 |
| `meta.json` | 对齐元数据 | 见下 |

`meta.json` 字段：`dataset, entity, detector, window=1, stride=1, score_orientation="higher=more_anomalous", normalization="zscore_by_train_feature_stats", detector_params, train_cap, seed, n_train, n_test, anom_ratio_pi, score_alignment="point-level i<->i 1:1", oracle_ref_bestF1(可选,来自classic_results.md), data_root`。

**尺度一致性（关键工程点）**：S_normal 与 S_test 必须同尺度。做法：同一 fit 的检测器对 train/test 各自打**原始 decision 分数**（OCSVM=`-decision_function`，LOF/IForest=`-score_samples`），**不做逐分数 z-norm**（复现项目存盘时按 test 自身 z-norscore，会使 train/test 不可同尺度比较——故本里程碑自行重算）。特征侧仍按 train 统计量 z-score（与 eval_table3_classic 一致）。best-F1/ORR 对单调变换不变，此选择只为保证 θ 可跨 train/test 搬运。

---

## 4. 取阈值方法及公式（oracle_gap.py；输入 S_normal/S_test/y_test）

记 `μ_n,σ_n = mean/std(S_normal)`；`Qp(S_normal)` = S_normal 的 p 分位。**所有 θ 最终经同一 `f1_at_threshold(S_test,y_test,θ)` 打分。**

| 方法 | θ 公式 | 角色 | 备注 |
|---|---|---|---|
| **oracle (Best-F1)** | `θ* = argmax_θ F1(S_test,y_test,θ)`（扫 S_test 全部取值，复刻 pr_evaluate argmax-F1） | **ORR 分母 / 上界** | 与 sklearn `precision_recall_curve` best-F1 交叉核对 |
| 分位数 90/95/99/99.9 | `θ = Qp(S_normal)`, p∈{0.90,0.95,0.99,0.999} | 简单法 | 各一行 |
| 3σ | `θ = μ_n + 3σ_n` | 简单法 | |
| POT/SPOT (q=1e-2) | S_normal 尾部(超过高分位 u, 默认 u=Q98)拟合 GPD，反推使尾部超越概率=q 的 θ | 简单法（主对手 EVT） | q∈{1e-2,1e-3} 各一行 |
| POT/SPOT (q=1e-3) | 同上，q=1e-3 | 简单法 | |
| **random** | θ ~ Uniform[min(S_test),max(S_test)]，多 seed(默认50)平均 F1 | **下界** | 报 mean±std |

**POT/SPOT 细节**：用 `scipy.stats.genpareto` 对 `S_normal` 中超过阈 `u=Q98(S_normal)` 的超越量 `(s-u)` 做 MLE 拟合得 `(ξ,β)`。设尾部基率 `F_u = P(S_normal>u)≈0.02`，目标尾概率 `q`，则
`θ = u + (β/ξ)·[ (q/F_u)^(-ξ) − 1 ]`（ξ≠0；ξ→0 时 `θ = u − β·ln(q/F_u)`）。q<F_u 时外推到更极端分位。拟合失败/退化则回退到 `Q(1-q)(S_normal)` 并在表中标注。

> 注：分位/3σ/POT 都**只用 S_normal**（部署可得）；random 只用 S_test 的分数范围；oracle 用 y_test（预言机）。无任何简单法触碰 y_test。

---

## 5. 主指标

- **ORR = F1(method) / F1(oracle)** ∈ [0,1]，主指标；**同时报 F1 绝对值**与 θ。
- 每个 (检测器, 实体) 一张表；并给**跨实体聚合**（mean±std、worst-case、median ORR）支撑稳健性结论。

---

## 6. 不变量自检（管线没串味的证明）

- **AUROC / AUPR** 只依赖 (S_test, y_test)、与 θ 无关。对**每个方法**用其实际使用的 (S_test,y_test) 重算 AUROC/AUPR，**断言跨所有 θ-方法逐位相等**（同一检测器内）。
  - 设计上必然相等（所有方法共享同一组分数）；若不等 → 说明某方法误用了不同分数/翻了符号（串味）→ 触发红线③排查。
- **oracle 交叉核对**：本管线 `f1_at_threshold` 扫出的 best-F1 必须 ≈ sklearn `precision_recall_curve` 的 best-F1（容差 1e-6）；不符说明 F1 复刻有 bug。
- **方向核对**：AUROC>0.5（检测器分数方向正确，越大越异常）；否则该 (检测器,实体) 标注为"弱检测器/方向异常"（呼应风险 R3）。

---

## 7. 产物清单（阶段B/C）

- `dump_scores.py` → `scores/<DET>/<entity>/{S_normal,S_test,y_test}.npy + meta.json`
- `oracle_gap.py` → `results/<entity>_oraclegap.json`（每检测器每方法的 θ/F1/ORR/不变量）
- `oracle_gap_table.md`（阶段C）：行=方法、列=θ/F1/ORR + 不变量栏；含跨实体聚合 + go/no-go。
- `journal.md` 追加；最终 summary 给 user。

## 8. go/no-go 判据（阶段C 自动给出）

- 看**最佳简单法的 ORR**（取 {分位/3σ/POT} 中每个 (检测器,实体) 的最大 ORR）：
  - 若跨实体**中位 best-simple-ORR ≥ ~0.90 且稳定** → gap 小，简单法已逼近预言机 → SCT 边际价值有限（倾向 no-go 或缩小 claim）。
  - 若**中位明显 < 0.90 或方差大/worst-case 很低** → gap 大且不稳 → 简单法不可靠 → **go**（SCT 有发挥空间，尤其"跨数据集稳健性"叙事）。
- 遵守"别在 n=1 上拍死"：先看 SMD 28 实体 × 3 检测器的分布；若结论依赖单一检测器/实体，再决定是否补别的实体/数据集。
