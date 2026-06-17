# 里程碑④ — CARLA detector-agnostic 结果表

> ORR=方法F1÷该检测器自身 Best-F1（检测器内相对回收率，跨粒度可比）。逐窗口(CARLA)/逐点(经典)。
> 两条标尺：内部上界(已知-π)、π̂/π。标定零真实标签。

## 0. 经典底座锚点（m3, AUROC≥0.7）= CARLA 要对照的基准

| 检测器 | drift_excess median-ORR | π̂/π | champion | 内部上界 | median b |
|---|---|---|---|---|---|
| IForest | 0.776 | 0.87 | 0.813 | 0.931 | 1.38 |
| LOF | 0.524 | 1.40 | 0.227 | 0.901 | 7.08 |
| OCSVM | 0.754 | 2.83 | 0.717 | 0.966 | 2.12 |
| **经典合计** | 0.721 | 1.64 | 0.637 | 0.934 | 2.10 |

## 1. CARLA 结果：⏸ 待服务器分数回传

服务器跑 `dump_carla_scores.py`(+`dump_carla_synth_scores.py`) → scp 回 `artifacts/carla/<entity>/`
→ 复制到 `experiments/m4_carla_agnostic/scores/CARLA_genias/<entity>/` →
`python run_carla.py --detectors CARLA_genias --entities <...>` → 重跑本脚本即自动补全三问。

