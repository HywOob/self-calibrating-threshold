# DATA_REQUEST — m3 需要的 π 极端数据集（验证抗漂移方案普适性）

> 状态：**DATA-BLOCKED**（本地仅 SMD）。m3 主线在 SMD(π∈0.4%–16%) 上已出结论；要证明抗漂移
> π 估计在 **π 极端**两端也成立，需以下数据集。提供后我用同一套 m1+m2+m3 代码各跑一遍。

## 需要哪些数据集

| 数据集 | π（异常比例） | 价值 | 维度/类型 |
|---|---|---|---|
| **UCR** | ≈0.6% | π 下界（极稀疏，检验 π̂ 在极低 π 是否仍准） | UTS（单变量），250 实体 |
| **SWAN** | ≈32.6% | π 上界（极稠密，检验 (a,b) 低分位假设在高 π 下是否破——低分位可能已含异常） | MTS，38 维，1 实体 |

> 备注：SWAN π=32.6% 时，本方法用的"低分位区 p∈[0.1,0.5] ≈ 正常"假设需复核——p_hi 可能要下调到 < (1−π)。
> 这本身是抗漂移方案在高 π 下的一个待测边界（已在 PLAN/journal 记录）。

## 放哪个路径（与现有 SMD 加载一致）

经典底座（本地可跑）按 m1 `dump_scores.py` 的 SMD 加载惯例，需要 **raw train/test/test_label**：
- 优先：`code/<DATASET>/...`（与 `code/OmniAnomaly/ServerMachineDataset/{train,test,test_label}/*.txt` 同构）
  或 `.复现项目/data/raw/<DATASET>/`。
- 来源：genias-overview 记 SWAN/UCR 来自 **DCdetector Drive 包**；当前 `code/KDD2023-DCdetector/dataset/` 仅有 SMD。
- 提供后告诉我确切路径与文件格式（txt/npy、是否带 header、label 格式），我加一个 loader 分支（**只在 SCT 侧**，不改 .复现项目）。

## 两种获取方式（任选）

1. **你本地放好数据** → 告诉我路径 → 我本地跑 m1+m2+m3（经典检测器属本地范畴，轻）。
2. **转服务器**：若数据只在服务器，按双机约定——我写好下载+跑的脚本与 RUN_ON_SERVER.md，你在服务器跑，
   分数 dump 回 `artifacts/`，本地 pull 后用 m1/m2/m3 分析。

## 不阻塞

SMD 上的 m3 结论（drift_excess 超 champion、π̂/π 收敛）**不依赖**本数据；UCR/SWAN 仅用于**普适性加强**。
