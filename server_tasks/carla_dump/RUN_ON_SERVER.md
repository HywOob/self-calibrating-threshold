# RUN_ON_SERVER — CARLA 线：在 GPU 服务器上 dump CARLA 的 S_normal/S_test

> 角色分工：**深度检测器训练/复现只在服务器跑**（红线④更新版）。本任务在服务器复现/训练
> CARLA（SMD machine-2-3），捕获 CARLA 逐窗口异常分数，存成与本地经典检测器**同格式**的
> `S_normal/S_test/y_test + meta`，scp 回本地后用 `oracle_gap.py` 跑同一套 oracle-gap 分析，
> 给出 CARLA（深度检测器）这条线的 oracle-gap，支撑「detector-agnostic」卖点。
>
> 红线①：**绝不修改 `.复现项目`**。GenIAS 注入复用其自带 `carla_genias_hook`，分数捕获用
> 本目录 `sct_carla_score_hook.py`（全部 monkeypatch，不落盘改其文件）。
>
> ⚠️ 本任务脚本**未在本地 GPU 验证**（本机无 GPU）。请按下方 §4 verify 步骤逐项核对。

## 0. 这条线不阻塞里程碑①经典结论
里程碑① 的 go/no-go 已由**经典检测器（IForest/LOF/OCSVM，28 实体）**在本地给出（=GO，见
`experiments/m1_oracle_gap/oracle_gap_table.md`）。CARLA 线是**并行补强**，用来：
(1) 在深度检测器上复现 oracle-gap；(2) 与文档 best-F1≈0.59 的 GenIAS+CARLA 对齐。

## 1. 前置条件（服务器）
- 有本 SCT 仓库与 `.复现项目`（genias-repro）；`.复现项目` 能跑通 `run_smd_genias_carla.py`
  那套（CARLA 两阶段 + GenIAS hook）。SMD 数据就位（`OmniAnomaly/ServerMachineDataset` 或
  `.复现项目/data/raw/SMD`）。
- Python 环境同 `.复现项目`（torch+CUDA、sklearn、statsmodels、termcolor 等）。
- GenIAS Stage-4 SMD ckpt（**mode=genias 需要**）：
  `<.复现项目>/outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt`
  - 若**不存在**：要么先训（`python scripts/train_stage4.py --config configs/smd.yaml --device cuda`，
    产物在 `outputs/stage4_extended/...`，具体实体命名以脚本为准），要么用 **`--mode stock`**（无需 GenIAS ckpt）。
  - 建议：先试 `--mode genias`（对齐文档 0.59）；ckpt 缺失/训练成本高就 `--mode stock`。

## 1.5 自动选卡（8×4090，无需手动指定）

服务器是 8 卡 4090。两个 dump 脚本（`dump_carla_scores.py` / `dump_carla_synth_scores.py`）已内置
**自动选卡**：在 `import torch` 前调用 `pick_gpu.py:auto_select_gpu()`，按
`nvidia-smi --query-gpu=index,memory.free,utilization.gpu` 选 **剩余显存最多**（并列取**利用率最低**，
再并列取 index 最小）的一张卡 export 到 `CUDA_VISIBLE_DEVICES`，自动避开被占用的卡
（如 machine-3-9 那次被挤的 GPU7——它 free 显存少不会被选中）。**你照常跑 §3 的命令即可，不用关心选哪张卡。**

- 想**手动指定**某张卡：加 `--gpu N`（覆盖自动选卡）。
- 已 `export CUDA_VISIBLE_DEVICES=...` 的：脚本**尊重你的设置**，不再自动选。
- 给**不能改的脚本**（如 `.复现项目` 的 `train_stage4.py --device cuda`）选卡：先在 shell 里
  ```bash
  export CUDA_VISIBLE_DEVICES=$(bash "$SCT/server_tasks/carla_dump/pick_gpu.sh")
  ```
  之后该 shell 里所有命令都只用那张最空闲的卡。`pick_gpu.sh` 与 `pick_gpu.py` 同策略，纯靠
  nvidia-smi，不依赖 python 环境。无 nvidia-smi/无 GPU 时打印 `0` 并以非零码退出。

### 1.6 抗挤重试（被 OOM-killer 杀掉自动换卡重试）

共享机很挤，dump 曾被 OOM-killer 杀在 ep50（rc=137，**非代码 bug**）。用 `run_with_retry.sh` 包装：
被 SIGKILL(137)/SIGTERM(143) 中途杀掉 → **换当前最空闲卡重试**（默认 2 次）；真代码错误(rc=1/2/段错误)不重试。
```bash
bash server_tasks/carla_dump/run_with_retry.sh --retries 2 --log artifacts/dump_m23.log -- \
    python server_tasks/carla_dump/dump_carla_scores.py --mode genias --require-gpu --repro-root "$REPRO" \
    --genias-ckpt outputs/stage4_extended/machine-2-3_beta0.1_ep1000/ckpt_final.pt \
    --entity machine-2-3 --out-dir "$SCT/artifacts/carla/machine-2-3"
```
包装器选卡后 export `CUDA_VISIBLE_DEVICES`，dump 脚本尊重已设值不再自动选——二者协同（包装器换卡重试、脚本跑）。

## 2. 拉取代码
```bash
cd /path/to/self-calibrating-threshold
git pull            # 取本地已 push 的 server_tasks/carla_dump/
```

## 3. 运行（在服务器）
设 `REPRO=/abs/path/to/.复现项目`，`SCT=/abs/path/to/self-calibrating-threshold`。
（GPU 自动选最空闲卡，见 §1.5；想锁定某卡加 `--gpu N`。`--require-gpu` 仍保留：无 GPU 直接报错退出。）
```bash
cd "$SCT/server_tasks/carla_dump"

# 方案 A：GenIAS+CARLA（匹配文档 best-F1≈0.59）
python dump_carla_scores.py --mode genias --require-gpu \
    --repro-root "$REPRO" \
    --genias-ckpt outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt \
    --entity machine-2-3 \
    --out-dir "$SCT/artifacts/carla/machine-2-3"

# 方案 B：stock CARLA（无需 GenIAS ckpt）
python dump_carla_scores.py --mode stock --require-gpu \
    --repro-root "$REPRO" --entity machine-2-3 \
    --out-dir "$SCT/artifacts/carla/machine-2-3"
```
产物：`$SCT/artifacts/carla/machine-2-3/{S_normal.npy,S_test.npy,y_test.npy,meta.json}`
（`artifacts/` 已 gitignore，**走手动同步**，不进 git。）

**步骤 3b（里程碑④ (iii) synth-prior 翻身用，可选但推荐）— dump GenIAS 合成异常的 CARLA 分数 S_syn：**
```bash
# 须在步骤 A(genias 模式) 之后（已存好分类 ckpt p['classification_model']）
python dump_carla_synth_scores.py --require-gpu --repro-root "$REPRO" \
    --genias-ckpt outputs/stage4_extended/SMD_machine-2-3_beta0.1_ep1000/ckpt_final.pt \
    --entity machine-2-3 --out-dir "$SCT/artifacts/carla/machine-2-3"
# 产物追加：S_syn.npy + S_syn_meta.json（同目录）。
# ⚠ 本脚本本地未验证（无 GPU/CARLA）；若报错多在「建 dataset / 取窗口字段名 ts_org|anchor」，
#   按 CARLA dataset API 微调。失配则 (iii) 可延后，(i)(ii) 不受影响。
```

预计耗时：CARLA pretext+classification ~30min（单 GPU，与文档 γ-step2 同量级）；synth dump（载 ckpt 推理）~分钟级。

## 4. 服务器侧 verify（脚本结尾已自动打印，请核对）
- `S_normal/S_test/y_test` 形状非空；`y_test` 含 0/1；`π` 与文档一致（machine-2-3≈1.14%）。
- `AUROC(S_test,y_test) > 0.5`（明显>0.5 才说明 CARLA 有判别力；若 <0.5 → majority_label/方向有误，勿回传）。
- `captured best_f1` ≈ CARLA 训练循环报告的 `best_f1`（≈0.59 量级最佳；不符说明 hook 失配，先排查再回传）。
若上述任一不过，**先排查不要 scp**（避免污染分析）。常见排查点见 §6。

## 5. 回传 + 本地消费
```bash
# 回传（在本地执行）
scp -r <server>:"$SCT/artifacts/carla/machine-2-3" ./artifacts/carla/

# 本地：把 CARLA 分数喂进 **里程碑④ 同款抗漂移管线**（detector 名 CARLA_genias / CARLA_stock）
cd experiments/m4_carla_agnostic
mkdir -p scores/CARLA_genias
cp -r ../../artifacts/carla/machine-2-3 scores/CARLA_genias/machine-2-3   # 含 S_normal/S_test/y_test(+S_syn)
# 跑 m3 同款 drift_excess/drift_synthEM/naive_excess（零标签）：
"D:/Anaconda/envs/S2A/python.exe" run_carla.py --detectors CARLA_genias --entities machine-2-3
# 出三问报告（agnostic / 漂移更小? / synth-prior 翻身?）+ 与经典并排表：
"D:/Anaconda/envs/S2A/python.exe" m4_analysis.py
#   → experiments/m4_carla_agnostic/{m4_results_table.md, carla_agnostic_report.md}
```
本地分析（取阈值/估π/ORR）CPU 秒级，属本地范畴。run_carla.py 已用经典分数 `--self-test` 验证封装无失真。

## 6. 排查（hook 失配时）
- `未捕获到 pr_evaluate 快照`：分类阶段没跑到，或 CARLA 改了 `pr_evaluate` 签名 → 看 `evaluate_utils.py`。
- `未捕获到训练窗口 probs`：`sct_carla_score_hook` 用「train 调用 targets 全 0」区分 train/test，
  仅对 **SMD（train=normal）** 成立。换数据集需改判别逻辑。
- `AUROC<0.5`：CARLA 在该实体可能 pretext 塌缩（SMAP/E-2 已知问题；SMD machine-2-3 历史可用）。
- 多实体：重复 §3 换 `--entity`（如 machine-1-1 等），分别回传到各自 `scores/CARLA_*/<entity>/`。

## 7. 产物落点速查
| 内容 | 路径 | 同步方式 |
|---|---|---|
| 本任务脚本/文档 | `server_tasks/carla_dump/`（本目录） | git |
| CARLA 分数产物 | `artifacts/carla/<entity>/` | 手动 scp |
| 本地分析结果 | `experiments/m1_oracle_gap/results/`、`oracle_gap_table.md` | git |
