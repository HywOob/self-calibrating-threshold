# artifacts/ — 大产物手动同步区（不进普通 git）

本目录用于存放**深度模型的大/二进制产物**：CARLA 等深度检测器的 checkpoint、逐窗口分数
`.npy`、训练日志等。`.gitignore` 忽略本目录全部内容（仅保留本 README）。

## 为什么不进 git
深度模型 checkpoint 可能上百 MB，分数 dump 也可能不小，直接进普通 git 会让仓库膨胀、
diff 不可读。本仓库**未启用 Git LFS**，故采用「artifacts/ + 手动同步」方案。

## 双机同步约定（与 ../README.md 一致）
- **本地（CPU）**：写代码/文档/轻量分析；经典检测器（IForest/LOF/OCSVM）分数也在本地。
- **服务器（GPU）**：跑深度训练/复现（CARLA、TranAD/USAD/VAE…），产物落在服务器的
  `self-calibrating-threshold/artifacts/<task>/` 下。
- **同步方向**：
  - 代码/脚本/RUN_ON_SERVER.md/文档/小结果(.json/.md) → 走 git（push/pull）。
  - 大产物(.npy/.pt/.ckpt/日志) → **手动** `scp`/`rsync` 在两机间拷贝到对应 `artifacts/<task>/`。
- 例：服务器跑完 CARLA dump 后
  `scp -r server:.../self-calibrating-threshold/artifacts/carla ./artifacts/`
  本地再用 `experiments/m1_oracle_gap/oracle_gap.py` 消费这些分数。

## 目录建议
```
artifacts/
├── carla/<entity>/{S_normal.npy,S_test.npy,y_test.npy,meta.json}   # 服务器产，手动拷回本地
└── <future-detector>/...
```
