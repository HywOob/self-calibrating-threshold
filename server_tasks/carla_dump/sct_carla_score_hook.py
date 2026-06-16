"""SCT-side score-capture hook for CARLA (里程碑① CARLA 线 · 服务器任务).

目的：在【不修改 .复现项目 任何文件】的前提下（红线①），从 SCT 侧 monkeypatch CARLA 的
`get_predictions` + `pr_evaluate`，捕获 CARLA 的逐窗口异常分数：
  - S_test  = 1 - probs_test[:, majority_label]   （= pr_evaluate 内部用的 scores，越大越异常）
  - y_test  = 测试窗口标签                          （= pr_evaluate 内部用的 labels）
  - S_normal= 1 - probs_train[:, majority_label]   （训练正常集逐窗口分数 = 部署可得正常分布）
全部取自【best-F1 那个 epoch】，与 CARLA 报告的 best_f1 同口径。

机制（对照 carla_classification.py 的 main()，逐 epoch 顺序）：
  178-182  get_predictions(train_dl)  → 训练窗口 probs（targets 全 0，SMD 训练=正常）
  184-185  majority_label = argmax bincount(train preds)
  190      get_predictions(val_dl)    → 测试窗口 probs（targets 含 1）
  192      pr_evaluate(...) 用 majority_label 算 best-F1
本 hook：
  * patch get_predictions：记录"最近一次 targets 全 0 的调用"的 head0 probs → _latest_train_probs
  * patch pr_evaluate：复刻其 scores/labels/majority_label/best_threshold；若该 epoch rep_f1 创新高，
    把 {train_probs, test_scores, test_labels, majority_label, best_f1, best_threshold} 快照下来
之后 get_captured() 取回快照；S_normal = 1 - train_probs[:, majority_label]。

⚠️ SMD 专用假设：训练集标签全 0（train=normal），用"targets 全 0"区分 train/test 调用。
   其它数据集（如 Yahoo train 带标签）需改判别方式。本任务仅用于 SMD，已在 meta 标注。
⚠️ 本文件未在本地 GPU 验证（本机无 GPU）；服务器跑时按 RUN_ON_SERVER.md 的 verify 步骤核对。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HOOK_INSTALLED = False
_latest_train_probs: Optional[np.ndarray] = None   # head0 probs of latest all-zero-target call
_best = None  # dict snapshot at best epoch


def get_captured():
    """返回 best-epoch 快照 dict 或 None。
    keys: train_probs(N_tr,C), test_scores(N_te,), test_labels(N_te,), majority_label,
          best_f1, best_threshold。"""
    return _best


def _to_out(result):
    """get_predictions 可能返回 list（return_features=False）或 (list, features) 元组。"""
    if isinstance(result, tuple):
        return result[0]
    return result


def install(carla_root: str):
    """安装两个 patch。必须在 runpy 调起 carla_classification.py 之前调用。"""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    if carla_root not in sys.path:
        sys.path.insert(0, carla_root)

    import utils.evaluate_utils as eu
    _orig_get_predictions = eu.get_predictions
    _orig_pr_evaluate = eu.pr_evaluate

    def patched_get_predictions(p, dataloader, model, *a, **k):
        global _latest_train_probs
        result = _orig_get_predictions(p, dataloader, model, *a, **k)
        try:
            out = _to_out(result)
            head = out[0]
            probs = np.asarray(head["probabilities"])
            targets = head["targets"]
            tgt = targets.cpu().numpy() if hasattr(targets, "cpu") else np.asarray(targets)
            if int(np.asarray(tgt).sum()) == 0:        # 全 0 → 训练（正常）调用
                _latest_train_probs = probs
        except Exception as e:
            print(f"[sct-hook] get_predictions capture skipped: {type(e).__name__}: {e}")
        return result

    def patched_pr_evaluate(all_predictions, **kwargs):
        global _best
        rep_f1 = _orig_pr_evaluate(all_predictions, **kwargs)
        try:
            from sklearn.metrics import precision_recall_curve
            head = all_predictions[0]
            targets = head["targets"]
            probs = np.asarray(head["probabilities"])
            majority_label = kwargs.get("majority_label", 0)
            scores = 1 - probs[:, majority_label]
            labels = (targets.cpu().numpy() if hasattr(targets, "cpu")
                      else np.asarray(targets)).astype(int)
            precision, recall, thresholds = precision_recall_curve(labels, scores, pos_label=1)
            f1 = np.nan_to_num(2 * precision * recall / (precision + recall + 1e-12))
            bi = int(np.argmax(f1))
            best_thr = float(thresholds[bi]) if bi < len(thresholds) else float("inf")
            cur_best = _best["best_f1"] if _best is not None else -np.inf
            if float(rep_f1) > cur_best:
                _best = {
                    "train_probs": (None if _latest_train_probs is None
                                    else np.asarray(_latest_train_probs).copy()),
                    "test_scores": scores.astype(np.float32).copy(),
                    "test_labels": labels.astype(np.int8).copy(),
                    "majority_label": int(majority_label),
                    "best_f1": float(rep_f1),
                    "best_threshold": best_thr,
                }
                print(f"[sct-hook] snapshot @best_f1={float(rep_f1):.4f} "
                      f"maj={int(majority_label)} "
                      f"train_probs={'None' if _latest_train_probs is None else _latest_train_probs.shape} "
                      f"test={scores.shape}")
        except Exception as e:
            print(f"[sct-hook] pr_evaluate capture skipped: {type(e).__name__}: {e}")
        return rep_f1

    eu.get_predictions = patched_get_predictions
    eu.pr_evaluate = patched_pr_evaluate
    _HOOK_INSTALLED = True
    print(f"[sct-hook] installed on {carla_root}")
