"""Scratch validation (Stage A de-risk): reproduce the repro project's classic
best-F1 for SMD/machine-2-3 and confirm S_normal (train scores) is obtainable on
a scale CONSISTENT with S_test.

Reference (outputs/table3_repro/classic_results.md, machine-2-3, anom 1.14%):
  OCSVM=0.5700  LOF=0.2293  IForest=0.4672

We mirror eval_table3_classic.py EXACTLY for the detector fit + test score, then
ALSO score the train set with the SAME fitted model (raw decision scores, no
per-score z-norm) so train/test live on one scale. best-F1 is scale-invariant so
the oracle number must match regardless.
"""
import sys
import numpy as np
from pathlib import Path
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

DATA = Path("D:/科研/华为2012团队/其他传感器数据合成/code/OmniAnomaly/ServerMachineDataset")
ENT = "machine-2-3"
SEED = 42
TRAIN_CAP = 20000

def load(ent):
    tr = np.loadtxt(DATA / "train" / f"{ent}.txt", delimiter=",", dtype=np.float32)
    te = np.loadtxt(DATA / "test" / f"{ent}.txt", delimiter=",", dtype=np.float32)
    lb = np.loadtxt(DATA / "test_label" / f"{ent}.txt", dtype=np.float32).ravel().astype(int)
    return tr, te, lb

def best_f1(label, score):
    prec, rec, thr = precision_recall_curve(label, score)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(f1[i]), float(thr[i]) if i < len(thr) else float("inf")

def main():
    tr, te, lb = load(ENT)
    print(f"{ENT}: train{tr.shape} test{te.shape} anom={lb.sum()}/{len(lb)} ({100*lb.mean():.2f}%)")
    mean = tr.mean(0); std = tr.std(0); std[std == 0] = 1.0
    trn = (tr - mean) / std; ten = (te - mean) / std
    rng = np.random.default_rng(SEED)
    Xtr_full = trn
    Xtr = trn[rng.choice(len(trn), TRAIN_CAP, replace=False)] if len(trn) > TRAIN_CAP else trn
    print(f"fit on Xtr{Xtr.shape}; score full train{Xtr_full.shape} + test{ten.shape}")

    ref = {"OCSVM": 0.5700, "LOF": 0.2293, "IForest": 0.4672}
    dets = {
        "OCSVM": lambda: OneClassSVM(kernel="rbf", gamma="scale", nu=0.5),
        "LOF": lambda: LocalOutlierFactor(n_neighbors=20, novelty=True),
        "IForest": lambda: IsolationForest(n_estimators=100, random_state=SEED, n_jobs=-1),
    }
    def score(clf, X):
        if hasattr(clf, "decision_function") and isinstance(clf, OneClassSVM):
            return -clf.decision_function(X)
        return -clf.score_samples(X)

    for name, ctor in dets.items():
        clf = ctor(); clf.fit(Xtr)
        s_test = score(clf, ten)
        s_norm = score(clf, Xtr_full)
        f1, thr = best_f1(lb, s_test)
        print(f"\n{name}: oracle best-F1={f1:.4f} (ref {ref[name]:.4f}, Δ={f1-ref[name]:+.4f}) thr={thr:.4g}")
        print(f"  S_test  range [{s_test.min():.3f},{s_test.max():.3f}] mean {s_test.mean():.3f}")
        print(f"  S_normal range [{s_norm.min():.3f},{s_norm.max():.3f}] mean {s_norm.mean():.3f} "
              f"q99={np.quantile(s_norm,0.99):.3f}")
        # sanity: quantile-99 threshold F1 on test (a 'simple method' preview)
        th_q99 = np.quantile(s_norm, 0.99)
        yhat = (s_test >= th_q99).astype(int)
        tp = int(((yhat == 1) & (lb == 1)).sum()); fp = int(((yhat == 1) & (lb == 0)).sum())
        fn = int(((yhat == 0) & (lb == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1q = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"  [preview] q99(S_normal) θ={th_q99:.3f} -> F1={f1q:.4f} (ORR vs oracle={f1q/f1 if f1 else 0:.3f})")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
