# 里程碑6 — π-自适应去漂移 结果（SMD+SWAN，AUROC≥0.7，median-ORR）

| 数据集(π) | n | champion(q99) | known-π上界 | naive(λ=0) | drift固定(λ=1) | adaptive(λ*) | median λ* |
|---|---|---|---|---|---|---|---|
| SMD(3.33%) | 58 | 0.637 | 0.934 | 0.423(10.21) | 0.721(1.64) | 0.675(2.24) | 1.00 |
| SWAN(32.60%) | 3 | 0.479 | 0.953 | 0.610(0.34) | 0.160(0.05) | 0.130(0.04) | 0.95 |

**adaptive 双超 champion：否**（SMD adaptive 0.675 vs champ 0.637, λ*=1.00；SWAN adaptive 0.130 vs champ 0.479, λ*=0.95）
