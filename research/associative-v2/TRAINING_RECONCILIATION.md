# Post-fit training cross-entropy reconciliation

The original training arithmetic audit **failed**. Of 512 updates, 206 exceed its tolerance for reconstructing the optimizer’s native cross-entropy (CE). Each of those 206 logged losses is lower than its reconstruction. The supplementary audit visits each original comparison, retains every failure and allows the remaining checks to run. All 8,192 other numerical comparisons and the original structural assertions completed. This includes 3,328 training observations, the actual donor and binding hinge calculations, weighted objectives, finite gradient norms and the floating-point state cap check. The development selector uses its own independently verified predictions.

| Check | Result in nats |
| --- | ---: |
| Median signed discrepancy, all updates | −0.000023194 |
| Median absolute discrepancy, all updates | 0.000023194 |
| Median signed discrepancy, failed updates | −0.000033781 |
| Median absolute discrepancy, failed updates | 0.000033781 |
| Maximum absolute discrepancy | 0.000072718 |

The signed discrepancy is logged CE minus reconstructed CE. The original threshold is the larger of 0.00002 nats and 0.00001 times the larger absolute CE. The first failure occurs on training receipt line 10, delta-linear seed 202 step 2. Its logged CE is 1.3961879015 and its reconstructed CE is 1.3962268829 nats. The numerical record lists the identity, line, step, both values, actual tolerance and difference of every failed update.

| Architecture | Seed 201 violations / 64 | Seed 202 violations / 64 |
| --- | ---: | ---: |
| Delta, linear read | 31 | 37 |
| Delta, gated read | 26 | 22 |
| Additive, gated read | 21 | 20 |
| Delta, ungated write | 29 | 20 |

For target logit `z[y]`, the real-valued identity is `−log_softmax(z)[y] = logsumexp(z) − z[y]`. The training code evaluates the left-hand side in a float32 batch and takes a float32 mean. Separately, it writes a scalar float32 log partition and the 32 candidate logits per observation. The original audit subtracts the archived target logit from that scalar in Python and averages the differences. These computations use different reductions and intermediate rounding. [Training code](fit20.py) · [Original arithmetic audit](audit_training20.py)

A CPU arithmetic fixture forms four vectors of length 131,072, sets each target entry to a common peak and leaves other entries zero. Their exact common CE is `log1p((131072−1) exp(−peak))`. On PyTorch 2.15.0+cpu with one thread, the float32 differences between the two calculation paths were +0.000032634 nats at peak 16 and −0.000077717 nats at peak 18. Both float64 differences were below 0.000000000001 nats in magnitude. This demonstrates that equivalent CE formulas can diverge at the observed scale. The archive omits most original logits. It therefore cannot establish the exact numerical cause of each historical difference or reconstruct the missing columns.

The supplementary program first runs the frozen audit normally and records its failure. It then uses the same pinned function bytecode with a local observer at the unique CE comparison. The observer runs the original comparison and records each violation. Every other original predicate remains active and fail-fast. Teacher KL, collateral, retention and language penalties enter the weighted-objective check as saved scalar terms. Their original tensors are unavailable. The original thresholds, selection and training receipts are preserved. [Supplementary program](training_reconciliation.py)

From the repository root, use a fresh output name. Omit `--tensor-demo` for a standard-library-only recount.

```sh
python -B research/associative-v2/training_reconciliation.py --archive research/associative-v2/results/fit --out local-training-reconciliation.json --tensor-demo
```
