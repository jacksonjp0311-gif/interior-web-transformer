# Native expression development results

The development supervisor recorded **complete** after 2,121.7 seconds, 12,489.2 process-tree CPU seconds and a measured peak of 18.280 GiB. The training and selection archive contains the actual predictions and optimizer observations. [Development protocol](DEVELOPMENT.md) · [Independent replay](verify_fit22.py)

**Selected readout D at the common 384-step checkpoint.** The registered stop was `384_step_ceiling`. The selected pair missed the combined development criteria. Selection used 8 fresh context groups and both seeds. The preceding four monitor groups and all train groups were kept separate from those selection contexts. Both trained seeds share development contexts.

## Readout comparisons

Counts are unrestricted full-vocabulary hits per recipient query unless marked 32-way. Joint requires both semantic key questions to win under the same assignment. The 32-competing column follows 32 further writes to distractor keys.

| Arm.seed | Fitted parameters | Single immediate | Crossed immediate | Crossed 32-way | Joint immediate | 32 competing | Joint 32 competing | Immediate crossed correct − donor, pp [95%] | Carried language excess NLL, nats [95%] | Language gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A.201 | 0 | 7/16 | 12/32 | 30/32 | 2/16 | 12/32 | 2/16 | +37.5 [+12.5, +62.5] | +0.0009 [-0.0267, +0.0343] | pass |
| A.202 | 0 | 5/16 | 10/32 | 32/32 | 4/16 | 10/32 | 4/16 | +31.2 [+6.2, +62.5] | +0.0281 [-0.0302, +0.0974] | pass |
| B.201 | 4 | 8/16 | 16/32 | 30/32 | 4/16 | 17/32 | 4/16 | +50.0 [+25.0, +75.0] | +0.0048 [-0.0413, +0.0613] | pass |
| B.202 | 4 | 5/16 | 9/32 | 32/32 | 4/16 | 9/32 | 4/16 | +28.1 [+3.1, +62.5] | +0.0463 [-0.0373, +0.1458] | pass |
| C.201 | 131155 | 11/16 | 23/32 | 30/32 | 7/16 | 22/32 | 7/16 | +71.9 [+56.2, +87.5] | +0.0253 [-0.0063, +0.0613] | pass |
| C.202 | 131155 | 7/16 | 18/32 | 32/32 | 6/16 | 16/32 | 5/16 | +56.2 [+31.2, +81.2] | +0.0004 [-0.0329, +0.0367] | pass |
| D.201 | 98404 | 11/16 | 23/32 | 30/32 | 7/16 | 23/32 | 7/16 | +71.9 [+56.2, +87.5] | -0.0316 [-0.0807, +0.0123] | pass |
| D.202 | 98404 | 10/16 | 22/32 | 32/32 | 8/16 | 21/32 | 7/16 | +68.8 [+43.8, +90.6] | +0.0833 [+0.0235, +0.1477] | pass |

A is the frozen v2.1 reference. B adjusts scalar gain, C learns a low-rank direction and background correction, and D learns a bounded multi-direction intervention with train-only oracle supervision. Each B/C/D arm exactly reproduced A on every logged step-zero monitor query for its seed. All three started from the same historical source per seed. The fitted state files preserve the v2.1 writer and read addressing. [Source hashes and frozen choice](results/fit/selection.json)

## Paired differences from the untouched readout

Each entry compares one fitted arm with A on identical recipients. The interval resamples complete context groups. Positive values favor the fitted readout for exact accuracy and native margin. Lower NLL favors the fitted readout. All registered conditions remain in the raw evidence.

| Seed | Contrast | Condition | Full gain, pp [95%] | Joint gain, pp [95%] | Native margin, logits [95%] | Target NLL, nats [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| 201 | B − A | 2/0/immediate | +12.50 [+0.00, +31.25] | +12.50 [+0.00, +37.50] | +0.50 [+0.18, +0.78] | -0.73 [-1.03, -0.36] |
| 201 | B − A | 2/32/competing | +15.62 [+3.12, +31.25] | +12.50 [+0.00, +37.50] | +0.58 [+0.22, +0.91] | -0.79 [-1.12, -0.39] |
| 201 | C − A | 2/0/immediate | +34.38 [+18.75, +46.88] | +31.25 [+6.25, +62.50] | +2.11 [+1.14, +3.14] | -1.54 [-2.09, -1.00] |
| 201 | C − A | 2/32/competing | +31.25 [+15.62, +43.75] | +31.25 [+6.25, +62.50] | +2.05 [+1.05, +3.08] | -1.54 [-2.08, -1.01] |
| 201 | D − A | 2/0/immediate | +34.38 [+18.75, +46.88] | +31.25 [+6.25, +62.50] | +1.87 [+0.85, +2.95] | -1.31 [-1.85, -0.79] |
| 201 | D − A | 2/32/competing | +34.38 [+18.75, +46.88] | +31.25 [+6.25, +62.50] | +1.89 [+0.87, +2.98] | -1.32 [-1.83, -0.80] |
| 202 | B − A | 2/0/immediate | -3.12 [-9.38, +0.00] | +0.00 [+0.00, +0.00] | -0.01 [-0.34, +0.38] | -0.34 [-0.50, -0.17] |
| 202 | B − A | 2/32/competing | -3.12 [-9.38, +0.00] | +0.00 [+0.00, +0.00] | +0.02 [-0.34, +0.43] | -0.35 [-0.53, -0.16] |
| 202 | C − A | 2/0/immediate | +25.00 [+6.25, +46.88] | +12.50 [+0.00, +31.25] | +1.55 [+1.17, +1.90] | -1.39 [-1.79, -1.02] |
| 202 | C − A | 2/32/competing | +18.75 [+3.12, +40.62] | +6.25 [+0.00, +18.75] | +1.57 [+1.18, +1.94] | -1.42 [-1.83, -1.05] |
| 202 | D − A | 2/0/immediate | +37.50 [+12.50, +62.50] | +25.00 [+6.25, +50.00] | +2.02 [+1.23, +2.61] | -1.23 [-1.56, -0.91] |
| 202 | D − A | 2/32/competing | +34.38 [+9.38, +62.50] | +18.75 [+0.00, +43.75] | +2.04 [+1.19, +2.70] | -1.26 [-1.58, -0.94] |

## Selection order and stopping

The ranking first applies eligibility, language and all development performance criteria, then ranks the worst crossed joint accuracy, worst unrestricted cell, mean unrestricted accuracy and mean target NLL. Ties use the registered arm order.

| Rank | Arm | Eligible | Language | Performance | Worst joint | Worst full | Mean full | Mean NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | D | True | True | False | 43.75% | 62.50% | 68.49% | 2.1675 |
| 2 | C | True | True | False | 31.25% | 43.75% | 60.42% | 1.9990 |
| 3 | B | True | True | False | 25.00% | 28.12% | 40.62% | 2.9220 |
| 4 | A | True | True | False | 12.50% | 31.25% | 34.90% | 3.4734 |

| Interval | Largest full accuracy change | Largest joint change | Largest target NLL change |
| --- | --- | --- | --- |
| 0 → 96 | 0.2500 | 0.2500 | 0.7737 |
| 96 → 192 | 0.1875 | 0.2500 | 0.3424 |
| 192 → 288 | 0.2500 | 0.0000 | 0.4777 |
| 288 → 384 | 0.2500 | 0.1250 | 0.6880 |

Stabilization requires every change in each of two successive intervals to be within .04 accuracy or .025 nats. The two seeds are replications over initial fitted weights with the same sampled contexts.

## Training and replay

The independent scorer recounted 2,304 optimizer updates, 13,824 native training decisions, 1,408 validation observations, 512 validation language outcomes and 320 initialization checks. It reconstructed the ranking from 48 grouped native cells. Each native CE uses its forward-time log-softmax. Unknown vocabulary logits, teacher distributions and optimizer gradients are outside the numerical release.

The numbers of distinct valid train-only oracle targets were 26 and 26 for seeds 201 and 202. Each qualified target can be used multiple times during training. Geometry on development did not supply training targets. No qualification outputs were used in selecting these tensors.

- Seed 201 checkpoint SHA-256 `644ec7de7479bfcd9b34444234f1751a1f4e2f7af3a411f7b12a9dc9cc3f0278`.
- Seed 202 checkpoint SHA-256 `7a6f10d5b4e63998f5a4f5c599b5c8e8811fe847c9d2cc59880d97ad6218c302`.

[Raw optimizer rows](results/fit/training.jsonl.gz) · [Raw development predictions](results/fit/development.jsonl.gz) · [Full selection table](results/fit/validation.json) · [Fit resource receipt](results/fit/resource.json)
