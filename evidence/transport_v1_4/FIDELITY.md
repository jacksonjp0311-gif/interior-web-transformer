# Fidelity of the conditional transport

**The transport did not qualify at any measured domain/site combination.** An estimate had to achieve relative error at most 0.50 and cosine at least 0.80 against the controlled residual intervention, both on held-back calibration streams and on the sealed evaluation streams in each replication. [Preregistered criteria](PROTOCOL.md) · [Directional estimator](LENS.md) · [All decisions](GATES.md)

## Held-out calibration

| Domain | Rep. | Splice | Controlled NRMSE | Controlled cosine | Natural NRMSE | Natural cosine | Controlled gate |
|---|---|---|---|---|---|---|---|
| familiar | A | 1 | 1.44 | 0.637 | 0.697 | 0.937 | Fail |
| familiar | A | 3 | 0.722 | 0.88 | 0.478 | 0.889 | Fail |
| familiar | A | 5 | 0.946 | 0.712 | 0.946 | 0.712 | Fail |
| familiar | B | 1 | 1.31 | 0.67 | 0.729 | 0.893 | Fail |
| familiar | B | 3 | 0.699 | 0.882 | 0.491 | 0.88 | Fail |
| familiar | B | 5 | 0.971 | 0.698 | 0.971 | 0.698 | Fail |
| unseen | A | 1 | 0.897 | 0.669 | 0.77 | 0.892 | Fail |
| unseen | A | 3 | 0.493 | 0.876 | 0.479 | 0.94 | Pass |
| unseen | A | 5 | 1.07 | 0.71 | 1.07 | 0.71 | Fail |
| unseen | B | 1 | 0.968 | 0.591 | 0.789 | 0.825 | Fail |
| unseen | B | 3 | 0.500448 | 0.876 | 0.498 | 0.92 | Fail |
| unseen | B | 5 | 1.3 | 0.642 | 1.3 | 0.642 | Fail |

Each cell uses four distinct cue IDs from one reference context and 32 candidate-logit differences per stream. The context was withheld from transport fitting. The enrolled classifiers separately used it to set score scale. With one held-back calibration context per replication the analysis reports descriptive calibration statistics. [Calibration records and raw delta vectors](calibration.json)

## Sealed evaluation

| Domain | Rep. | Splice | Controlled NRMSE [95% CI] | Controlled cosine [95% CI] | Observed RMS | Prediction RMS | Error RMS | Controlled gate |
|---|---|---|---|---|---|---|---|---|
| familiar | A | 1 | 1.44 [1.44, 1.44] | 0.638 [0.637, 0.639] | 0.222 | 0.412 | 0.32 | Fail |
| familiar | A | 3 | 0.682 [0.673, 0.69] | 0.886 [0.885, 0.888] | 0.659 | 0.914 | 0.45 | Fail |
| familiar | A | 5 | 0.96 [0.952, 0.969] | 0.702 [0.697, 0.708] | 1.21 | 1.64 | 1.17 | Fail |
| familiar | B | 1 | 1.31 [1.31, 1.31] | 0.67 [0.669, 0.671] | 0.221 | 0.387 | 0.29 | Fail |
| familiar | B | 3 | 0.684 [0.674, 0.696] | 0.885 [0.883, 0.886] | 0.659 | 0.913 | 0.451 | Fail |
| familiar | B | 5 | 0.97 [0.958, 0.98] | 0.699 [0.693, 0.707] | 1.21 | 1.64 | 1.17 | Fail |
| unseen | A | 1 | 0.899 [0.898, 0.9] | 0.669 [0.668, 0.669] | 0.282 | 0.331 | 0.254 | Fail |
| unseen | A | 3 | 0.500020 [0.496, 0.504] | 0.871 [0.869, 0.874] | 0.763 | 0.737 | 0.382 | Fail |
| unseen | A | 5 | 1.07 [1.07, 1.08] | 0.704 [0.698, 0.709] | 1.22 | 1.84 | 1.31 | Fail |
| unseen | B | 1 | 0.97 [0.969, 0.971] | 0.591 [0.591, 0.591] | 0.271 | 0.306 | 0.263 | Fail |
| unseen | B | 3 | 0.496 [0.495, 0.498] | 0.879 [0.879, 0.88] | 0.684 | 0.697 | 0.339 | Pass |
| unseen | B | 5 | 1.27 [1.25, 1.28] | 0.656 [0.648, 0.664] | 1.13 | 1.89 | 1.43 | Fail |

Observed, predicted and error RMS are in logit units. NRMSE is root summed squared error divided by root summed squared measured change. A zero prediction gives NRMSE 1 for a nonzero measured vector. Cosine is computed on the stacked uncentered candidate-logit differences. Each row uses 32 streams paired in 16 independent twin contexts. Intervals resample contexts, preserving lanes and score alignment. The gate applies to the point estimates in each replication. [Raw observations](writer_predictions.jsonl) · [Intervals, squared sums and candidate counts](summary.json)

## Natural bank change and residual-only change

Unseen splice 3 was the closest case. Controlled NRMSE reached 0.492832 in A and 0.500448 in B on held-back calibration contexts. On the evaluation streams it reached 0.500020 in A and 0.496280 in B. Each cell passed the cosine threshold. Different replications exceeded the error limit at calibration and evaluation. Decisions use unrounded point estimates.

| Domain | Rep. | Splice | Natural NRMSE [95% CI] | Natural cosine [95% CI] | Natural RMS | RMS natural − clamp | Cosine natural vs. clamp |
|---|---|---|---|---|---|---|---|
| familiar | A | 1 | 0.692 [0.691, 0.694] | 0.937 [0.936, 0.938] | 1.21 | 1.06 | 0.74 |
| familiar | A | 3 | 0.482 [0.479, 0.487] | 0.886 [0.884, 0.888] | 1.21 | 0.609 | 0.961 |
| familiar | A | 5 | 0.96 [0.952, 0.969] | 0.702 [0.697, 0.708] | 1.21 | 1.34e-05 | 1 |
| familiar | B | 1 | 0.729 [0.727, 0.73] | 0.893 [0.893, 0.893] | 1.21 | 1.05 | 0.74 |
| familiar | B | 3 | 0.491 [0.487, 0.495] | 0.88 [0.878, 0.883] | 1.21 | 0.603 | 0.961 |
| familiar | B | 5 | 0.97 [0.958, 0.98] | 0.699 [0.693, 0.707] | 1.21 | 1.35e-05 | 1 |
| unseen | A | 1 | 0.768 [0.767, 0.768] | 0.891 [0.89, 0.892] | 1.22 | 0.981 | 0.869 |
| unseen | A | 3 | 0.48 [0.477, 0.483] | 0.938 [0.936, 0.94] | 1.22 | 0.542 | 0.953 |
| unseen | A | 5 | 1.08 [1.07, 1.08] | 0.703 [0.698, 0.708] | 1.22 | 0.0084 | 1 |
| unseen | B | 1 | 0.791 [0.789, 0.792] | 0.828 [0.826, 0.83] | 1.13 | 0.906 | 0.864 |
| unseen | B | 3 | 0.488 [0.484, 0.491] | 0.926 [0.924, 0.928] | 1.13 | 0.507 | 0.962 |
| unseen | B | 5 | 1.27 [1.25, 1.28] | 0.656 [0.648, 0.664] | 1.13 | 2.26e-05 | 1 |

The natural contrast changes the incoming bank and allows every residual and packet path to respond. The controlled intervention adds the measured own-minus-zero residual change at a single site of the zero-bank query. Its packet side state up to and including that splice is held fixed. The natural-minus-clamp residual contains downstream bank effects, nonlinear interactions and implementation noise. Its magnitude cannot assign a unique causal fraction to a packet path. At splice 5 there are no further packet reads, so agreement there is an internal diagnostic of the native suffix and the measured perturbation.

## Ordinary-lens comparator on controlled changes

At splice 5, one unseen-A stream (trial 26, cue 32776) had natural-minus-clamp RMS of 0.04751 candidate-logit units. Each of the other 127 streams had RMS at most 0.0000275. Trial 26 accounts for the visible aggregate discrepancy on unseen A. The frozen archive does not determine where the two forward trajectories diverged numerically. Both measurements include the complete frozen suffix, whose hard expert selection may respond to small differences. [Raw trial scores](writer_predictions.jsonl)

| Domain | Splice | Jacobian NRMSE [95% CI] | Ordinary NRMSE [95% CI] | Jacobian cosine | Ordinary cosine |
|---|---|---|---|---|---|
| familiar | 1 | 1.38 [1.38, 1.38] | 1.06 [1.06, 1.06] | 0.653 | -0.157 |
| familiar | 3 | 0.683 [0.676, 0.69] | 1.02 [1.02, 1.02] | 0.885 | -0.399 |
| familiar | 5 | 0.965 [0.958, 0.972] | 1.4 [1.4, 1.41] | 0.701 | -0.117 |
| unseen | 1 | 0.934 [0.933, 0.934] | 1.02 [1.02, 1.02] | 0.632 | -0.238 |
| unseen | 3 | 0.498 [0.496, 0.501] | 1 [1, 1] | 0.875 | 0.0214 |
| unseen | 5 | 1.17 [1.16, 1.18] | 1.21 [1.2, 1.21] | 0.679 | 0.25 |

Pooled intervals resample within the two replications separately. The ordinary lens applies the original final RMS normalization and head at each local residual. It can read output directions even when the subsequent conditional computation changes those directions. The Jacobian lens uses a zero-anchored, calibration-derived transport. Scoring follows the archived program for both.

## Rank, step size and numerical sensitivity

Fidelity above includes changes shared by both members of a twin when moving from zero to a populated bank. Strong fit to that shared component alone cannot establish transport of *cue-specific* contrast. The paired cue margins and own-versus-swapped comparisons assess that separate question. [Paired analysis](summary.json)

| Rep. | Splice | Calibration energy in 4 dimensions | Center 1 step | Center 2 step | Response Frobenius norm |
|---|---|---|---|---|---|
| A | 1 | 99.999% | 0.126 | 0.126 | 105 |
| A | 3 | 100.000% | 0.409 | 0.409 | 72 |
| A | 5 | 100.000% | 0.062 | 0.0624 | 89.8 |
| B | 1 | 99.999% | 0.126 | 0.126 | 110 |
| B | 3 | 100.000% | 0.408 | 0.408 | 74 |
| B | 5 | 100.000% | 0.0623 | 0.0625 | 102 |

The singleton-versus-32-lane zero-bank control had full-vocabulary RMS difference 1.54e-05 and maximum absolute difference 7.72e-05 logit units. Full winners agreed on 32/32 lanes. Per-alphabet RMS differences ranged from 1.16e-05 to 2e-05. Controlled contrasts use a zero-bank lane in the same clamp batch. The singleton control measures one source of numerical variation. It does not supply a universal subtraction-noise bound for interventions or natural effects.

Fidelity is assessed over the 32 candidate logits. Unrestricted winners are archived for the ordinary, Jacobian and native heads, but the candidate-vector fidelity gate cannot validate an unrestricted Jacobian. Finite perturbations, four-dimensional truncation, a two-center average, local curvature and changes of discrete routes can each affect accuracy. This study does not separate their contributions. An independent calculation from the saved candidate vectors reproduced all 540 fidelity point estimates, including the ordinary-lens comparisons, natural paths and descriptive pooled estimates. [Transport implementation](transport.py) · [Full analysis](summary.json)
