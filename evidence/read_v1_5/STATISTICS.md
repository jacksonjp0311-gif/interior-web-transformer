# Read attribution tables, v1.5.0

Each domain contributes 32 keyed lanes within each of two input replications. Donor denotes the other cue in a matched context. All enrolled readers have independent examples of every candidate identity. Bracketed limits are pointwise paired 95% bootstrap intervals. Replication decisions use A and B separately. [Protocol](PROTOCOL.md) · [Metric and information-bound definitions](ANALYSIS.md) · [All estimates and five-number distributions](summary.json)

## Positive controls

| Replication | Original ridge, 32-way own / donor / zero of 32 | First isolated, familiar, of 32 | First isolated, unseen, of 32 |
|---|---:|---:|---:|
| A | 18 / 0 / 1 | 24 / 0 / 1 | 32 / 0 / 1 |
| B | 17 / 0 / 1 | 26 / 0 / 1 | 32 / 0 / 1 |

## Familiar first-read observations

The 32-way hit column orders the own, swapped and zero arms. D is Euclidean separation divided by the mean norm of the compared features. The margin is the signed symmetric preference between twin cues, obtained from the enrolled 32-candidate score vector. Per-stage cross-entropy is in nats per cue; absolute loss depends on calibration. The bounds report raw empirical values for the fixed enrolled reader in bits, conditionally on the balanced sample. A negative log-loss bound is vacuous. [Interval construction and conditional information](ANALYSIS.md)

| Stage | Rep. | M [CI] | Two-choice % [CI] | 32-way hits | Relative D | Correct 32-way CE | Fano / log-loss bits | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---|
| first | A | 2.466 [2.138, 2.780] | 93.75 [84.38, 100.00] | 24 / 0 / 1 | 0.054 | 1.674 | 2.950 / 2.585 | Pass |
| first | B | 2.660 [2.264, 3.011] | 100.00 [100.00, 100.00] | 26 / 0 / 1 | 0.050 | 1.586 | 3.375 / 2.712 | Pass |
| pre | A | 2.630 [2.311, 2.980] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.032 | 1.489 | 3.837 / 2.852 | Pass |
| pre | B | 2.354 [2.045, 2.655] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.030 | 1.575 | 3.837 / 2.728 | Pass |
| write_logits | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| write_logits | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| mask | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| mask | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| write_weights | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| write_weights | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| deposit | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| deposit | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| post | A | 2.631 [2.311, 2.981] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.025 | 1.489 | 3.837 / 2.852 | Pass |
| post | B | 2.355 [2.045, 2.656] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.024 | 1.574 | 3.837 / 2.729 | Pass |
| read_logits | A | 0.360 [0.090, 0.618] | 53.12 [40.62, 65.62] | 0 / 0 / 1 | 0.483 | 3.931 | 0.046 / -0.671 | Fail |
| read_logits | B | 0.583 [0.305, 0.916] | 56.25 [50.00, 65.62] | 1 / 2 / 1 | 0.476 | 3.792 | 0.000 / -0.471 | Fail |
| alpha | A | 0.347 [0.074, 0.610] | 53.12 [40.62, 65.62] | 0 / 0 / 1 | 0.011 | 3.944 | 0.046 / -0.690 | Fail |
| alpha | B | 0.581 [0.305, 0.914] | 53.12 [50.00, 59.38] | 1 / 2 / 1 | 0.011 | 3.808 | 0.000 / -0.494 | Fail |
| mix | A | 2.577 [2.272, 2.908] | 100.00 [100.00, 100.00] | 25 / 0 / 1 | 0.026 | 1.530 | 3.158 / 2.793 | Pass |
| mix | B | 2.351 [2.031, 2.663] | 100.00 [100.00, 100.00] | 24 / 0 / 1 | 0.025 | 1.719 | 2.950 / 2.520 | Pass |
| projected | A | 0.206 [-0.101, 0.584] | 53.12 [37.50, 68.75] | 6 / 0 / 1 | 0.005 | 3.621 | 0.279 / -0.224 | Fail |
| projected | B | 0.298 [0.192, 0.415] | 50.00 [50.00, 50.00] | 4 / 1 / 1 | 0.005 | 4.082 | 0.122 / -0.889 | Fail |
| injected | A | 0.206 [-0.101, 0.584] | 53.12 [37.50, 68.75] | 6 / 0 / 1 | 0.005 | 3.621 | 0.279 / -0.224 | Fail |
| injected | B | 0.298 [0.192, 0.415] | 50.00 [50.00, 50.00] | 4 / 1 / 1 | 0.005 | 4.082 | 0.122 / -0.889 | Fail |
| residual | A | 0.206 [-0.101, 0.584] | 53.12 [37.50, 68.75] | 6 / 0 / 1 | 6.8e-05 | 3.621 | 0.279 / -0.224 | Fail |
| residual | B | 0.298 [0.192, 0.415] | 50.00 [50.00, 50.00] | 4 / 1 / 1 | 6.8e-05 | 4.082 | 0.122 / -0.889 | Fail |

### Familiar serial and anchor contrasts

Positive values describe an earlier-minus-later decline in balanced two-choice accuracy. The earlier stage must also qualify and both replications must meet the paired decline criterion. Write-address, sparse-support and read-weight measurements are parallel features and are excluded from the serial localization decision.

| Earlier → later | A, pp [CI] | B, pp [CI] | Replicated decline |
|---|---:|---:|---|
| pre → post | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| post → mix | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| mix → projected | 46.88 [31.25, 62.50] | 50.00 [50.00, 50.00] | PASS |
| projected → injected | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| injected → residual | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| pre → injected | 46.88 [31.25, 62.50] | 50.00 [50.00, 50.00] | PASS |

### Familiar decomposition and scale

The content and routing components have a common enrolled mixture reader. Their cosine-reader margins need not sum. The separate fixed linear cue-direction margins and reconstruction residuals are retained in the numerical archive. Alignment weights by the norms of both components. Cancellation is the normalized difference between the sum of component norms and the norm of their sum.

| Contrast | Rep. | Mixture alignment [CI] | Cancellation [CI] | Projected alignment [CI] | Projected cancellation [CI] | Projection change norm gain [CI] |
|---|---|---:|---:|---:|---:|---:|
| own − donor | A | 0.138 [0.117, 0.156] | 0.075 [0.065, 0.085] | 0.652 [0.535, 0.728] | 0.095 [0.074, 0.122] | 1.094 [0.922, 1.277] |
| own − donor | B | 0.159 [0.127, 0.185] | 0.075 [0.059, 0.091] | 0.750 [0.618, 0.812] | 0.071 [0.053, 0.096] | 1.151 [0.898, 1.425] |
| own − zero | A | 0.990 [0.990, 0.990] | 0.00018 [0.00017, 0.00019] | 1.000 [1.000, 1.000] | 4.4e-06 [4.1e-06, 4.7e-06] | 5.347 [5.346, 5.349] |
| own − zero | B | 0.990 [0.990, 0.990] | 0.00017 [0.00016, 0.00018] | 1.000 [1.000, 1.000] | 4.3e-06 [4e-06, 4.6e-06] | 5.348 [5.348, 5.349] |

### Familiar zero-delay interventions

Hit counts pool the 64 lanes for compactness. All three 32-way counts report own / donor / zero. Native full counts are unrestricted. The paired read gain is intervention minus ordinary balanced accuracy in the same scale and the same lanes. For native output the log loss uses the full vocabulary. Norm-matched replacements are primary. Raw replacements characterize sensitivity to their natural scale. Oracle selection uses the target identity; patches use intact history.

| Scale | Read rule | Enrolled hits | Native 32-way hits | Native full hits | Native full CE, own | A read gain, pp [CI] | B read gain, pp [CI] | External / native 32 / native full rescue |
|---|---|---:|---:|---:|---:|---:|---:|---|
| raw | ordinary | 10 / 1 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.703 | reference | reference | reference |
| raw | shared | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.705 | -3.12 [-18.75, 12.50] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| raw | uniform | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.705 | -3.12 [-18.75, 12.50] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| raw | oracle | 4 / 4 / 3 | 1 / 1 / 2 | 0 / 0 / 0 | 5.747 | 12.50 [-6.25, 34.38] | -6.25 [-21.88, 12.50] | BLOCKED / BLOCKED / BLOCKED |
| raw | no_write | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.691 | -3.12 [-18.75, 12.50] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| raw | identity | 2 / 2 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 5.794 | -3.12 [-18.75, 12.50] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| raw | patch | 2 / 2 / 2 | 1 / 0 / 2 | 0 / 0 / 0 | 6.609 | 0.00 [-15.62, 18.75] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | ordinary | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.718 | reference | reference | reference |
| matched | shared | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.718 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | uniform | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.718 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | oracle | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.731 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | no_write | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 5.833 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | identity | 2 / 2 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 5.794 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | patch | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 6.265 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |

### Familiar delay controls

d0 queries the stored bank immediately. frozen2 preserves its committed state over the delayed control. update2 permits the prescribed intervening writes. The same targets are used in each condition. Intact controls receive their ordinary context.

| Delay | Enrolled bank, 32-way correct / donor / zero | Native 32-way | Native full | Bank M [CI] | Intact 32 / full hits |
|---|---:|---:|---:|---:|---:|
| d0 | 56 / 0 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 2.492 [2.264, 2.721] | 56 / 52 |
| frozen2 | 56 / 0 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 2.492 [2.264, 2.721] | 58 / 55 |
| update2 | 6 / 4 / 2 | 1 / 1 / 2 | 0 / 1 / 0 | 0.183 [0.166, 0.200] | 58 / 55 |

## Unseen first-read observations

The 32-way hit column orders the own, swapped and zero arms. D is Euclidean separation divided by the mean norm of the compared features. The margin is the signed symmetric preference between twin cues, obtained from the enrolled 32-candidate score vector. Per-stage cross-entropy is in nats per cue; absolute loss depends on calibration. The bounds report raw empirical values for the fixed enrolled reader in bits, conditionally on the balanced sample. A negative log-loss bound is vacuous. [Interval construction and conditional information](ANALYSIS.md)

| Stage | Rep. | M [CI] | Two-choice % [CI] | 32-way hits | Relative D | Correct 32-way CE | Fano / log-loss bits | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---|
| first | A | 3.705 [3.399, 4.034] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.079 | 0.822 | 5.000 / 3.814 | Pass |
| first | B | 3.795 [3.516, 4.086] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.074 | 0.733 | 5.000 / 3.942 | Pass |
| pre | A | 4.037 [3.645, 4.438] | 100.00 [100.00, 100.00] | 31 / 0 / 1 | 0.051 | 0.684 | 4.645 / 4.013 | Pass |
| pre | B | 3.977 [3.515, 4.426] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.049 | 0.845 | 3.837 / 3.781 | Pass |
| write_logits | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| write_logits | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| mask | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| mask | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| write_weights | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| write_weights | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| deposit | A | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| deposit | B | 0.000 [0.000, 0.000] | 50.00 [50.00, 50.00] | 1 / 1 / 1 | 0.000 | 3.466 | 0.000 / 8.9e-16 | Fail |
| post | A | 4.038 [3.645, 4.438] | 100.00 [100.00, 100.00] | 31 / 0 / 1 | 0.040 | 0.684 | 4.645 / 4.013 | Pass |
| post | B | 3.977 [3.515, 4.426] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.038 | 0.845 | 3.837 / 3.781 | Pass |
| read_logits | A | 0.834 [0.628, 1.056] | 68.75 [56.25, 81.25] | 3 / 1 / 1 | 0.574 | 3.232 | 0.061 / 0.337 | Pass |
| read_logits | B | 0.683 [0.267, 1.075] | 68.75 [56.25, 81.25] | 5 / 2 / 1 | 0.563 | 3.112 | 0.195 / 0.510 | Pass |
| alpha | A | 0.829 [0.621, 1.051] | 71.88 [59.38, 84.38] | 3 / 1 / 1 | 0.013 | 3.242 | 0.061 / 0.322 | Pass |
| alpha | B | 0.698 [0.276, 1.096] | 68.75 [56.25, 81.25] | 6 / 2 / 1 | 0.013 | 3.119 | 0.279 / 0.500 | Pass |
| mix | A | 4.016 [3.619, 4.416] | 100.00 [100.00, 100.00] | 31 / 0 / 1 | 0.041 | 0.722 | 4.645 / 3.959 | Pass |
| mix | B | 4.079 [3.637, 4.514] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.039 | 0.800 | 3.837 / 3.846 | Pass |
| projected | A | 0.881 [0.456, 1.264] | 65.62 [56.25, 78.12] | 6 / 1 / 1 | 0.007 | 3.780 | 0.279 / -0.454 | Pass |
| projected | B | 0.811 [0.517, 1.098] | 81.25 [68.75, 93.75] | 10 / 0 / 1 | 0.008 | 3.194 | 0.698 / 0.393 | Pass |
| injected | A | 0.881 [0.456, 1.264] | 65.62 [56.25, 78.12] | 6 / 1 / 1 | 0.007 | 3.780 | 0.279 / -0.454 | Pass |
| injected | B | 0.811 [0.517, 1.098] | 81.25 [68.75, 93.75] | 10 / 0 / 1 | 0.008 | 3.194 | 0.698 / 0.393 | Pass |
| residual | A | 0.881 [0.456, 1.264] | 65.62 [56.25, 78.12] | 6 / 1 / 1 | 8.9e-05 | 3.780 | 0.279 / -0.454 | Pass |
| residual | B | 0.811 [0.517, 1.098] | 81.25 [68.75, 93.75] | 10 / 0 / 1 | 9.9e-05 | 3.194 | 0.698 / 0.393 | Pass |

### Unseen serial and anchor contrasts

Positive values describe an earlier-minus-later decline in balanced two-choice accuracy. The earlier stage must also qualify and both replications must meet the paired decline criterion. Write-address, sparse-support and read-weight measurements are parallel features and are excluded from the serial localization decision.

| Earlier → later | A, pp [CI] | B, pp [CI] | Replicated decline |
|---|---:|---:|---|
| pre → post | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| post → mix | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| mix → projected | 34.38 [21.88, 43.75] | 18.75 [6.25, 31.25] | PASS |
| projected → injected | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| injected → residual | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| pre → injected | 34.38 [21.88, 43.75] | 18.75 [6.25, 31.25] | PASS |

### Unseen decomposition and scale

The content and routing components have a common enrolled mixture reader. Their cosine-reader margins need not sum. The separate fixed linear cue-direction margins and reconstruction residuals are retained in the numerical archive. Alignment weights by the norms of both components. Cancellation is the normalized difference between the sum of component norms and the norm of their sum.

| Contrast | Rep. | Mixture alignment [CI] | Cancellation [CI] | Projected alignment [CI] | Projected cancellation [CI] | Projection change norm gain [CI] |
|---|---|---:|---:|---:|---:|---:|
| own − donor | A | 0.175 [0.146, 0.208] | 0.052 [0.039, 0.066] | 0.652 [0.486, 0.742] | 0.083 [0.065, 0.105] | 0.908 [0.741, 1.097] |
| own − donor | B | 0.185 [0.147, 0.214] | 0.058 [0.046, 0.071] | 0.698 [0.521, 0.797] | 0.081 [0.058, 0.113] | 1.047 [0.851, 1.277] |
| own − zero | A | 0.990 [0.989, 0.990] | 0.00017 [0.00017, 0.00018] | 1.000 [1.000, 1.000] | 4.3e-06 [4.1e-06, 4.5e-06] | 5.344 [5.342, 5.346] |
| own − zero | B | 0.990 [0.990, 0.990] | 0.00018 [0.00017, 0.00018] | 1.000 [1.000, 1.000] | 4.4e-06 [4.1e-06, 4.6e-06] | 5.346 [5.345, 5.347] |

### Unseen zero-delay interventions

Hit counts pool the 64 lanes for compactness. All three 32-way counts report own / donor / zero. Native full counts are unrestricted. The paired read gain is intervention minus ordinary balanced accuracy in the same scale and the same lanes. For native output the log loss uses the full vocabulary. Norm-matched replacements are primary. Raw replacements characterize sensitivity to their natural scale. Oracle selection uses the target identity; patches use intact history.

| Scale | Read rule | Enrolled hits | Native 32-way hits | Native full hits | Native full CE, own | A read gain, pp [CI] | B read gain, pp [CI] | External / native 32 / native full rescue |
|---|---|---:|---:|---:|---:|---:|---:|---|
| raw | ordinary | 16 / 1 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 16.322 | reference | reference | reference |
| raw | shared | 3 / 2 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 16.319 | -15.62 [-28.12, -6.25] | -25.00 [-37.50, -12.50] | BLOCKED / BLOCKED / BLOCKED |
| raw | uniform | 2 / 2 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 16.317 | -15.62 [-28.12, -6.25] | -25.00 [-37.50, -12.50] | BLOCKED / BLOCKED / BLOCKED |
| raw | oracle | 2 / 3 / 1 | 3 / 1 / 2 | 0 / 0 / 0 | 17.127 | -3.12 [-28.12, 18.75] | -43.75 [-59.38, -25.00] | BLOCKED / BLOCKED / BLOCKED |
| raw | no_write | 2 / 2 / 2 | 1 / 3 / 2 | 0 / 0 / 0 | 16.227 | -15.62 [-28.12, -6.25] | -28.12 [-40.62, -15.62] | BLOCKED / BLOCKED / BLOCKED |
| raw | identity | 2 / 2 / 2 | 2 / 1 / 2 | 0 / 0 / 0 | 16.002 | -15.62 [-28.12, -6.25] | -31.25 [-43.75, -18.75] | BLOCKED / BLOCKED / BLOCKED |
| raw | patch | 2 / 2 / 2 | 5 / 3 / 2 | 0 / 0 / 0 | 14.224 | -15.62 [-28.12, -6.25] | -31.25 [-43.75, -18.75] | BLOCKED / BLOCKED / BLOCKED |
| matched | ordinary | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 16.037 | reference | reference | reference |
| matched | shared | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 16.037 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | uniform | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 16.037 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | oracle | 2 / 2 / 2 | 2 / 1 / 2 | 0 / 0 / 0 | 16.018 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | no_write | 2 / 2 / 2 | 3 / 1 / 2 | 0 / 0 / 0 | 15.974 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | identity | 2 / 2 / 2 | 2 / 1 / 2 | 0 / 0 / 0 | 16.003 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |
| matched | patch | 2 / 2 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 15.607 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | BLOCKED / BLOCKED / BLOCKED |

### Unseen delay controls

d0 queries the stored bank immediately. frozen2 preserves its committed state over the delayed control. update2 permits the prescribed intervening writes. The same targets are used in each condition. Intact controls receive their ordinary context.

| Delay | Enrolled bank, 32-way correct / donor / zero | Native 32-way | Native full | Bank M [CI] | Intact 32 / full hits |
|---|---:|---:|---:|---:|---:|
| d0 | 59 / 0 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 4.007 [3.708, 4.309] | 60 / 4 |
| frozen2 | 59 / 0 / 2 | 3 / 2 / 2 | 0 / 0 / 0 | 4.007 [3.708, 4.309] | 62 / 11 |
| update2 | 4 / 1 / 2 | 2 / 2 / 2 | 0 / 0 / 0 | 0.319 [0.297, 0.342] | 62 / 11 |

## What the paired measurements locate

The earliest replicated two-choice decline on the specified serial path was from the attention-weighted mixture to the projected vector in both domains. The familiar reader fell by 46.88 and 50.00 percentage points in replications A and B. The unseen reader fell by 34.38 and 18.75 points. It still passed the absolute strong-reader gate after projection in both unseen replications. The four own–donor projection change norm gains ranged from 0.908 to 1.151. Their intervals all included one. The drop measures cue accessibility to the fixed enrolled readers. The evidence leaves open how much cue information a different reader could recover from the projected representation.

| Domain | Own-bank representation | Fano bound, bits [interval] | Log-loss bound, bits [interval] |
|---|---|---:|---:|
| Familiar | Mixture | 3.054 [2.369, 3.844] | 2.656 [2.430, 2.889] |
| Familiar | Projected | 0.200 [0.040, 0.446] | −0.557 [−1.085, −0.050] |
| Unseen | Mixture | 4.241 [3.731, 4.677] | 3.902 [3.660, 4.134] |
| Unseen | Projected | 0.488 [0.195, 0.952] | −0.031 [−0.402, 0.329] |

The bounds average the two empirical replication-specific values. These paired bootstrap intervals keep the balanced five-bit prior fixed and describe score stability for the enrolled panel. Negative signed log-loss values provide only the trivial zero bound. The alternative intervals recomputing cue entropy in each draw are archived alongside these estimates. Population information and recovery by other decoders remain unresolved. [Information-bound definitions](ANALYSIS.md) · [All intervals](summary.json)

The matched ordinary injection achieved 50% two-choice accuracy in each domain and 2/64 restricted hits. Every matched replacement also had 2/64 enrolled own-arm hits. This comparison used the ordinary injection reader at every replacement, including the identity projection, and a fixed reference size. The raw intact-history patch produced 1/64 familiar and 5/64 unseen restricted native hits, and zero unrestricted hits in both domains. It gave 2/64 restricted hits per domain after norm matching. No rescue qualified. After the two intervening ordinary updates, the enrolled bank reader's own-arm 32-way hits fell from 56 to 6 in familiar streams and from 59 to 4 in unseen streams. The same reader was enrolled on immediate storage contexts, so its delayed score alone cannot determine whether the updates erased cue identity.

## Rechecking the statistics

The numerical archive retains the signed effect sizes, matched unit distributions, candidate and full-vocabulary losses, both information-bound sensitivity intervals, and every gate prerequisite. Bootstrap inference is conditional on the single checkpoint, one adapter and the fixed enrolled reference contexts. An intervention that supplies the label or intact history requires that side information. [Frozen analysis](analyze.py) · [Replay instructions](REPLAY.md)
