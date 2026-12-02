# Native interference-control development

The guard recorded **complete**. Development retained 1792 optimizer updates across all arms and 10752 training predictions. The last complete checkpoint shared by every arm was extra step 112.

**Selected pair: ridge62 with the corrected readout, seeds 201 and 202.** The common checkpoint met the registered minimum of 80 additional updates. Training stopped under the rule `112_step_ceiling`. The selected configuration did not pass the combined development criteria. Its eight validation contexts and 32 ordinary prompts were independent of the four progress-monitoring contexts. Qualification has separate panels and decision criteria.

Every configuration reached the 112-step ceiling before the registered two-interval stability rule held jointly across arms, seeds and monitoring conditions.

## Convergence on separate monitoring groups

Each row takes the largest absolute change over all arms, seeds and the three registered monitoring tasks. The native CE maximum and accuracy maximum can belong to different fits. An early stop requires two successive qualifying intervals at or after step 80.

| Additional steps | Maximum accuracy change | Maximum CE change, nats | Within .04 / .025 limits |
| --- | --- | --- | --- |
| 0 to 32 | 0.5000 | 1.5581 | no |
| 32 to 64 | 0.2500 | 0.4515 | no |
| 64 to 80 | 0.2500 | 0.9289 | no |
| 80 to 96 | 0.2500 | 1.3158 | no |
| 96 to 112 | 0.2500 | 0.8141 | no |

## Eight matched writer and readout alternatives

Entries in each accuracy pair are full-vocabulary hits followed by hits among 32 candidates. Both seeds share evaluation contexts. Each individual seed is shown separately. The final column includes both the zero- and carried-state ordinary-language checks.

| Arm and seed | Attempted steps | Immediate single, full and 32 | Immediate crossed, full and 32 | Crossed D [95% CI] | 32 competing, full | Carried NLL upper 95%, nats | Language |
| --- | --- | --- | --- | --- | --- | --- | --- |
| additive62.corrected.201 | 112 | 7/16, 15/16 | 13/32, 31/32 | 8.746 [6.850, 10.826] | 3/32 | 0.032 | pass |
| additive62.corrected.202 | 112 | 7/16, 16/16 | 11/32, 32/32 | 10.704 [9.334, 12.433] | 1/32 | 0.053 | pass |
| additive62.original.201 | 112 | 5/16, 16/16 | 11/32, 32/32 | 8.552 [6.806, 10.368] | 0/32 | 0.112 | pass |
| additive62.original.202 | 112 | 8/16, 16/16 | 12/32, 32/32 | 9.331 [8.107, 10.795] | 0/32 | 0.000 | pass |
| additive64.corrected.201 | 112 | 5/16, 15/16 | 9/32, 30/32 | 8.649 [6.606, 10.861] | 0/32 | 0.060 | pass |
| additive64.corrected.202 | 112 | 5/16, 16/16 | 9/32, 32/32 | 10.492 [8.922, 12.183] | 4/32 | 0.062 | pass |
| additive64.original.201 | 112 | 6/16, 15/16 | 12/32, 31/32 | 8.447 [6.535, 10.407] | 0/32 | 0.089 | pass |
| additive64.original.202 | 112 | 5/16, 16/16 | 9/32, 32/32 | 9.158 [7.802, 10.745] | 0/32 | 0.000 | pass |
| ridge62.corrected.201 | 112 | 7/16, 15/16 | 13/32, 30/32 | 8.239 [6.598, 10.036] | 11/32 | 0.052 | pass |
| ridge62.corrected.202 | 112 | 6/16, 16/16 | 12/32, 32/32 | 9.424 [7.883, 11.164] | 13/32 | 0.012 | pass |
| ridge62.original.201 | 112 | 4/16, 15/16 | 8/32, 30/32 | 8.187 [6.549, 9.829] | 9/32 | 0.011 | pass |
| ridge62.original.202 | 112 | 4/16, 16/16 | 8/32, 32/32 | 8.726 [7.084, 10.624] | 9/32 | 0.000 | pass |
| selective62.corrected.201 | 112 | 4/16, 13/16 | 8/32, 28/32 | 9.846 [7.697, 12.161] | 7/32 | 0.044 | pass |
| selective62.corrected.202 | 112 | 5/16, 16/16 | 10/32, 32/32 | 10.675 [8.787, 12.906] | 8/32 | 0.032 | pass |
| selective62.original.201 | 112 | 5/16, 15/16 | 9/32, 28/32 | 9.304 [7.250, 11.453] | 6/32 | 0.029 | pass |
| selective62.original.202 | 112 | 8/16, 16/16 | 14/32, 32/32 | 9.251 [7.824, 10.974] | 7/32 | 0.000 | pass |

The CSV gives unrestricted and restricted hits, actual donor/zero counts, native NLL, mean rank, full-vocabulary margin and crossed endpoints for every validation arm and condition. `validation.json` retains rank, margin and NLL quantiles. Trial rows retain the strongest rival token and its logit.

## Fresh initialization, inherited weights and extra training

Each comparison uses the same key, values, grammar and contexts as the chosen arm. ‘Warm’ applies the chosen architecture to the v2.0 trained weights with zero v2.1 updates. ‘Fresh’ applies it to the v2.0 initializer with zero updates. The last two columns show the unchanged v2.0 architecture. The paired accuracy interval resamples validation groups. The optimizer seed is held fixed.

| Seed | Facts / delay / interference | Chosen, trained | Chosen, warm | Chosen, fresh | Trained minus warm [95% CI] | v2.0 trained | v2.0 fresh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 201 | 1/0/immediate | 7/16 | 3/16 | 3/16 | +0.250 [+0.062, +0.438] | 3/16 | 4/16 |
| 201 | 2/0/immediate | 13/32 | 5/32 | 4/32 | +0.250 [+0.094, +0.406] | 6/32 | 7/32 |
| 201 | 2/8/competing | 12/32 | 6/32 | 4/32 | +0.188 [+0.094, +0.312] | 4/32 | 7/32 |
| 201 | 2/8/unrelated | 13/32 | 5/32 | 4/32 | +0.250 [+0.094, +0.406] | 3/32 | 6/32 |
| 201 | 2/32/unrelated | 12/32 | 5/32 | 4/32 | +0.219 [+0.062, +0.375] | 1/32 | 0/32 |
| 201 | 2/32/competing | 11/32 | 4/32 | 4/32 | +0.219 [+0.094, +0.344] | 0/32 | 0/32 |
| 202 | 1/0/immediate | 6/16 | 4/16 | 3/16 | +0.125 [+0.000, +0.312] | 4/16 | 4/16 |
| 202 | 2/0/immediate | 12/32 | 9/32 | 5/32 | +0.094 [-0.062, +0.281] | 9/32 | 7/32 |
| 202 | 2/8/competing | 12/32 | 8/32 | 4/32 | +0.125 [-0.031, +0.312] | 8/32 | 6/32 |
| 202 | 2/8/unrelated | 12/32 | 9/32 | 4/32 | +0.094 [-0.062, +0.281] | 9/32 | 8/32 |
| 202 | 2/32/unrelated | 13/32 | 8/32 | 4/32 | +0.156 [-0.031, +0.375] | 0/32 | 0/32 |
| 202 | 2/32/competing | 13/32 | 8/32 | 4/32 | +0.156 [+0.000, +0.344] | 0/32 | 0/32 |

## Retention of unrestricted answers on the selection groups

The paired retention difference is delayed unrestricted accuracy minus 80% of immediate accuracy on the same groups. The last column checks the 65% absolute floor and the nonnegative paired lower bound. Bank contrasts and crossed binding remain additional requirements.

| Seed | Condition | Immediate hits | Delayed hits | Paired retention difference [95% CI] | Native full margin [95% CI] | Mean target rank | Floor and retention |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 201 | 2/8/competing | 13/32 | 12/32 | +0.050 [-0.013, +0.094] | -0.909 [-2.115, 0.286] | 25.50 | fail |
| 201 | 2/8/unrelated | 13/32 | 13/32 | +0.081 [+0.056, +0.100] | -0.980 [-1.993, 0.097] | 27.44 | fail |
| 201 | 2/32/unrelated | 13/32 | 12/32 | +0.050 [-0.025, +0.100] | -0.949 [-2.051, 0.171] | 26.41 | fail |
| 201 | 2/32/competing | 13/32 | 11/32 | +0.019 [-0.106, +0.094] | -0.992 [-2.162, 0.225] | 26.56 | fail |
| 202 | 2/8/competing | 12/32 | 12/32 | +0.075 [+0.037, +0.100] | -0.223 [-1.350, 0.932] | 14.94 | fail |
| 202 | 2/8/unrelated | 12/32 | 12/32 | +0.075 [+0.037, +0.100] | -0.407 [-1.620, 0.691] | 20.12 | fail |
| 202 | 2/32/unrelated | 12/32 | 13/32 | +0.106 [+0.050, +0.181] | -0.356 [-1.533, 0.745] | 13.88 | fail |
| 202 | 2/32/competing | 12/32 | 13/32 | +0.106 [+0.062, +0.156] | -0.260 [-1.361, 0.845] | 13.88 | fail |

## Conditional readout and writer effects

Each row fixes the other design factor and the training seed. Positive values favor the left arm for accuracy and native margin. Negative values favor the left arm for target rank and NLL. Intervals are pointwise over groups. The complete factorial CSV covers all validation conditions.

| Seed | Condition | Left | Right | Accuracy difference [95% CI] | Native margin difference [95% CI] | Target rank difference [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 201 | 1/0/immediate | ridge62.corrected | ridge62.original | 0.188 [0.062, 0.375] | 0.839 [0.423, 1.226] | -24.75 [-42.81, -9.12] |
| 202 | 1/0/immediate | ridge62.corrected | ridge62.original | 0.125 [0.000, 0.312] | 1.234 [0.699, 1.747] | -8.31 [-14.69, -2.38] |
| 201 | 1/0/immediate | selective62.corrected | additive62.corrected | -0.188 [-0.375, -0.062] | -1.438 [-1.926, -0.879] | +11.06 [+5.75, +17.31] |
| 202 | 1/0/immediate | selective62.corrected | additive62.corrected | -0.125 [-0.312, 0.000] | -0.522 [-1.533, 0.428] | -0.75 [-3.50, +1.94] |
| 201 | 1/0/immediate | ridge62.corrected | additive62.corrected | 0.000 [0.000, 0.000] | -0.718 [-1.015, -0.397] | +14.56 [+1.12, +39.06] |
| 202 | 1/0/immediate | ridge62.corrected | additive62.corrected | -0.062 [-0.188, 0.000] | 0.180 [-0.233, 0.600] | +7.69 [+1.75, +15.88] |
| 201 | 1/0/immediate | additive64.corrected | additive62.corrected | -0.125 [-0.312, 0.000] | -1.686 [-2.367, -1.016] | +35.69 [+6.56, +85.81] |
| 202 | 1/0/immediate | additive64.corrected | additive62.corrected | -0.125 [-0.312, 0.000] | -1.950 [-3.300, -0.661] | +6.19 [+2.75, +10.31] |
| 201 | 2/32/competing | ridge62.corrected | ridge62.original | 0.062 [-0.062, 0.219] | 0.684 [0.379, 0.961] | -27.09 [-45.47, -10.25] |
| 202 | 2/32/competing | ridge62.corrected | ridge62.original | 0.125 [-0.031, 0.312] | 0.819 [0.380, 1.200] | -6.59 [-12.84, -0.66] |
| 201 | 2/32/competing | selective62.corrected | additive62.corrected | 0.125 [0.031, 0.250] | 2.073 [1.182, 3.062] | -979.00 [-1909.16, -251.29] |
| 202 | 2/32/competing | selective62.corrected | additive62.corrected | 0.219 [0.094, 0.344] | 2.642 [1.727, 3.479] | -856.72 [-1997.01, -185.19] |
| 201 | 2/32/competing | ridge62.corrected | additive62.corrected | 0.250 [0.094, 0.406] | 4.039 [3.020, 5.053] | -1068.28 [-2093.94, -266.89] |
| 202 | 2/32/competing | ridge62.corrected | additive62.corrected | 0.375 [0.250, 0.469] | 4.477 [3.697, 5.107] | -856.09 [-1998.72, -184.90] |
| 201 | 2/32/competing | additive64.corrected | additive62.corrected | -0.094 [-0.219, 0.000] | -7.454 [-9.353, -5.504] | +5629.28 [+2481.69, +9334.84] |
| 202 | 2/32/competing | additive64.corrected | additive62.corrected | 0.094 [0.031, 0.188] | -1.146 [-2.375, 0.008] | -436.00 [-1522.41, +191.41] |

## Measured write behavior during training

These means give each completed 32-delay optimizer batch equal weight. Cap frequency includes every write in those streams. The later-scale product is the mean attenuation of the first original fact due to subsequent global caps. The overlap is the mean absolute cosine between a distractor address and an original fact address. The two mechanisms can affect the same case.

| Arm and seed | Batches | Global cap rate | First fact later-scale product | Address overlap | Local scale | Bytes per stream |
| --- | --- | --- | --- | --- | --- | --- |
| additive62.corrected.201 | 32 | 0.193 | 0.832 | 0.148 | 1.000 | 507904 |
| additive62.corrected.202 | 32 | 0.158 | 0.859 | 0.157 | 1.000 | 507904 |
| additive62.original.201 | 32 | 0.192 | 0.822 | 0.133 | 1.000 | 507904 |
| additive62.original.202 | 32 | 0.186 | 0.837 | 0.136 | 1.000 | 507904 |
| additive64.corrected.201 | 32 | 0.151 | 0.864 | 0.158 | 1.000 | 524288 |
| additive64.corrected.202 | 32 | 0.172 | 0.847 | 0.150 | 1.000 | 524288 |
| additive64.original.201 | 32 | 0.154 | 0.861 | 0.153 | 1.000 | 524288 |
| additive64.original.202 | 32 | 0.167 | 0.851 | 0.138 | 1.000 | 524288 |
| ridge62.corrected.201 | 32 | 0.000 | n/a | 0.169 | 1.000 | 523280 |
| ridge62.corrected.202 | 32 | 0.000 | n/a | 0.292 | 1.000 | 523280 |
| ridge62.original.201 | 32 | 0.000 | n/a | 0.186 | 1.000 | 523280 |
| ridge62.original.202 | 32 | 0.000 | n/a | 0.342 | 1.000 | 523280 |
| selective62.corrected.201 | 32 | 0.000 | n/a | 0.220 | 1.000 | 507904 |
| selective62.corrected.202 | 32 | 0.000 | n/a | 0.127 | 1.000 | 507904 |
| selective62.original.201 | 32 | 0.000 | n/a | 0.188 | 1.000 | 507904 |
| selective62.original.202 | 32 | 0.000 | n/a | 0.140 | 1.000 | 507904 |

## Verification and resource scope

The independent numeric recount recovered the published architecture from 96 validation cells, 2816 paired decisions, and 1024 language-state outcomes. Recounting each training CE used the actual logged per-observation log-softmax. The largest absolute difference from a separately rounded scalar log partition minus target logit was 0.00012173 nats. The archived candidate scores and rival receipts permit arithmetic checks. Most unrestricted vocabulary columns and original teacher vectors are unavailable.

Fit-stage wall time was 1774.0 seconds, process-tree CPU time was 10551.0 seconds and sampled peak resident memory was 19.340 GiB on 8 logical CPUs. The stage included local model loading and frozen-feature preparation.

Immutable training features and teacher distributions were cached offline, and paired arms shared the frozen vocabulary matrix multiplication. Their wall times cannot be read as independent deployment latencies. Every reported fitted arm carried only its declared numerical state across chunk resets.
