# v3.0 qualification ledger

**Stage 1 HOLD.** Stages 2 and 3 are blocked. The [protocol](PREREGISTRATION.md) requires every panel and seed to pass. Intervals below are pointwise 95% paired intervals, resampling 12 whole contexts or 32 ordinary prompts. Proportions are on the 0–1 scale. The two seeds share contexts. No pooled fraction determines eligibility.

## Fresh marked records

[Machine-readable gates](results/resume/fresh/decision.json) · [Predictions](results/resume/fresh/predictions.jsonl.gz) · [Role audit](results/resume/fresh/roles.jsonl) · [Language](results/resume/fresh/language.jsonl) · [Transactions](results/resume/fresh/transactions.jsonl)

| Panel / seed | STORE | Query | Revision | Capacity | Ordinary | Forced |
|---|---|---|---|---|---|---|
| A/201 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |
| A/202 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |
| B/201 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |
| B/202 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |

### Native answers

Latest and unchanged count exact free-running sequences. Joint counts all present queries correct for one bank. Gain compares latest accuracy against accumulated v2.5. Failed checks retain their scorer names. All remaining checks passed. The machine-readable table includes per-length, swap, zero and retention intervals.

| Panel / seed | Task | Latest | Unchanged | Joint | Latest gain | Failed checks |
|---|---|---|---|---|---|---|
| A/201 | reverse | 21/24 | 19/24 | 16/24 | 0.458 [0.208, 0.667] | joint, latest, unchanged, lengths |
| A/201 | restore | 21/24 | 19/24 | 16/24 | -0.125 [-0.333, 0.000] | joint, latest, unchanged, lengths |
| A/201 | repeat | 21/24 | 19/24 | 16/24 | 0.875 [0.667, 1.000] | joint, latest, unchanged, lengths |
| A/201 | grow | 18/24 | 19/24 | 15/24 | 0.375 [0.125, 0.625] | individual, joint, latest, unchanged, lengths |
| A/201 | shrink | 20/24 | 19/24 | 15/24 | 0.625 [0.333, 0.875] | joint, latest, unchanged, lengths |
| A/201 | relations | 21/24 | 36/48 | 10/24 | 0.417 [0.208, 0.583] | individual, joint, latest, unchanged, lengths |
| A/201 | delay32 | 14/24 | 12/24 | 7/24 | 0.125 [-0.167, 0.375] | individual, joint, latest, unchanged, lengths, retention |
| A/201 | delete | – | 19/24 | 19/24 | – | individual, joint, unchanged, lengths |
| A/201 | absent | – | 19/24 | 19/24 | – | individual, joint, unchanged, lengths |
| A/202 | reverse | 21/24 | 19/24 | 16/24 | 0.417 [0.208, 0.583] | joint, latest, unchanged, lengths |
| A/202 | restore | 21/24 | 19/24 | 16/24 | -0.125 [-0.333, 0.000] | joint, latest, unchanged, lengths |
| A/202 | repeat | 21/24 | 19/24 | 16/24 | 0.875 [0.667, 1.000] | joint, latest, unchanged, lengths |
| A/202 | grow | 18/24 | 18/24 | 15/24 | 0.542 [0.250, 0.792] | individual, joint, latest, unchanged, lengths |
| A/202 | shrink | 20/24 | 19/24 | 15/24 | 0.750 [0.542, 0.917] | joint, latest, unchanged, lengths |
| A/202 | relations | 21/24 | 38/48 | 12/24 | 0.458 [0.208, 0.667] | joint, latest, unchanged, lengths |
| A/202 | delay32 | 13/24 | 14/24 | 9/24 | 0.083 [-0.167, 0.333] | individual, joint, latest, unchanged, lengths, retention |
| A/202 | delete | – | 19/24 | 19/24 | – | individual, joint, unchanged, lengths |
| A/202 | absent | – | 19/24 | 19/24 | – | individual, joint, unchanged, lengths |
| B/201 | reverse | 16/24 | 22/24 | 15/24 | 0.292 [0.042, 0.500] | individual, joint, latest, lengths |
| B/201 | restore | 16/24 | 22/24 | 15/24 | -0.333 [-0.583, -0.125] | individual, joint, latest, lengths |
| B/201 | repeat | 16/24 | 22/24 | 15/24 | 0.667 [0.417, 0.875] | individual, joint, latest, lengths |
| B/201 | grow | 17/24 | 22/24 | 16/24 | 0.542 [0.250, 0.833] | joint, latest, lengths |
| B/201 | shrink | 17/24 | 22/24 | 16/24 | 0.583 [0.375, 0.792] | joint, latest, lengths |
| B/201 | relations | 16/24 | 40/48 | 10/24 | 0.292 [0.042, 0.500] | individual, joint, latest, unchanged, lengths |
| B/201 | delay32 | 14/24 | 18/24 | 12/24 | 0.208 [-0.083, 0.458] | joint, latest, unchanged, lengths, retention |
| B/201 | delete | – | 22/24 | 22/24 | – | PASS |
| B/201 | absent | – | 22/24 | 22/24 | – | PASS |
| B/202 | reverse | 17/24 | 22/24 | 16/24 | 0.333 [0.042, 0.583] | joint, latest, lengths |
| B/202 | restore | 17/24 | 22/24 | 16/24 | -0.292 [-0.542, -0.083] | joint, latest, lengths |
| B/202 | repeat | 17/24 | 22/24 | 16/24 | 0.708 [0.458, 0.917] | joint, latest, lengths |
| B/202 | grow | 19/24 | 22/24 | 18/24 | 0.500 [0.125, 0.833] | joint, latest |
| B/202 | shrink | 17/24 | 22/24 | 16/24 | 0.625 [0.375, 0.833] | joint, latest, lengths |
| B/202 | relations | 16/24 | 40/48 | 10/24 | 0.333 [0.042, 0.583] | individual, joint, latest, unchanged, lengths |
| B/202 | delay32 | 12/24 | 19/24 | 11/24 | 0.125 [-0.167, 0.417] | individual, joint, latest, unchanged, lengths, retention |
| B/202 | delete | – | 22/24 | 22/24 | – | PASS |
| B/202 | absent | – | 22/24 | 22/24 | – | PASS |

### All-address sweep

Each value is exact hits over attempts including both assignments. An asterisk marks failure of the 90% gate. One shared background per load precludes a rowwise interval.

| Panel / seed | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 61 |
|---|---|---|---|---|---|---|---|---|
| A/201 | 1/2 * | 3/4 * | 5/8 * | 11/16 * | 24/32 * | 39/64 * | 31/96 * | 25/122 * |
| A/202 | 1/2 * | 3/4 * | 5/8 * | 12/16 * | 24/32 * | 39/64 * | 45/96 * | 36/122 * |
| B/201 | 2/2 | 4/4 | 6/8 * | 13/16 * | 27/32 * | 37/64 * | 42/96 * | 39/122 * |
| B/202 | 2/2 | 4/4 | 6/8 * | 13/16 * | 27/32 * | 40/64 * | 43/96 * | 46/122 * |

### Language intervention

Excess NLL and KL are in nats. Top counts changed argmax tokens on 32 prompts. The adaptive diagnostic recomputes strength on prose. It does not decide the forced gate.

| Panel / seed | Carried excess | Forced excess | Forced KL | Mean peak logit change | Top | Adaptive excess | Adaptive KL |
|---|---|---|---|---|---|---|---|
| A/201 | 0.000 [0.000, 0.000] | 3.787 [2.522, 5.109] | 3.849 [2.702, 5.047] | 19.080 [17.163, 20.918] | 23 | -0.008 [-0.033, 0.012] | 0.002 [0.001, 0.003] |
| A/202 | 0.000 [0.000, 0.000] | 3.271 [2.167, 4.457] | 3.321 [2.335, 4.387] | 18.612 [16.815, 20.356] | 24 | -0.007 [-0.032, 0.012] | 0.002 [0.001, 0.003] |
| B/201 | 0.000 [0.000, 0.000] | 3.437 [2.091, 4.865] | 3.731 [2.377, 5.175] | 17.833 [15.483, 20.203] | 24 | -0.014 [-0.027, 0.001] | 0.004 [0.001, 0.008] |
| B/202 | 0.000 [0.000, 0.000] | 3.619 [2.211, 5.106] | 3.930 [2.507, 5.460] | 18.146 [15.806, 20.490] | 25 | -0.015 [-0.029, -0.000] | 0.004 [0.001, 0.008] |

### Post-run localization

Non-load positive questions only. Raw exact applies the frozen head to the unblended read at the recorded steps. Native exact uses the blended residual. Intervals on both columns average within context. First error counts the ordinal of the first wrong emission. NLL is per intended token on the actual prefix, before and after the blend.

| Panel / seed | Raw | Native | Active steps | First error 1/2/3/4 | Base NLL | Native NLL |
|---|---|---|---|---|---|---|
| A/201 | 1.000 [1.000, 1.000] | 0.777 [0.650, 0.890] | 1020 | 91/0/0/0 | 12.227 | 0.799 |
| A/202 | 1.000 [1.000, 1.000] | 0.782 [0.654, 0.897] | 1020 | 89/0/0/0 | 12.224 | 0.788 |
| B/201 | 1.000 [1.000, 1.000] | 0.794 [0.664, 0.902] | 1020 | 84/0/0/0 | 12.281 | 0.587 |
| B/202 | 1.000 [1.000, 1.000] | 0.804 [0.672, 0.912] | 1020 | 80/0/0/0 | 12.272 | 0.601 |

## Historical marked records

[Machine-readable gates](results/resume/historical/decision.json) · [Predictions](results/resume/historical/predictions.jsonl.gz) · [Role audit](results/resume/historical/roles.jsonl) · [Language](results/resume/historical/language.jsonl) · [Transactions](results/resume/historical/transactions.jsonl)

| Panel / seed | STORE | Query | Revision | Capacity | Ordinary | Forced |
|---|---|---|---|---|---|---|
| A/201 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |
| A/202 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |
| B/201 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |
| B/202 | 266/266 | 109/109 | FAIL | FAIL | PASS | FAIL |

### Native answers

Latest and unchanged count exact free-running sequences. Joint counts all present queries correct for one bank. Gain compares latest accuracy against accumulated v2.5. Failed checks retain their scorer names. All remaining checks passed. The machine-readable table includes per-length, swap, zero and retention intervals.

| Panel / seed | Task | Latest | Unchanged | Joint | Latest gain | Failed checks |
|---|---|---|---|---|---|---|
| A/201 | reverse | 20/24 | 18/24 | 15/24 | 0.500 [0.250, 0.708] | individual, joint, latest, unchanged, lengths |
| A/201 | restore | 20/24 | 18/24 | 15/24 | -0.167 [-0.417, 0.000] | individual, joint, latest, unchanged, lengths |
| A/201 | repeat | 20/24 | 18/24 | 15/24 | 0.833 [0.583, 1.000] | individual, joint, latest, unchanged, lengths |
| A/201 | grow | 20/24 | 17/24 | 14/24 | 0.708 [0.458, 0.917] | individual, joint, latest, unchanged, lengths |
| A/201 | shrink | 20/24 | 18/24 | 15/24 | 0.583 [0.292, 0.833] | individual, joint, latest, unchanged, lengths |
| A/201 | relations | 19/24 | 35/48 | 12/24 | 0.458 [0.208, 0.708] | individual, joint, latest, unchanged, lengths |
| A/201 | delay32 | 16/24 | 9/24 | 6/24 | 0.417 [0.167, 0.667] | individual, joint, latest, unchanged, lengths, retention |
| A/201 | delete | – | 18/24 | 18/24 | – | individual, joint, unchanged, lengths |
| A/201 | absent | – | 18/24 | 18/24 | – | individual, joint, unchanged, lengths |
| A/202 | reverse | 20/24 | 18/24 | 15/24 | 0.458 [0.250, 0.667] | individual, joint, latest, unchanged, lengths |
| A/202 | restore | 20/24 | 18/24 | 15/24 | -0.167 [-0.417, 0.000] | individual, joint, latest, unchanged, lengths |
| A/202 | repeat | 20/24 | 18/24 | 15/24 | 0.833 [0.583, 1.000] | individual, joint, latest, unchanged, lengths |
| A/202 | grow | 20/24 | 17/24 | 14/24 | 0.583 [0.292, 0.833] | individual, joint, latest, unchanged, lengths |
| A/202 | shrink | 20/24 | 18/24 | 15/24 | 0.667 [0.458, 0.875] | individual, joint, latest, unchanged, lengths |
| A/202 | relations | 20/24 | 32/48 | 9/24 | 0.458 [0.250, 0.667] | individual, joint, latest, unchanged, lengths |
| A/202 | delay32 | 13/24 | 11/24 | 5/24 | 0.208 [0.000, 0.417] | individual, joint, latest, unchanged, lengths, retention |
| A/202 | delete | – | 18/24 | 18/24 | – | individual, joint, unchanged, lengths |
| A/202 | absent | – | 18/24 | 18/24 | – | individual, joint, unchanged, lengths |
| B/201 | reverse | 16/24 | 14/24 | 10/24 | 0.333 [0.125, 0.542] | individual, joint, latest, unchanged, lengths |
| B/201 | restore | 15/24 | 14/24 | 10/24 | -0.375 [-0.625, -0.167] | individual, joint, latest, unchanged, lengths |
| B/201 | repeat | 16/24 | 14/24 | 10/24 | 0.667 [0.417, 0.875] | individual, joint, latest, unchanged, lengths |
| B/201 | grow | 17/24 | 14/24 | 12/24 | 0.500 [0.167, 0.792] | individual, joint, latest, unchanged, lengths |
| B/201 | shrink | 16/24 | 14/24 | 9/24 | 0.500 [0.208, 0.750] | individual, joint, latest, unchanged, lengths |
| B/201 | relations | 14/24 | 34/48 | 9/24 | 0.250 [0.042, 0.458] | individual, joint, latest, unchanged, lengths |
| B/201 | delay32 | 11/24 | 9/24 | 6/24 | 0.125 [-0.083, 0.333] | individual, joint, latest, unchanged, lengths, retention |
| B/201 | delete | – | 14/24 | 14/24 | – | individual, joint, unchanged, lengths |
| B/201 | absent | – | 14/24 | 14/24 | – | individual, joint, unchanged, lengths |
| B/202 | reverse | 16/24 | 14/24 | 10/24 | 0.375 [0.125, 0.583] | individual, joint, latest, unchanged, lengths |
| B/202 | restore | 16/24 | 14/24 | 10/24 | -0.333 [-0.583, -0.125] | individual, joint, latest, unchanged, lengths |
| B/202 | repeat | 16/24 | 14/24 | 10/24 | 0.667 [0.417, 0.875] | individual, joint, latest, unchanged, lengths |
| B/202 | grow | 17/24 | 14/24 | 11/24 | 0.333 [-0.042, 0.667] | individual, joint, latest, unchanged, lengths |
| B/202 | shrink | 15/24 | 14/24 | 9/24 | 0.458 [0.167, 0.708] | individual, joint, latest, unchanged, lengths |
| B/202 | relations | 12/24 | 32/48 | 6/24 | 0.167 [-0.083, 0.417] | individual, joint, latest, unchanged, lengths |
| B/202 | delay32 | 9/24 | 10/24 | 4/24 | 0.042 [-0.125, 0.208] | individual, joint, latest, unchanged, lengths, retention |
| B/202 | delete | – | 14/24 | 14/24 | – | individual, joint, unchanged, lengths |
| B/202 | absent | – | 14/24 | 14/24 | – | individual, joint, unchanged, lengths |

### All-address sweep

Each value is exact hits over attempts including both assignments. An asterisk marks failure of the 90% gate. One shared background per load precludes a rowwise interval.

| Panel / seed | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 61 |
|---|---|---|---|---|---|---|---|---|
| A/201 | 2/2 | 4/4 | 8/8 | 15/16 | 24/32 * | 33/64 * | 27/96 * | 24/122 * |
| A/202 | 2/2 | 4/4 | 8/8 | 14/16 * | 22/32 * | 34/64 * | 30/96 * | 32/122 * |
| B/201 | 2/2 | 4/4 | 8/8 | 14/16 * | 21/32 * | 39/64 * | 41/96 * | 32/122 * |
| B/202 | 2/2 | 4/4 | 8/8 | 13/16 * | 21/32 * | 40/64 * | 50/96 * | 37/122 * |

### Language intervention

Excess NLL and KL are in nats. Top counts changed argmax tokens on 32 prompts. The adaptive diagnostic recomputes strength on prose. It does not decide the forced gate.

| Panel / seed | Carried excess | Forced excess | Forced KL | Mean peak logit change | Top | Adaptive excess | Adaptive KL |
|---|---|---|---|---|---|---|---|
| A/201 | 0.000 [0.000, 0.000] | 3.193 [1.974, 4.547] | 3.610 [2.436, 4.901] | 18.150 [16.750, 19.605] | 25 | -0.038 [-0.068, -0.015] | 0.003 [0.001, 0.006] |
| A/202 | 0.000 [0.000, 0.000] | 2.982 [1.795, 4.251] | 3.404 [2.289, 4.623] | 17.948 [16.585, 19.351] | 25 | -0.039 [-0.067, -0.016] | 0.003 [0.001, 0.006] |
| B/201 | 0.000 [0.000, 0.000] | 2.029 [1.146, 3.006] | 2.156 [1.330, 3.082] | 15.198 [13.618, 16.784] | 23 | -0.013 [-0.025, -0.002] | 0.002 [0.001, 0.002] |
| B/202 | 0.000 [0.000, 0.000] | 1.985 [1.195, 2.853] | 2.137 [1.388, 2.956] | 15.182 [13.615, 16.757] | 23 | -0.014 [-0.026, -0.003] | 0.002 [0.001, 0.002] |

### Post-run localization

Non-load positive questions only. Raw exact applies the frozen head to the unblended read at the recorded steps. Native exact uses the blended residual. Intervals on both columns average within context. First error counts the ordinal of the first wrong emission. NLL is per intended token on the actual prefix, before and after the blend.

| Panel / seed | Raw | Native | Active steps | First error 1/2/3/4 | Base NLL | Native NLL |
|---|---|---|---|---|---|---|
| A/201 | 1.000 [1.000, 1.000] | 0.745 [0.605, 0.868] | 1020 | 104/0/0/0 | 12.066 | 0.745 |
| A/202 | 1.000 [1.000, 1.000] | 0.738 [0.603, 0.858] | 1020 | 107/0/0/0 | 12.094 | 0.765 |
| B/201 | 1.000 [1.000, 1.000] | 0.603 [0.422, 0.782] | 1020 | 149/11/0/2 | 12.609 | 0.964 |
| B/202 | 1.000 [1.000, 1.000] | 0.591 [0.419, 0.757] | 1020 | 151/14/0/2 | 12.602 | 0.974 |

### Post-run comparison with archived v2.6

Same primary histories and questions. The controller and selector both changed. This is not a single-factor ablation.

| Panel / seed | v2.6 | v3.0 | Questions | Paired difference |
|---|---|---|---|---|
| A/201 | 408 | 304 | 408 | -0.255 [-0.395, -0.132] |
| A/202 | 408 | 301 | 408 | -0.262 [-0.397, -0.142] |
| B/201 | 406 | 246 | 408 | -0.392 [-0.574, -0.213] |
| B/202 | 407 | 241 | 408 | -0.407 [-0.576, -0.243] |

## Failed replacement and ambiguity

The fresh probes use one attempted malformed update per context. The stale query must remain quarantined at every step. Asterisks mark failed rates. [Raw checks](results/resume/fresh/rejections.jsonl) · [Intervals](results/resume/rejections.json)

| Panel / seed | rejected | unrelated | recovered | restore_ok | ambiguous | irrelevant | wrong_relation | selector_rejected | bank_unchanged |
|---|---|---|---|---|---|---|---|---|---|
| A/201 | 12/12 | 10/12 * | 10/12 * | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| A/202 | 12/12 | 10/12 * | 10/12 * | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| B/201 | 12/12 | 11/12 | 8/12 * | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| B/202 | 12/12 | 11/12 | 9/12 * | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
