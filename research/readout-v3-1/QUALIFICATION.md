# v3.1.0 · Qualification ledger

**HOLD** · Historical and geometric checks PASS. Complete B_gate FAIL. Complete v3.0 FAIL. The checkpoint closes here for human review.

[Frozen thresholds](PREREGISTRATION.md) · [All endpoints, intervals and gates](results/decision.json) · [Study results](RESULTS.md)

Each row below uses 12 independent base contexts or 32 prompts, conditional on the donor schedule. Seeds repeat the same examples. Differences are paired. Brackets show pointwise 95% percentile intervals. Only positive targets enter native counts. The control column groups swapped, disabled and reset hits in that order. The empty output matched disabled. A signed end or the four-token cap is required. No pooling can rescue a failed cell.

| Reader | Panel/seed | Roles | Revision | Capacity | Repair suite | Automatic | Forced | Recomputed | Overall |
|---|---|---|---|---|---|---|---|---|---|
| v26 | A/201 | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | A/202 | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | B/201 | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | B/202 | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v30 | A/201 | PASS | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | A/202 | PASS | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | B/201 | PASS | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | B/202 | PASS | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |

## Panel and seed A/201

The paired column gives B_gate minus v3.0 exact accuracy, in proportions. The same contrast appears once per task. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.250 [0.125, 0.375] | none |
| reverse | v30 | 36/48 | 15/24 | 21/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.250 [0.125, 0.375] | none |
| restore | v30 | 36/48 | 15/24 | 21/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.250 [0.125, 0.375] | none |
| repeat | v30 | 36/48 | 15/24 | 21/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.188 [0.083, 0.312] | none |
| grow | v30 | 39/48 | 18/24 | 21/24 | 15/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.250 [0.125, 0.375] | none |
| shrink | v30 | 36/48 | 15/24 | 21/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | 0.278 [0.139, 0.417] | none |
| relations | v30 | 52/72 | 14/24 | 38/48 | 10/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.542 [0.438, 0.646] | none |
| delay32 | v30 | 22/48 | 8/24 | 14/24 | 2/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, retention |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.125 [0.000, 0.250] | none |
| delete | v30 | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.125 [0.000, 0.250] | none |
| absent | v30 | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Occupied in both assignments |
|---|---|---|---|
| 1 | 2/2 PASS | 2/2 PASS | 1, 1 |
| 2 | 4/4 PASS | 3/4 FAIL | 2, 2 |
| 4 | 8/8 PASS | 7/8 FAIL | 4, 4 |
| 8 | 16/16 PASS | 14/16 FAIL | 8, 8 |
| 16 | 32/32 PASS | 24/32 FAIL | 16, 16 |
| 32 | 64/64 PASS | 44/64 FAIL | 32, 32 |
| 48 | 96/96 PASS | 44/96 FAIL | 48, 48 |
| 61 | 118/122 PASS | 38/122 FAIL | 61, 61 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.142 [-0.254, -0.038] | 12/12 | 8/12 | 9/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 77.821 [75.390, 80.139] | 72.071 [70.126, 74.011] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2.082 [1.143, 3.105] | -0.040 [-0.070, -0.017] |

## Panel and seed A/202

The paired column gives B_gate minus v3.0 exact accuracy, in proportions. The same contrast appears once per task. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.292 [0.146, 0.438] | none |
| reverse | v30 | 34/48 | 14/24 | 20/24 | 11/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.292 [0.146, 0.438] | none |
| restore | v30 | 34/48 | 14/24 | 20/24 | 11/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.292 [0.146, 0.438] | none |
| repeat | v30 | 34/48 | 14/24 | 20/24 | 11/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.229 [0.104, 0.375] | none |
| grow | v30 | 37/48 | 17/24 | 20/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.250 [0.125, 0.375] | none |
| shrink | v30 | 36/48 | 15/24 | 21/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | 0.319 [0.181, 0.458] | none |
| relations | v30 | 49/72 | 13/24 | 36/48 | 7/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.479 [0.354, 0.604] | none |
| delay32 | v30 | 25/48 | 10/24 | 15/24 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, retention |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.125 [0.000, 0.250] | none |
| delete | v30 | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.167 [0.000, 0.375] | none |
| absent | v30 | 20/24 | — | 20/24 | 20/24 | 0 / 0 / 0 |  | unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Occupied in both assignments |
|---|---|---|---|
| 1 | 2/2 PASS | 2/2 PASS | 1, 1 |
| 2 | 4/4 PASS | 3/4 FAIL | 2, 2 |
| 4 | 8/8 PASS | 7/8 FAIL | 4, 4 |
| 8 | 16/16 PASS | 15/16 PASS | 8, 8 |
| 16 | 32/32 PASS | 25/32 FAIL | 16, 16 |
| 32 | 64/64 PASS | 42/64 FAIL | 32, 32 |
| 48 | 96/96 PASS | 44/96 FAIL | 48, 48 |
| 61 | 118/122 PASS | 45/122 FAIL | 61, 61 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.046 [-0.154, 0.054] | 12/12 | 7/12 | 9/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 69.245 [66.202, 72.051] | 60.660 [58.379, 62.812] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2.102 [1.068, 3.252] | -0.042 [-0.072, -0.017] |

## Panel and seed B/201

The paired column gives B_gate minus v3.0 exact accuracy, in proportions. The same contrast appears once per task. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| reverse | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| restore | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| repeat | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.229 [0.062, 0.417] | none |
| grow | v30 | 37/48 | 18/24 | 19/24 | 16/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| shrink | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | 0.250 [0.097, 0.417] | none |
| relations | v30 | 54/72 | 16/24 | 38/48 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.438 [0.229, 0.667] | none |
| delay32 | v30 | 27/48 | 14/24 | 13/24 | 10/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, retention |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | none |
| delete | v30 | 19/24 | — | 19/24 | 19/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | none |
| absent | v30 | 19/24 | — | 19/24 | 19/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Occupied in both assignments |
|---|---|---|---|
| 1 | 2/2 PASS | 1/2 FAIL | 1, 1 |
| 2 | 4/4 PASS | 3/4 FAIL | 2, 2 |
| 4 | 8/8 PASS | 7/8 FAIL | 4, 4 |
| 8 | 16/16 PASS | 15/16 PASS | 8, 8 |
| 16 | 32/32 PASS | 26/32 FAIL | 16, 16 |
| 32 | 64/64 PASS | 43/64 FAIL | 32, 32 |
| 48 | 96/96 PASS | 44/96 FAIL | 48, 48 |
| 61 | 120/122 PASS | 38/122 FAIL | 61, 61 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.021 [-0.154, 0.104] | 12/12 | 7/12 | 10/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 78.679 [76.831, 80.605] | 73.741 [71.568, 75.990] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2.413 [1.293, 3.708] | -0.019 [-0.040, -0.003] |

## Panel and seed B/202

The paired column gives B_gate minus v3.0 exact accuracy, in proportions. The same contrast appears once per task. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| reverse | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| restore | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| repeat | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.229 [0.062, 0.417] | none |
| grow | v30 | 37/48 | 18/24 | 19/24 | 16/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.271 [0.104, 0.458] | none |
| shrink | v30 | 35/48 | 16/24 | 19/24 | 14/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | 0.236 [0.083, 0.403] | none |
| relations | v30 | 55/72 | 16/24 | 39/48 | 13/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | 0.396 [0.208, 0.604] | none |
| delay32 | v30 | 29/48 | 16/24 | 13/24 | 10/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, retention |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | none |
| delete | v30 | 19/24 | — | 19/24 | 19/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | none |
| absent | v30 | 19/24 | — | 19/24 | 19/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Occupied in both assignments |
|---|---|---|---|
| 1 | 2/2 PASS | 1/2 FAIL | 1, 1 |
| 2 | 4/4 PASS | 3/4 FAIL | 2, 2 |
| 4 | 8/8 PASS | 7/8 FAIL | 4, 4 |
| 8 | 16/16 PASS | 15/16 PASS | 8, 8 |
| 16 | 32/32 PASS | 25/32 FAIL | 16, 16 |
| 32 | 64/64 PASS | 42/64 FAIL | 32, 32 |
| 48 | 96/96 PASS | 51/96 FAIL | 48, 48 |
| 61 | 122/122 PASS | 47/122 FAIL | 61, 61 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | 0.021 [-0.096, 0.125] | 12/12 | 7/12 | 10/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 70.497 [68.955, 72.062] | 63.093 [60.882, 65.392] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2.379 [1.303, 3.610] | -0.019 [-0.039, -0.002] |
