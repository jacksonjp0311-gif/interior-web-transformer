# v3.2.0 · Qualification ledger

**Primary FAIL** · Selected policy contrast. Native arithmetic checks PASS. The two historical readers are controls. Only the locked candidate may advance.

[Frozen thresholds](PREREGISTRATION.md) · [All endpoints, intervals and gates](results/seal/primary.json) · [Study results](RESULTS.md)

Each row below uses 12 independent base contexts or 32 prompts, conditional on the donor schedule. Seeds repeat the same examples. Differences are paired. Brackets show pointwise 95% percentile intervals. Only positive targets enter native counts. The control column groups swapped, disabled and reset hits in that order. The empty output matched disabled. A positive stop signal or the four-token cap is required. No pooling can rescue a failed cell.

| Reader | Panel/seed | Roles | Revision | Capacity | Ordered | Repair suite | Automatic | Forced | Recomputed | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| v26 | A/201 | PASS | PASS | PASS | FAIL | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | A/202 | PASS | PASS | PASS | FAIL | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | B/201 | PASS | PASS | PASS | FAIL | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | B/202 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v30 | A/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | A/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | B/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | B/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | A/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | A/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | B/201 | PASS | FAIL | FAIL | FAIL | PASS | PASS | FAIL | diagnostic | FAIL |
| candidate | B/202 | PASS | FAIL | FAIL | FAIL | PASS | PASS | FAIL | diagnostic | FAIL |

## Panel and seed A/201

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| reverse | v30 | 33/48 | 20/24 | 13/24 | 12/24 | 0 / 0 / 0 | 0.167 [0.021, 0.333] | individual, joint, latest, unchanged, lengths |
| reverse | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| restore | v30 | 33/48 | 20/24 | 13/24 | 12/24 | 0 / 0 / 0 | 0.167 [0.021, 0.333] | individual, joint, latest, unchanged, lengths |
| restore | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| repeat | v30 | 33/48 | 20/24 | 13/24 | 12/24 | 0 / 0 / 0 | 0.167 [0.021, 0.333] | individual, joint, latest, unchanged, lengths |
| repeat | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.125, 0.000] | none |
| grow | v30 | 36/48 | 22/24 | 14/24 | 13/24 | 0 / 0 / 0 | 0.188 [0.062, 0.333] | individual, joint, unchanged, lengths |
| grow | candidate | 45/48 | 24/24 | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| shrink | v30 | 33/48 | 20/24 | 13/24 | 12/24 | 0 / 0 / 0 | 0.167 [0.021, 0.333] | individual, joint, latest, unchanged, lengths |
| shrink | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.125 [-0.236, -0.042] | none |
| relations | v30 | 41/72 | 19/24 | 22/48 | 4/24 | 0 / 0 / 0 | 0.306 [0.222, 0.403] | individual, joint, latest, unchanged, lengths |
| relations | candidate | 63/72 | 20/24 | 43/48 | 17/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.167 [-0.333, -0.021] | none |
| delay32 | v30 | 17/48 | 11/24 | 6/24 | 3/24 | 0 / 0 / 0 | 0.479 [0.312, 0.646] | individual, joint, latest, unchanged, lengths, retention |
| delay32 | candidate | 40/48 | 19/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.125 [-0.250, 0.000] | none |
| delete | v30 | 14/24 | — | 14/24 | 14/24 | 0 / 0 / 0 | 0.292 [0.083, 0.500] | individual, joint, unchanged, lengths |
| delete | candidate | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.125 [-0.250, 0.000] | none |
| absent | v30 | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 | 0.333 [0.125, 0.542] | individual, joint, unchanged, lengths |
| absent | candidate | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Candidate |
|---|---|---|---|
| 1 | 2/2 PASS | 1/2 FAIL | 1/2 FAIL |
| 2 | 4/4 PASS | 3/4 FAIL | 3/4 FAIL |
| 4 | 8/8 PASS | 7/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 9/16 FAIL | 13/16 FAIL |
| 16 | 32/32 PASS | 14/32 FAIL | 25/32 FAIL |
| 32 | 62/64 PASS | 26/64 FAIL | 53/64 FAIL |
| 48 | 94/96 PASS | 35/96 FAIL | 82/96 FAIL |
| 61 | 120/122 PASS | 38/122 FAIL | 106/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 5/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 24/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 48/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v30 | 8 | 5/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 7/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 12/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 5/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 19/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 43/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.196 [-0.333, -0.050] | 12/12 | 10/12 | 8/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.150 [0.042, 0.229] | 12/12 | 9/12 | 12/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 79.352 [76.974, 81.574] | 72.029 [69.805, 74.124] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.671 [2.256, 5.276] | -0.049 [-0.109, -0.007] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8.673 [6.360, 11.164] | 3.867 [2.895, 4.872] |

## Panel and seed A/202

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| reverse | v30 | 34/48 | 20/24 | 14/24 | 13/24 | 0 / 0 / 0 | 0.146 [-0.021, 0.312] | individual, joint, latest, unchanged, lengths |
| reverse | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| restore | v30 | 33/48 | 20/24 | 13/24 | 12/24 | 0 / 0 / 0 | 0.167 [0.021, 0.333] | individual, joint, latest, unchanged, lengths |
| restore | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| repeat | v30 | 34/48 | 20/24 | 14/24 | 13/24 | 0 / 0 / 0 | 0.146 [-0.021, 0.312] | individual, joint, latest, unchanged, lengths |
| repeat | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.125, 0.000] | none |
| grow | v30 | 36/48 | 22/24 | 14/24 | 13/24 | 0 / 0 / 0 | 0.188 [0.062, 0.333] | individual, joint, unchanged, lengths |
| grow | candidate | 45/48 | 24/24 | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.146 [-0.292, -0.042] | none |
| shrink | v30 | 34/48 | 20/24 | 14/24 | 13/24 | 0 / 0 / 0 | 0.146 [-0.021, 0.312] | individual, joint, latest, unchanged, lengths |
| shrink | candidate | 41/48 | 20/24 | 21/24 | 18/24 | 0 / 0 / 0 |  | joint, latest, unchanged |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.139 [-0.292, -0.042] | none |
| relations | v30 | 44/72 | 20/24 | 24/48 | 6/24 | 0 / 0 / 0 | 0.250 [0.125, 0.375] | individual, joint, latest, unchanged, lengths |
| relations | candidate | 62/72 | 20/24 | 42/48 | 17/24 | 0 / 0 / 0 |  | joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.125 [-0.271, -0.021] | none |
| delay32 | v30 | 24/48 | 17/24 | 7/24 | 6/24 | 0 / 0 / 0 | 0.375 [0.208, 0.562] | individual, joint, latest, unchanged, lengths, retention |
| delay32 | candidate | 42/48 | 21/24 | 21/24 | 19/24 | 0 / 0 / 0 |  | joint, latest, unchanged |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.125 [-0.250, 0.000] | none |
| delete | v30 | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 | 0.333 [0.125, 0.542] | individual, joint, unchanged, lengths |
| delete | candidate | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.125 [-0.250, 0.000] | none |
| absent | v30 | 14/24 | — | 14/24 | 14/24 | 0 / 0 / 0 | 0.292 [0.083, 0.500] | individual, joint, unchanged, lengths |
| absent | candidate | 21/24 | — | 21/24 | 21/24 | 0 / 0 / 0 |  | unchanged |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Candidate |
|---|---|---|---|
| 1 | 2/2 PASS | 1/2 FAIL | 1/2 FAIL |
| 2 | 4/4 PASS | 3/4 FAIL | 3/4 FAIL |
| 4 | 8/8 PASS | 6/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 9/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 15/32 FAIL | 25/32 FAIL |
| 32 | 62/64 PASS | 29/64 FAIL | 53/64 FAIL |
| 48 | 93/96 PASS | 30/96 FAIL | 80/96 FAIL |
| 61 | 113/122 PASS | 29/122 FAIL | 102/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 5/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 24/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 47/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v30 | 8 | 5/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 9/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 13/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 5/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 21/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 41/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.067 [-0.221, 0.071] | 12/12 | 10/12 | 7/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.192 [0.150, 0.237] | 12/12 | 9/12 | 12/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 71.848 [69.265, 74.209] | 60.823 [58.400, 62.994] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.669 [2.328, 5.206] | -0.049 [-0.109, -0.007] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8.514 [6.220, 10.984] | 3.799 [2.843, 4.784] |

## Panel and seed B/201

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| reverse | v30 | 35/48 | 18/24 | 17/24 | 13/24 | 0 / 0 / 0 | 0.229 [0.125, 0.333] | individual, joint, latest, unchanged, lengths |
| reverse | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| restore | v30 | 35/48 | 18/24 | 17/24 | 13/24 | 0 / 0 / 0 | 0.229 [0.125, 0.333] | individual, joint, latest, unchanged, lengths |
| restore | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| repeat | v30 | 35/48 | 18/24 | 17/24 | 13/24 | 0 / 0 / 0 | 0.229 [0.125, 0.333] | individual, joint, latest, unchanged, lengths |
| repeat | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.167, 0.000] | none |
| grow | v30 | 32/48 | 15/24 | 17/24 | 11/24 | 0 / 0 / 0 | 0.271 [0.125, 0.417] | individual, joint, latest, unchanged, lengths |
| grow | candidate | 45/48 | 23/24 | 22/24 | 21/24 | 0 / 0 / 0 |  | lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.167, 0.000] | none |
| shrink | v30 | 32/48 | 15/24 | 17/24 | 11/24 | 0 / 0 / 0 | 0.271 [0.104, 0.438] | individual, joint, latest, unchanged, lengths |
| shrink | candidate | 45/48 | 23/24 | 22/24 | 21/24 | 0 / 0 / 0 |  | none |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.083 [-0.167, -0.014] | none |
| relations | v30 | 46/72 | 18/24 | 28/48 | 7/24 | 0 / 0 / 0 | 0.278 [0.153, 0.403] | individual, joint, latest, unchanged, lengths |
| relations | candidate | 66/72 | 24/24 | 42/48 | 18/24 | 0 / 0 / 0 |  | joint, unchanged |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| delay32 | v30 | 18/48 | 10/24 | 8/24 | 4/24 | 0 / 0 / 0 | 0.583 [0.396, 0.750] | individual, joint, latest, unchanged, lengths, retention |
| delay32 | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.083 [-0.250, 0.000] | none |
| delete | v30 | 17/24 | — | 17/24 | 17/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | individual, joint, unchanged, lengths |
| delete | candidate | 22/24 | — | 22/24 | 22/24 | 0 / 0 / 0 |  | lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.083 [-0.250, 0.000] | none |
| absent | v30 | 17/24 | — | 17/24 | 17/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | individual, joint, unchanged, lengths |
| absent | candidate | 22/24 | — | 22/24 | 22/24 | 0 / 0 / 0 |  | lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Candidate |
|---|---|---|---|
| 1 | 2/2 PASS | 2/2 PASS | 2/2 PASS |
| 2 | 4/4 PASS | 2/4 FAIL | 4/4 PASS |
| 4 | 8/8 PASS | 4/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 6/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 11/32 FAIL | 26/32 FAIL |
| 32 | 64/64 PASS | 31/64 FAIL | 59/64 PASS |
| 48 | 95/96 PASS | 32/96 FAIL | 86/96 FAIL |
| 61 | 120/122 PASS | 21/122 FAIL | 107/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 42/50 | 42/50 | 6 | 2 | 0 | 0 | 0 |
| v30 | 8 | 2/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 14/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 15/50 | 42/50 | 6 | 2 | 0 | 0 | 0 |
| candidate | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 24/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 44/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.208 [-0.388, -0.029] | 12/12 | 9/12 | 9/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.192 [0.175, 0.200] | 12/12 | 12/12 | 11/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 80.715 [77.762, 83.605] | 73.712 [70.731, 76.690] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.040 [0.288, 1.907] | -0.072 [-0.129, -0.026] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.612 [2.019, 5.591] | 1.984 [1.303, 2.775] |

## Panel and seed B/202

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| reverse | v30 | 35/48 | 17/24 | 18/24 | 13/24 | 0 / 0 / 0 | 0.229 [0.125, 0.333] | individual, joint, latest, unchanged, lengths |
| reverse | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| restore | v30 | 35/48 | 17/24 | 18/24 | 13/24 | 0 / 0 / 0 | 0.229 [0.125, 0.333] | individual, joint, latest, unchanged, lengths |
| restore | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.042 [-0.125, 0.000] | none |
| repeat | v30 | 35/48 | 17/24 | 18/24 | 13/24 | 0 / 0 / 0 | 0.229 [0.125, 0.333] | individual, joint, latest, unchanged, lengths |
| repeat | candidate | 46/48 | 24/24 | 22/24 | 22/24 | 0 / 0 / 0 |  | none |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.167, 0.000] | none |
| grow | v30 | 32/48 | 15/24 | 17/24 | 10/24 | 0 / 0 / 0 | 0.271 [0.146, 0.396] | individual, joint, latest, unchanged, lengths |
| grow | candidate | 45/48 | 23/24 | 22/24 | 21/24 | 0 / 0 / 0 |  | lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.167, 0.000] | none |
| shrink | v30 | 31/48 | 13/24 | 18/24 | 10/24 | 0 / 0 / 0 | 0.292 [0.167, 0.438] | individual, joint, latest, unchanged, lengths |
| shrink | candidate | 45/48 | 23/24 | 22/24 | 21/24 | 0 / 0 / 0 |  | none |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.069 [-0.139, -0.014] | none |
| relations | v30 | 43/72 | 17/24 | 26/48 | 7/24 | 0 / 0 / 0 | 0.333 [0.222, 0.444] | individual, joint, latest, unchanged, lengths |
| relations | candidate | 67/72 | 24/24 | 43/48 | 19/24 | 0 / 0 / 0 |  | joint, unchanged |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.062 [-0.167, 0.000] | none |
| delay32 | v30 | 18/48 | 8/24 | 10/24 | 2/24 | 0 / 0 / 0 | 0.562 [0.438, 0.688] | individual, joint, latest, unchanged, lengths, retention |
| delay32 | candidate | 45/48 | 23/24 | 22/24 | 21/24 | 0 / 0 / 0 |  | none |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.083 [-0.250, 0.000] | none |
| delete | v30 | 17/24 | — | 17/24 | 17/24 | 0 / 0 / 0 | 0.208 [0.042, 0.417] | individual, joint, unchanged, lengths |
| delete | candidate | 22/24 | — | 22/24 | 22/24 | 0 / 0 / 0 |  | lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.083 [-0.250, 0.000] | none |
| absent | v30 | 18/24 | — | 18/24 | 18/24 | 0 / 0 / 0 | 0.167 [0.000, 0.375] | individual, joint, unchanged, lengths |
| absent | candidate | 22/24 | — | 22/24 | 22/24 | 0 / 0 / 0 |  | lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | Candidate |
|---|---|---|---|
| 1 | 2/2 PASS | 2/2 PASS | 2/2 PASS |
| 2 | 4/4 PASS | 2/4 FAIL | 4/4 PASS |
| 4 | 8/8 PASS | 4/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 4/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 11/32 FAIL | 27/32 FAIL |
| 32 | 64/64 PASS | 32/64 FAIL | 59/64 PASS |
| 48 | 95/96 PASS | 35/96 FAIL | 85/96 FAIL |
| 61 | 121/122 PASS | 36/122 FAIL | 111/122 PASS |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 48/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v30 | 8 | 2/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 12/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 15/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 24/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 44/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.208 [-0.304, -0.117] | 12/12 | 8/12 | 9/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.171 [0.121, 0.200] | 12/12 | 12/12 | 11/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 71.670 [68.883, 74.332] | 60.657 [58.120, 63.143] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.019 [0.291, 1.843] | -0.071 [-0.127, -0.026] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.620 [2.025, 5.605] | 1.982 [1.319, 2.762] |
