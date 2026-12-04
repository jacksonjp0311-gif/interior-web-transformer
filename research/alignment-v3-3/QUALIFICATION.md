# v3.3.0 · Qualification ledger

**Primary FAIL** · Selected policy tangent. Reference coverage and historical sequence matches PASS. The five other readers are controls. Only the locked candidate may advance.

[Frozen thresholds](PREREGISTRATION.md) · [All endpoints, intervals and gates](results/seal/primary.json) · [Study results](RESULTS.md)

Each row below uses 12 independent base contexts or 32 prompts, conditional on the donor schedule. Seeds repeat the same examples. Differences are paired. Brackets show pointwise 95% percentile intervals. Only positive targets enter native counts. The control column groups swapped, disabled and reset hits in that order. The empty and reset outputs matched disabled, so they share its hit count. A positive stop signal or the four-token cap is required. No pooling can rescue a failed cell.

| Reader | Panel/seed | Roles | Revision | Capacity | Ordered | Repair suite | Automatic | Forced | Recomputed | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| v26 | A/201 | PASS | PASS | PASS | FAIL | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | A/202 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | B/201 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL |
| v26 | B/202 | PASS | PASS | PASS | FAIL | PASS | PASS | FAIL | FAIL | FAIL |
| v30 | A/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | A/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | B/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v30 | B/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| v32 | A/201 | PASS | FAIL | PASS | PASS | FAIL | PASS | FAIL | diagnostic | FAIL |
| v32 | A/202 | PASS | FAIL | PASS | PASS | FAIL | PASS | FAIL | diagnostic | FAIL |
| v32 | B/201 | PASS | PASS | FAIL | FAIL | PASS | PASS | FAIL | diagnostic | FAIL |
| v32 | B/202 | PASS | PASS | FAIL | FAIL | PASS | PASS | FAIL | diagnostic | FAIL |
| raw | A/201 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | diagnostic | FAIL |
| raw | A/202 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | diagnostic | FAIL |
| raw | B/201 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | diagnostic | FAIL |
| raw | B/202 | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | diagnostic | FAIL |
| shuffle | A/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| shuffle | A/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| shuffle | B/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| shuffle | B/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | A/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | A/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | B/201 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |
| candidate | B/202 | PASS | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | diagnostic | FAIL |

## Panel and seed A/201

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.521 [-0.667, -0.375] | none |
| reverse | v30 | 26/48 | 13/24 | 13/24 | 7/24 | 0 / 0 / 0 | -0.062 [-0.312, 0.188] | individual, joint, latest, unchanged, lengths, revision_gain |
| reverse | v32 | 43/48 | 20/24 | 23/24 | 19/24 | 0 / 0 / 0 | -0.417 [-0.583, -0.229] | joint, latest |
| reverse | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.521 [-0.667, -0.375] | none |
| reverse | shuffle | 7/48 | 2/24 | 5/24 | 1/24 | 0 / 0 / 0 | 0.333 [0.229, 0.438] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths, revision_gain |
| reverse | candidate | 23/48 | 10/24 | 13/24 | 7/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.708, -0.375] | none |
| restore | v30 | 26/48 | 13/24 | 13/24 | 7/24 | 0 / 0 / 0 | -0.083 [-0.333, 0.167] | individual, joint, latest, unchanged, lengths |
| restore | v32 | 44/48 | 21/24 | 23/24 | 20/24 | 0 / 0 / 0 | -0.458 [-0.604, -0.292] | latest |
| restore | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.708, -0.375] | none |
| restore | shuffle | 6/48 | 2/24 | 4/24 | 0/24 | 0 / 0 / 0 | 0.333 [0.208, 0.438] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| restore | candidate | 22/48 | 9/24 | 13/24 | 5/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.521 [-0.667, -0.375] | none |
| repeat | v30 | 26/48 | 13/24 | 13/24 | 7/24 | 0 / 0 / 0 | -0.062 [-0.312, 0.188] | individual, joint, latest, unchanged, lengths |
| repeat | v32 | 43/48 | 20/24 | 23/24 | 19/24 | 0 / 0 / 0 | -0.417 [-0.583, -0.229] | joint, latest |
| repeat | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.521 [-0.667, -0.375] | none |
| repeat | shuffle | 7/48 | 2/24 | 5/24 | 1/24 | 0 / 0 / 0 | 0.333 [0.229, 0.438] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| repeat | candidate | 23/48 | 10/24 | 13/24 | 7/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.604 [-0.708, -0.500] | none |
| grow | v30 | 28/48 | 14/24 | 14/24 | 9/24 | 0 / 0 / 0 | -0.188 [-0.396, 0.021] | individual, joint, latest, unchanged, lengths |
| grow | v32 | 45/48 | 22/24 | 23/24 | 21/24 | 0 / 0 / 0 | -0.542 [-0.667, -0.438] | none |
| grow | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.604 [-0.708, -0.500] | none |
| grow | shuffle | 5/48 | 0/24 | 5/24 | 0/24 | 0 / 0 / 0 | 0.292 [0.188, 0.396] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| grow | candidate | 19/48 | 6/24 | 13/24 | 3/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.604, -0.271] | none |
| shrink | v30 | 26/48 | 13/24 | 13/24 | 7/24 | 0 / 0 / 0 | 0.021 [-0.208, 0.250] | individual, joint, latest, unchanged, lengths |
| shrink | v32 | 45/48 | 22/24 | 23/24 | 21/24 | 0 / 0 / 0 | -0.375 [-0.562, -0.188] | none |
| shrink | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.604, -0.271] | none |
| shrink | shuffle | 8/48 | 3/24 | 5/24 | 1/24 | 0 / 0 / 0 | 0.396 [0.271, 0.500] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| shrink | candidate | 27/48 | 14/24 | 13/24 | 10/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.542 [-0.667, -0.431] | none |
| relations | v30 | 43/72 | 13/24 | 30/48 | 5/24 | 0 / 0 / 0 | -0.139 [-0.319, 0.028] | individual, joint, latest, unchanged, lengths |
| relations | v32 | 66/72 | 21/24 | 45/48 | 18/24 | 0 / 0 / 0 | -0.458 [-0.597, -0.319] | joint, latest |
| relations | raw | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.542 [-0.667, -0.431] | none |
| relations | shuffle | 9/72 | 2/24 | 7/48 | 0/24 | 0 / 0 / 0 | 0.333 [0.222, 0.431] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| relations | candidate | 33/72 | 10/24 | 23/48 | 2/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.396 [-0.521, -0.271] | none |
| delay32 | v30 | 12/48 | 4/24 | 8/24 | 1/24 | 0 / 0 / 0 | 0.354 [0.229, 0.479] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths, retention |
| delay32 | v32 | 42/48 | 20/24 | 22/24 | 18/24 | 0 / 0 / 0 | -0.271 [-0.438, -0.104] | joint, latest |
| delay32 | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.396 [-0.521, -0.271] | none |
| delay32 | shuffle | 6/48 | 2/24 | 4/24 | 0/24 | 0 / 0 / 0 | 0.479 [0.292, 0.646] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths, retention |
| delay32 | candidate | 29/48 | 14/24 | 15/24 | 9/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| delete | v30 | 14/24 | — | 14/24 | 14/24 | 0 / 0 / 0 | -0.042 [-0.333, 0.208] | individual, joint, unchanged, lengths |
| delete | v32 | 23/24 | — | 23/24 | 23/24 | 0 / 0 / 0 | -0.417 [-0.625, -0.208] | none |
| delete | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| delete | shuffle | 5/24 | — | 5/24 | 5/24 | 0 / 0 / 0 | 0.333 [0.208, 0.458] | individual, joint, swapped, empty, unchanged, lengths |
| delete | candidate | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| absent | v30 | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 | 0.000 [-0.250, 0.250] | individual, joint, unchanged, lengths |
| absent | v32 | 23/24 | — | 23/24 | 23/24 | 0 / 0 / 0 | -0.417 [-0.625, -0.208] | none |
| absent | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| absent | shuffle | 5/24 | — | 5/24 | 5/24 | 0 / 0 / 0 | 0.333 [0.208, 0.458] | individual, joint, swapped, empty, unchanged, lengths |
| absent | candidate | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | v3.2 | Raw | Shuffle | Candidate |
|---|---|---|---|---|---|---|
| 1 | 2/2 PASS | 1/2 FAIL | 2/2 PASS | 2/2 PASS | 1/2 FAIL | 2/2 PASS |
| 2 | 4/4 PASS | 2/4 FAIL | 4/4 PASS | 4/4 PASS | 2/4 FAIL | 4/4 PASS |
| 4 | 8/8 PASS | 5/8 FAIL | 8/8 PASS | 8/8 PASS | 2/8 FAIL | 6/8 FAIL |
| 8 | 16/16 PASS | 10/16 FAIL | 16/16 PASS | 16/16 PASS | 3/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 16/32 FAIL | 30/32 PASS | 32/32 PASS | 5/32 FAIL | 26/32 FAIL |
| 32 | 64/64 PASS | 25/64 FAIL | 62/64 PASS | 64/64 PASS | 12/64 FAIL | 53/64 FAIL |
| 48 | 96/96 PASS | 33/96 FAIL | 93/96 PASS | 96/96 PASS | 19/96 FAIL | 81/96 FAIL |
| 61 | 119/122 PASS | 24/122 FAIL | 116/122 PASS | 121/122 PASS | 24/122 FAIL | 106/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 48/50 | 48/50 | 0 | 2 | 0 | 0 | 0 |
| v30 | 8 | 4/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 12/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 8/50 | 48/50 | 0 | 2 | 0 | 0 | 0 |
| v32 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v32 | 32 | 24/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v32 | 61 | 47/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| raw | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| raw | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| raw | 61 | 47/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 8 | 0/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 32 | 0/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 61 | 3/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 3/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 15/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 32/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.183 [-0.325, -0.050] | 12/12 | 6/12 | 7/12 | 12/12 | 12/12 | 12/12 |
| v32 | 0.158 [0.112, 0.192] | 12/12 | 10/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| raw | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| shuffle | 0.008 [-0.029, 0.042] | 12/12 | 2/12 | 2/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.221 [0.087, 0.371] | 12/12 | 6/12 | 7/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 76.455 [74.418, 78.386] | 68.557 [66.623, 70.398] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.819 [0.371, 1.298] | -0.030 [-0.060, 0.001] |
| v32 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 5.183 [3.167, 7.339] | 2.067 [1.241, 2.980] |
| raw | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4.210 [2.080, 6.581] | 2.421 [1.466, 3.473] |
| shuffle | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.560 [0.533, 2.732] | 0.390 [-0.133, 0.989] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.101 [1.296, 5.129] | 1.209 [0.440, 2.063] |

## Panel and seed A/202

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.688, -0.396] | none |
| reverse | v30 | 29/48 | 14/24 | 15/24 | 9/24 | 0 / 0 / 0 | -0.146 [-0.396, 0.104] | individual, joint, latest, unchanged, lengths, revision_gain |
| reverse | v32 | 44/48 | 21/24 | 23/24 | 20/24 | 0 / 0 / 0 | -0.458 [-0.583, -0.292] | latest |
| reverse | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.688, -0.396] | none |
| reverse | shuffle | 7/48 | 2/24 | 5/24 | 1/24 | 0 / 0 / 0 | 0.312 [0.208, 0.417] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths, revision_gain |
| reverse | candidate | 22/48 | 9/24 | 13/24 | 7/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.396] | none |
| restore | v30 | 29/48 | 14/24 | 15/24 | 9/24 | 0 / 0 / 0 | -0.167 [-0.438, 0.104] | individual, joint, latest, unchanged, lengths |
| restore | v32 | 44/48 | 21/24 | 23/24 | 20/24 | 0 / 0 / 0 | -0.479 [-0.625, -0.292] | latest |
| restore | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.396] | none |
| restore | shuffle | 7/48 | 2/24 | 5/24 | 0/24 | 0 / 0 / 0 | 0.292 [0.188, 0.396] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| restore | candidate | 21/48 | 8/24 | 13/24 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.688, -0.396] | none |
| repeat | v30 | 29/48 | 14/24 | 15/24 | 9/24 | 0 / 0 / 0 | -0.146 [-0.396, 0.104] | individual, joint, latest, unchanged, lengths |
| repeat | v32 | 44/48 | 21/24 | 23/24 | 20/24 | 0 / 0 / 0 | -0.458 [-0.583, -0.292] | latest |
| repeat | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.688, -0.396] | none |
| repeat | shuffle | 7/48 | 2/24 | 5/24 | 1/24 | 0 / 0 / 0 | 0.312 [0.208, 0.417] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| repeat | candidate | 22/48 | 9/24 | 13/24 | 7/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.625 [-0.729, -0.521] | none |
| grow | v30 | 29/48 | 14/24 | 15/24 | 10/24 | 0 / 0 / 0 | -0.229 [-0.438, -0.021] | individual, joint, latest, unchanged, lengths |
| grow | v32 | 45/48 | 22/24 | 23/24 | 21/24 | 0 / 0 / 0 | -0.562 [-0.646, -0.479] | none |
| grow | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.625 [-0.729, -0.521] | none |
| grow | shuffle | 5/48 | 0/24 | 5/24 | 0/24 | 0 / 0 / 0 | 0.271 [0.188, 0.354] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| grow | candidate | 18/48 | 5/24 | 13/24 | 3/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.604, -0.271] | none |
| shrink | v30 | 28/48 | 13/24 | 15/24 | 8/24 | 0 / 0 / 0 | -0.021 [-0.271, 0.208] | individual, joint, latest, unchanged, lengths |
| shrink | v32 | 45/48 | 23/24 | 22/24 | 21/24 | 0 / 0 / 0 | -0.375 [-0.562, -0.188] | none |
| shrink | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.604, -0.271] | none |
| shrink | shuffle | 8/48 | 3/24 | 5/24 | 1/24 | 0 / 0 / 0 | 0.396 [0.271, 0.500] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| shrink | candidate | 27/48 | 14/24 | 13/24 | 11/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.542 [-0.639, -0.431] | none |
| relations | v30 | 45/72 | 14/24 | 31/48 | 7/24 | 0 / 0 / 0 | -0.167 [-0.319, 0.014] | individual, joint, latest, unchanged, lengths |
| relations | v32 | 67/72 | 21/24 | 46/48 | 19/24 | 0 / 0 / 0 | -0.472 [-0.583, -0.347] | joint, latest |
| relations | raw | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.542 [-0.639, -0.431] | none |
| relations | shuffle | 9/72 | 2/24 | 7/48 | 0/24 | 0 / 0 / 0 | 0.333 [0.236, 0.417] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| relations | candidate | 33/72 | 9/24 | 24/48 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.667, -0.396] | none |
| delay32 | v30 | 15/48 | 6/24 | 9/24 | 1/24 | 0 / 0 / 0 | 0.146 [-0.062, 0.375] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths, retention |
| delay32 | v32 | 42/48 | 20/24 | 22/24 | 18/24 | 0 / 0 / 0 | -0.417 [-0.562, -0.250] | joint, latest |
| delay32 | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.667, -0.396] | none |
| delay32 | shuffle | 5/48 | 2/24 | 3/24 | 0/24 | 0 / 0 / 0 | 0.354 [0.229, 0.479] | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths, retention |
| delay32 | candidate | 22/48 | 10/24 | 12/24 | 3/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, retention |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| delete | v30 | 15/24 | — | 15/24 | 15/24 | 0 / 0 / 0 | -0.083 [-0.375, 0.208] | individual, joint, unchanged, lengths |
| delete | v32 | 23/24 | — | 23/24 | 23/24 | 0 / 0 / 0 | -0.417 [-0.625, -0.208] | none |
| delete | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| delete | shuffle | 5/24 | — | 5/24 | 5/24 | 0 / 0 / 0 | 0.333 [0.208, 0.458] | individual, joint, swapped, empty, unchanged, lengths |
| delete | candidate | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| absent | v30 | 15/24 | — | 15/24 | 15/24 | 0 / 0 / 0 | -0.083 [-0.375, 0.208] | individual, joint, unchanged, lengths |
| absent | v32 | 23/24 | — | 23/24 | 23/24 | 0 / 0 / 0 | -0.417 [-0.625, -0.208] | none |
| absent | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.625, -0.292] | none |
| absent | shuffle | 5/24 | — | 5/24 | 5/24 | 0 / 0 / 0 | 0.333 [0.208, 0.458] | individual, joint, swapped, empty, unchanged, lengths |
| absent | candidate | 13/24 | — | 13/24 | 13/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | v3.2 | Raw | Shuffle | Candidate |
|---|---|---|---|---|---|---|
| 1 | 2/2 PASS | 1/2 FAIL | 2/2 PASS | 2/2 PASS | 1/2 FAIL | 2/2 PASS |
| 2 | 4/4 PASS | 1/4 FAIL | 4/4 PASS | 4/4 PASS | 2/4 FAIL | 4/4 PASS |
| 4 | 8/8 PASS | 5/8 FAIL | 8/8 PASS | 8/8 PASS | 2/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 8/16 FAIL | 16/16 PASS | 16/16 PASS | 4/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 16/32 FAIL | 30/32 PASS | 32/32 PASS | 5/32 FAIL | 29/32 PASS |
| 32 | 64/64 PASS | 33/64 FAIL | 62/64 PASS | 64/64 PASS | 7/64 FAIL | 50/64 FAIL |
| 48 | 94/96 PASS | 38/96 FAIL | 91/96 PASS | 94/96 PASS | 14/96 FAIL | 75/96 FAIL |
| 61 | 119/122 PASS | 36/122 FAIL | 114/122 PASS | 120/122 PASS | 13/122 FAIL | 88/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 50/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v30 | 8 | 4/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 7/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 18/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v32 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v32 | 32 | 24/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v32 | 61 | 47/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| raw | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| raw | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| raw | 61 | 50/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 8 | 0/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 32 | 0/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 61 | 2/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 3/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 12/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 22/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.171 [-0.267, -0.071] | 12/12 | 7/12 | 8/12 | 12/12 | 12/12 | 12/12 |
| v32 | 0.142 [0.083, 0.187] | 12/12 | 10/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| raw | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| shuffle | -0.013 [-0.054, 0.025] | 12/12 | 2/12 | 2/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.092 [-0.008, 0.192] | 12/12 | 5/12 | 7/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 69.891 [67.876, 71.806] | 58.417 [56.597, 60.232] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.869 [0.436, 1.328] | -0.031 [-0.063, 0.002] |
| v32 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 5.169 [3.164, 7.318] | 2.064 [1.243, 2.979] |
| raw | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4.103 [2.020, 6.446] | 2.404 [1.451, 3.460] |
| shuffle | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.475 [0.471, 2.628] | 0.390 [-0.138, 0.996] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2.988 [1.227, 4.981] | 1.184 [0.411, 2.040] |

## Panel and seed B/201

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| reverse | v30 | 36/48 | 16/24 | 20/24 | 15/24 | 0 / 0 / 0 | -0.312 [-0.521, -0.125] | individual, joint, latest, unchanged, lengths, revision_gain |
| reverse | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| reverse | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| reverse | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.417 [0.250, 0.604] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths, revision_gain |
| reverse | candidate | 21/48 | 9/24 | 12/24 | 5/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| restore | v30 | 36/48 | 16/24 | 20/24 | 15/24 | 0 / 0 / 0 | -0.312 [-0.521, -0.125] | individual, joint, latest, unchanged, lengths |
| restore | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| restore | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| restore | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.417 [0.250, 0.604] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| restore | candidate | 21/48 | 9/24 | 12/24 | 5/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| repeat | v30 | 36/48 | 16/24 | 20/24 | 15/24 | 0 / 0 / 0 | -0.312 [-0.521, -0.125] | individual, joint, latest, unchanged, lengths |
| repeat | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| repeat | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.729, -0.375] | none |
| repeat | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.417 [0.250, 0.604] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| repeat | candidate | 21/48 | 9/24 | 12/24 | 5/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.688 [-0.833, -0.542] | none |
| grow | v30 | 35/48 | 15/24 | 20/24 | 14/24 | 0 / 0 / 0 | -0.417 [-0.625, -0.208] | individual, joint, latest, unchanged, lengths |
| grow | v32 | 47/48 | 23/24 | 24/24 | 23/24 | 0 / 0 / 0 | -0.667 [-0.812, -0.521] | none |
| grow | raw | 47/48 | 23/24 | 24/24 | 23/24 | 0 / 0 / 0 | -0.667 [-0.812, -0.521] | none |
| grow | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.292 [0.146, 0.438] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| grow | candidate | 15/48 | 3/24 | 12/24 | 1/24 | 0 / 0 / 0 |  | individual, joint, latest, latest_swapped, latest_empty, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.625, -0.250] | none |
| shrink | v30 | 35/48 | 15/24 | 20/24 | 14/24 | 0 / 0 / 0 | -0.167 [-0.438, 0.104] | individual, joint, latest, unchanged, lengths |
| shrink | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.625, -0.250] | none |
| shrink | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.438 [-0.625, -0.250] | none |
| shrink | shuffle | 2/48 | 1/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.521 [0.354, 0.688] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| shrink | candidate | 27/48 | 15/24 | 12/24 | 9/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.528 [-0.681, -0.375] | none |
| relations | v30 | 50/72 | 15/24 | 35/48 | 13/24 | 0 / 0 / 0 | -0.222 [-0.431, -0.014] | individual, joint, latest, unchanged, lengths |
| relations | v32 | 70/72 | 24/24 | 46/48 | 22/24 | 0 / 0 / 0 | -0.500 [-0.653, -0.347] | none |
| relations | raw | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.528 [-0.681, -0.375] | none |
| relations | shuffle | 3/72 | 0/24 | 3/48 | 0/24 | 0 / 0 / 0 | 0.431 [0.278, 0.597] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| relations | candidate | 34/72 | 11/24 | 23/48 | 3/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.708, -0.417] | none |
| delay32 | v30 | 21/48 | 7/24 | 14/24 | 4/24 | 0 / 0 / 0 | 0.000 [-0.167, 0.167] | individual, joint, latest, unchanged, lengths, retention |
| delay32 | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.708, -0.417] | none |
| delay32 | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.562 [-0.708, -0.417] | none |
| delay32 | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.417 [0.271, 0.583] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| delay32 | candidate | 21/48 | 10/24 | 11/24 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.500 [-0.708, -0.292] | none |
| delete | v30 | 20/24 | — | 20/24 | 20/24 | 0 / 0 / 0 | -0.333 [-0.583, -0.083] | unchanged, lengths |
| delete | v32 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.500 [-0.708, -0.292] | none |
| delete | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.500 [-0.708, -0.292] | none |
| delete | shuffle | 1/24 | — | 1/24 | 1/24 | 0 / 0 / 0 | 0.458 [0.250, 0.667] | individual, joint, swapped, empty, unchanged, lengths |
| delete | candidate | 12/24 | — | 12/24 | 12/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.500 [-0.708, -0.292] | none |
| absent | v30 | 20/24 | — | 20/24 | 20/24 | 0 / 0 / 0 | -0.333 [-0.583, -0.083] | unchanged, lengths |
| absent | v32 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.500 [-0.708, -0.292] | none |
| absent | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.500 [-0.708, -0.292] | none |
| absent | shuffle | 1/24 | — | 1/24 | 1/24 | 0 / 0 / 0 | 0.458 [0.250, 0.667] | individual, joint, swapped, empty, unchanged, lengths |
| absent | candidate | 12/24 | — | 12/24 | 12/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | v3.2 | Raw | Shuffle | Candidate |
|---|---|---|---|---|---|---|
| 1 | 2/2 PASS | 0/2 FAIL | 2/2 PASS | 2/2 PASS | 0/2 FAIL | 2/2 PASS |
| 2 | 4/4 PASS | 1/4 FAIL | 4/4 PASS | 4/4 PASS | 1/4 FAIL | 4/4 PASS |
| 4 | 8/8 PASS | 2/8 FAIL | 7/8 FAIL | 8/8 PASS | 2/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 6/16 FAIL | 14/16 FAIL | 16/16 PASS | 5/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 17/32 FAIL | 27/32 FAIL | 32/32 PASS | 12/32 FAIL | 28/32 FAIL |
| 32 | 64/64 PASS | 25/64 FAIL | 56/64 FAIL | 63/64 PASS | 16/64 FAIL | 50/64 FAIL |
| 48 | 96/96 PASS | 21/96 FAIL | 80/96 FAIL | 91/96 PASS | 24/96 FAIL | 76/96 FAIL |
| 61 | 116/122 PASS | 21/122 FAIL | 102/122 FAIL | 118/122 PASS | 29/122 FAIL | 101/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 50/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v30 | 8 | 3/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 15/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 9/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| v32 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v32 | 32 | 23/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v32 | 61 | 43/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| raw | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| raw | 32 | 25/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| raw | 61 | 45/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 8 | 0/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 32 | 1/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 61 | 3/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 4/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 11/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 26/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.163 [-0.317, -0.029] | 12/12 | 8/12 | 10/12 | 12/12 | 12/12 | 12/12 |
| v32 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| raw | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| shuffle | 0.004 [0.000, 0.012] | 12/12 | 0/12 | 0/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.087 [0.017, 0.158] | 12/12 | 5/12 | 6/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 74.074 [71.390, 76.770] | 68.222 [66.025, 70.401] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.016 [1.288, 5.056] | -0.070 [-0.146, -0.020] |
| v32 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.325 [1.871, 4.910] | 2.008 [1.345, 2.770] |
| raw | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.609 [0.725, 2.590] | 1.884 [1.206, 2.676] |
| shuffle | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.330 [0.017, 0.636] | 0.435 [0.022, 0.855] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.933 [0.374, 1.568] | 0.852 [0.288, 1.471] |

## Panel and seed B/202

The paired column gives candidate minus the named baseline’s exact accuracy, in proportions. Each reference row shows its paired comparison. Failed checks retain the original scorer names. A dash means no latest target on this task.

| Task | Reader | Exact | Latest | Unchanged | Joint | Swapped / disabled / reset | Paired difference | Failed checks |
|---|---|---|---|---|---|---|---|---|
| reverse | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| reverse | v30 | 36/48 | 16/24 | 20/24 | 16/24 | 0 / 0 / 0 | -0.333 [-0.542, -0.125] | individual, joint, latest, unchanged, lengths, revision_gain |
| reverse | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| reverse | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| reverse | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.396 [0.250, 0.562] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths, revision_gain |
| reverse | candidate | 20/48 | 9/24 | 11/24 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, revision_gain |
| restore | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| restore | v30 | 36/48 | 16/24 | 20/24 | 16/24 | 0 / 0 / 0 | -0.333 [-0.542, -0.125] | individual, joint, latest, unchanged, lengths |
| restore | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| restore | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| restore | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.396 [0.250, 0.562] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| restore | candidate | 20/48 | 9/24 | 11/24 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| repeat | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| repeat | v30 | 36/48 | 16/24 | 20/24 | 16/24 | 0 / 0 / 0 | -0.333 [-0.542, -0.125] | individual, joint, latest, unchanged, lengths |
| repeat | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| repeat | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.583 [-0.729, -0.417] | none |
| repeat | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.396 [0.250, 0.562] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| repeat | candidate | 20/48 | 9/24 | 11/24 | 4/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| grow | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.688 [-0.812, -0.583] | none |
| grow | v30 | 37/48 | 17/24 | 20/24 | 16/24 | 0 / 0 / 0 | -0.458 [-0.646, -0.250] | individual, joint, latest, unchanged, lengths |
| grow | v32 | 47/48 | 23/24 | 24/24 | 23/24 | 0 / 0 / 0 | -0.667 [-0.792, -0.542] | none |
| grow | raw | 47/48 | 23/24 | 24/24 | 23/24 | 0 / 0 / 0 | -0.667 [-0.792, -0.542] | none |
| grow | shuffle | 1/48 | 0/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.292 [0.188, 0.396] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| grow | candidate | 15/48 | 4/24 | 11/24 | 1/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| shrink | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.604, -0.292] | none |
| shrink | v30 | 33/48 | 13/24 | 20/24 | 13/24 | 0 / 0 / 0 | -0.146 [-0.375, 0.083] | individual, joint, latest, unchanged, lengths |
| shrink | v32 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.604, -0.292] | none |
| shrink | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.458 [-0.604, -0.292] | none |
| shrink | shuffle | 2/48 | 1/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.500 [0.375, 0.646] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| shrink | candidate | 26/48 | 15/24 | 11/24 | 8/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| relations | v26 | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.556 [-0.708, -0.417] | none |
| relations | v30 | 52/72 | 16/24 | 36/48 | 13/24 | 0 / 0 / 0 | -0.278 [-0.472, -0.083] | individual, joint, latest, unchanged, lengths |
| relations | v32 | 70/72 | 24/24 | 46/48 | 22/24 | 0 / 0 / 0 | -0.528 [-0.667, -0.389] | none |
| relations | raw | 72/72 | 24/24 | 48/48 | 24/24 | 0 / 0 / 0 | -0.556 [-0.708, -0.417] | none |
| relations | shuffle | 2/72 | 0/24 | 2/48 | 0/24 | 0 / 0 / 0 | 0.417 [0.278, 0.569] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths |
| relations | candidate | 32/72 | 10/24 | 22/48 | 2/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths |
| delay32 | v26 | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.625 [-0.771, -0.479] | none |
| delay32 | v30 | 23/48 | 8/24 | 15/24 | 3/24 | 0 / 0 / 0 | -0.104 [-0.208, 0.000] | individual, joint, latest, unchanged, lengths, retention |
| delay32 | v32 | 47/48 | 24/24 | 23/24 | 23/24 | 0 / 0 / 0 | -0.604 [-0.750, -0.458] | none |
| delay32 | raw | 48/48 | 24/24 | 24/24 | 24/24 | 0 / 0 / 0 | -0.625 [-0.771, -0.479] | none |
| delay32 | shuffle | 2/48 | 1/24 | 1/24 | 0/24 | 0 / 0 / 0 | 0.333 [0.188, 0.479] | individual, joint, swapped, empty, latest, latest_swapped, latest_empty, unchanged, lengths, retention |
| delay32 | candidate | 18/48 | 7/24 | 11/24 | 3/24 | 0 / 0 / 0 |  | individual, joint, latest, unchanged, lengths, retention |
| delete | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.750, -0.333] | none |
| delete | v30 | 20/24 | — | 20/24 | 20/24 | 0 / 0 / 0 | -0.375 [-0.625, -0.125] | unchanged, lengths |
| delete | v32 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.750, -0.333] | none |
| delete | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.750, -0.333] | none |
| delete | shuffle | 1/24 | — | 1/24 | 1/24 | 0 / 0 / 0 | 0.417 [0.208, 0.625] | individual, joint, swapped, empty, unchanged, lengths |
| delete | candidate | 11/24 | — | 11/24 | 11/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |
| absent | v26 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.750, -0.333] | none |
| absent | v30 | 20/24 | — | 20/24 | 20/24 | 0 / 0 / 0 | -0.375 [-0.625, -0.125] | unchanged, lengths |
| absent | v32 | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.750, -0.333] | none |
| absent | raw | 24/24 | — | 24/24 | 24/24 | 0 / 0 / 0 | -0.542 [-0.750, -0.333] | none |
| absent | shuffle | 1/24 | — | 1/24 | 1/24 | 0 / 0 / 0 | 0.417 [0.208, 0.625] | individual, joint, swapped, empty, unchanged, lengths |
| absent | candidate | 11/24 | — | 11/24 | 11/24 | 0 / 0 / 0 |  | individual, joint, unchanged, lengths |

### Load and interference

One nested competitor pool per panel. Both assignments query every slot. The paired retention statistic is delayed exact accuracy minus 0.8 times immediate accuracy.

| Slots | B_gate | v3.0 | v3.2 | Raw | Shuffle | Candidate |
|---|---|---|---|---|---|---|
| 1 | 2/2 PASS | 0/2 FAIL | 2/2 PASS | 2/2 PASS | 0/2 FAIL | 2/2 PASS |
| 2 | 4/4 PASS | 1/4 FAIL | 4/4 PASS | 4/4 PASS | 1/4 FAIL | 4/4 PASS |
| 4 | 8/8 PASS | 1/8 FAIL | 7/8 FAIL | 8/8 PASS | 2/8 FAIL | 7/8 FAIL |
| 8 | 16/16 PASS | 5/16 FAIL | 14/16 FAIL | 16/16 PASS | 5/16 FAIL | 14/16 FAIL |
| 16 | 32/32 PASS | 13/32 FAIL | 26/32 FAIL | 32/32 PASS | 11/32 FAIL | 28/32 FAIL |
| 32 | 64/64 PASS | 24/64 FAIL | 55/64 FAIL | 64/64 PASS | 13/64 FAIL | 54/64 FAIL |
| 48 | 96/96 PASS | 26/96 FAIL | 80/96 FAIL | 95/96 PASS | 26/96 FAIL | 77/96 FAIL |
| 61 | 122/122 PASS | 29/122 FAIL | 106/122 FAIL | 119/122 PASS | 22/122 FAIL | 90/122 FAIL |

### Ordered values

The end column counts a legal end at the target length. The candidate uses next-ordinal validity and the hard cap. Intervals are unavailable for a single shared pool.

| Reader | Slots | Exact | End | Premature | Overrun | Swapped | Empty | Reset |
|---|---|---|---|---|---|---|---|---|
| v26 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v26 | 32 | 26/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v26 | 61 | 46/50 | 46/50 | 0 | 4 | 0 | 0 | 0 |
| v30 | 8 | 2/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v30 | 32 | 16/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v30 | 61 | 17/50 | 46/50 | 0 | 4 | 0 | 0 | 0 |
| v32 | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| v32 | 32 | 23/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| v32 | 61 | 43/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| raw | 8 | 6/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| raw | 32 | 25/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| raw | 61 | 49/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 8 | 0/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 32 | 1/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| shuffle | 61 | 5/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |
| candidate | 8 | 2/6 | 6/6 | 0 | 0 | 0 | 0 | 0 |
| candidate | 32 | 10/26 | 26/26 | 0 | 0 | 0 | 0 | 0 |
| candidate | 61 | 21/50 | 50/50 | 0 | 0 | 0 | 0 | 0 |

| Reader | Retention | Quarantined | Repair recalled | Unrelated recalled | Ambiguous inactive | Irrelevant inactive | Wrong relation inactive |
|---|---|---|---|---|---|---|---|
| v26 | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| v30 | -0.121 [-0.221, -0.013] | 12/12 | 8/12 | 10/12 | 12/12 | 12/12 | 12/12 |
| v32 | 0.179 [0.137, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| raw | 0.200 [0.200, 0.200] | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| shuffle | 0.025 [-0.033, 0.088] | 12/12 | 0/12 | 0/12 | 12/12 | 12/12 | 12/12 |
| candidate | 0.042 [-0.050, 0.154] | 12/12 | 5/12 | 6/12 | 12/12 | 12/12 | 12/12 |

### Ordinary language

Excess next-token loss in nats relative to the same unassisted prompt. The 0.25 threshold applies to the upper endpoint.

| Reader | Fresh | Carried | Forced | Recomputed |
|---|---|---|---|---|
| v26 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 66.113 [63.035, 69.195] | 57.355 [55.133, 59.497] |
| v30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2.942 [1.214, 4.974] | -0.070 [-0.147, -0.019] |
| v32 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.325 [1.867, 4.907] | 2.000 [1.341, 2.755] |
| raw | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.563 [0.707, 2.506] | 1.828 [1.191, 2.569] |
| shuffle | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.307 [0.002, 0.602] | 0.429 [0.023, 0.844] |
| candidate | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.894 [0.369, 1.480] | 0.769 [0.262, 1.317] |
