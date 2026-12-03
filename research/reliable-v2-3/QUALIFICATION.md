# v2.3 native recall qualification

**HOLD.** Development selected `w4_region`. Its opposite-distillation comparator was `w4_plain`. At least one preregistered gate failed.

The independent replay checked 16,128 reader trials, 224 complete reader cells, 120 ordinary-history trials and 1,024 language observations. Each panel supplied 24 contexts. Both fitted seeds saw the same contexts within each panel. Unrestricted recall uses the winning token among 248,320. The 32-way score reranks the same logits within the listed candidates. [Raw native predictions](results/seal/qualification.jsonl.gz) · [Numerical results](results/seal/summary.json)

## Primary decisions

Each fraction counts passing conditions among the measured conditions to which that gate applies. Immediate unrestricted accuracy must reach 80% and delayed accuracy 65%. The lower bound for delayed accuracy minus 0.8 times immediate accuracy must reach zero. Both correct-minus-swapped and correct-minus-zero lower bounds must exceed zero. Crossed cases also require at least 80% joint accuracy and a positive lower bound for the signed crossed interaction D. The final column includes language. [Preregistration](PREREGISTRATION.md)

| Panel | Seed | Immediate | Delayed | Retention | Bank gains | Joint and D | All applicable | Language | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 201 | 0/2 | 0/12 | 11/12 | 14/14 | 0/7 | 0/14 | Pass | Fail |
| A | 202 | 0/2 | 0/12 | 11/12 | 14/14 | 0/7 | 0/14 | Pass | Fail |
| B | 201 | 0/2 | 0/12 | 12/12 | 14/14 | 0/7 | 0/14 | Pass | Fail |
| B | 202 | 0/2 | 0/12 | 11/12 | 14/14 | 0/7 | 0/14 | Pass | Fail |
| Both panels | Both fits | 0/8 | 0/48 | 45/48 | 56/56 | 0/28 | 0/56 | — | HOLD |

## Crossed recall

Joint recall requires both answers from the same stored assignment. Each context contributes two assignments and four individual answers. The v2.2 comparison uses its deployed reader on these fresh streams.

| Panel | Seed | Writes | Selected native | Selected 32-way | Joint native | Joint 32-way | Opposite joint native | v2.2 joint native |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 201 | Immediate | 36/96 | 96/96 | 8/48 | 48/48 | 4/48 | 6/48 |
| A | 201 | 32 competing | 36/96 | 96/96 | 9/48 | 48/48 | 3/48 | 5/48 |
| A | 202 | Immediate | 41/96 | 96/96 | 12/48 | 48/48 | 12/48 | 8/48 |
| A | 202 | 32 competing | 42/96 | 96/96 | 13/48 | 48/48 | 12/48 | 7/48 |
| B | 201 | Immediate | 52/96 | 94/96 | 13/48 | 46/48 | 15/48 | 16/48 |
| B | 201 | 32 competing | 51/96 | 94/96 | 13/48 | 46/48 | 15/48 | 16/48 |
| B | 202 | Immediate | 52/96 | 96/96 | 11/48 | 48/48 | 14/48 | 14/48 |
| B | 202 | 32 competing | 52/96 | 96/96 | 11/48 | 48/48 | 16/48 | 14/48 |

## Paired changes

The comparisons use selected minus comparator on reciprocal assignments from the same context. Counts below summarize pointwise 95% intervals conditional on panel and fit. A higher or lower interval lies wholly above or below zero. Intervals were computed with 10,000 paired resamples of whole contexts. The classifications do not adjust for multiple comparisons.

| Endpoint | Comparator | Higher | Lower | Includes zero | Measured cells |
| --- | --- | --- | --- | --- | --- |
| Individual | Direct v2.2 D | 0 | 2 | 54 | 56 |
| Individual | Opposite distillation | 0 | 0 | 56 | 56 |
| Joint | Direct v2.2 D | 1 | 1 | 26 | 28 |
| Joint | Opposite distillation | 4 | 2 | 22 | 28 |

<details><summary>Panel A, seed 201. Paired unrestricted changes in percentage points [95% interval]</summary>

| Facts / delay / writes | Individual vs v2.2 | Individual vs opposite | Joint vs v2.2 | Joint vs opposite |
| --- | --- | --- | --- | --- |
| 1 / 0 / immediate | -4.2 [-14.6, +6.2] | +2.1 [-8.3, +12.5] | — | — |
| 1 / 2 / competing | -6.2 [-14.6, +2.1] | +2.1 [-10.4, +14.6] | — | — |
| 1 / 2 / unrelated | -4.2 [-14.6, +6.2] | +2.1 [-8.3, +12.5] | — | — |
| 1 / 8 / competing | -8.3 [-16.7, -2.1] | 0.0 [-10.4, +12.5] | — | — |
| 1 / 8 / unrelated | -4.2 [-12.5, +4.2] | +4.2 [-6.3, +14.6] | — | — |
| 1 / 32 / competing | -2.1 [-10.4, +6.2] | +6.2 [-6.2, +18.8] | — | — |
| 1 / 32 / unrelated | -4.2 [-12.5, +4.2] | +6.2 [-6.2, +18.8] | — | — |
| 2 / 0 / immediate | 0.0 [-8.3, +8.3] | +4.2 [-5.2, +13.5] | +4.2 [-4.2, +14.6] | +8.3 [-2.1, +20.8] |
| 2 / 2 / competing | -2.1 [-10.4, +6.2] | +4.2 [-6.2, +14.6] | +2.1 [-4.2, +8.3] | +10.4 [0.0, +22.9] |
| 2 / 2 / unrelated | +2.1 [-7.3, +11.5] | +8.3 [-1.0, +17.7] | +8.3 [-2.1, +20.8] | +14.6 [+2.1, +29.2] |
| 2 / 8 / competing | -2.1 [-10.4, +7.3] | +3.1 [-7.3, +13.5] | +4.2 [-4.2, +14.6] | +8.3 [0.0, +18.8] |
| 2 / 8 / unrelated | 0.0 [-8.3, +8.3] | +5.2 [-4.2, +14.6] | +8.3 [0.0, +18.8] | +12.5 [+2.1, +25.0] |
| 2 / 32 / competing | +1.0 [-8.3, +11.5] | +5.2 [-5.2, +15.6] | +8.3 [-2.1, +20.8] | +12.5 [+2.1, +25.0] |
| 2 / 32 / unrelated | +1.0 [-7.3, +10.4] | +7.3 [-2.1, +16.7] | +6.2 [-4.2, +18.8] | +14.6 [+2.1, +29.2] |

</details>

<details><summary>Panel A, seed 202. Paired unrestricted changes in percentage points [95% interval]</summary>

| Facts / delay / writes | Individual vs v2.2 | Individual vs opposite | Joint vs v2.2 | Joint vs opposite |
| --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 0.0 [-10.4, +10.4] | +2.1 [0.0, +6.2] | — | — |
| 1 / 2 / competing | -4.2 [-14.6, +6.2] | -2.1 [-8.3, +4.2] | — | — |
| 1 / 2 / unrelated | 0.0 [-8.3, +8.3] | 0.0 [0.0, 0.0] | — | — |
| 1 / 8 / competing | 0.0 [-8.3, +8.3] | +4.2 [-4.2, +12.5] | — | — |
| 1 / 8 / unrelated | -2.1 [-10.4, +6.2] | +4.2 [0.0, +10.4] | — | — |
| 1 / 32 / competing | -2.1 [-10.4, +6.2] | +2.1 [0.0, +6.2] | — | — |
| 1 / 32 / unrelated | -2.1 [-10.4, +6.2] | 0.0 [0.0, 0.0] | — | — |
| 2 / 0 / immediate | 0.0 [-6.2, +6.2] | 0.0 [-3.1, +3.1] | +8.3 [0.0, +18.8] | 0.0 [0.0, 0.0] |
| 2 / 2 / competing | -1.0 [-7.3, +6.2] | -1.0 [-4.2, +2.1] | +8.3 [0.0, +18.8] | -2.1 [-6.2, 0.0] |
| 2 / 2 / unrelated | +2.1 [-3.1, +8.3] | 0.0 [-3.1, +3.1] | +8.3 [0.0, +18.8] | +2.1 [0.0, +6.2] |
| 2 / 8 / competing | +1.0 [-6.2, +8.3] | 0.0 [-5.2, +5.2] | +10.4 [0.0, +22.9] | +2.1 [-4.2, +8.3] |
| 2 / 8 / unrelated | +1.0 [-5.2, +7.3] | +1.0 [0.0, +3.1] | +6.2 [0.0, +16.7] | 0.0 [0.0, 0.0] |
| 2 / 32 / competing | +4.2 [-3.1, +11.5] | +1.0 [-2.1, +4.2] | +12.5 [+2.1, +25.0] | +2.1 [0.0, +6.2] |
| 2 / 32 / unrelated | +1.0 [-5.2, +7.3] | -1.0 [-3.1, 0.0] | +6.2 [0.0, +16.7] | 0.0 [0.0, 0.0] |

</details>

<details><summary>Panel B, seed 201. Paired unrestricted changes in percentage points [95% interval]</summary>

| Facts / delay / writes | Individual vs v2.2 | Individual vs opposite | Joint vs v2.2 | Joint vs opposite |
| --- | --- | --- | --- | --- |
| 1 / 0 / immediate | -2.1 [-10.4, +4.2] | 0.0 [-8.3, +8.3] | — | — |
| 1 / 2 / competing | -2.1 [-10.4, +4.2] | 0.0 [-8.3, +8.3] | — | — |
| 1 / 2 / unrelated | -4.2 [-12.5, +4.2] | -2.1 [-10.4, +4.2] | — | — |
| 1 / 8 / competing | -8.3 [-16.7, -2.1] | -6.2 [-14.6, +2.1] | — | — |
| 1 / 8 / unrelated | -4.2 [-12.5, +4.2] | 0.0 [-8.3, +8.3] | — | — |
| 1 / 32 / competing | -4.2 [-12.5, +4.2] | -2.1 [-10.4, +6.2] | — | — |
| 1 / 32 / unrelated | -2.1 [-10.4, +4.2] | +2.1 [-6.2, +10.4] | — | — |
| 2 / 0 / immediate | -3.1 [-9.4, +3.1] | -1.0 [-7.3, +5.2] | -6.2 [-14.6, +2.1] | -4.2 [-14.6, +6.2] |
| 2 / 2 / competing | -4.2 [-11.5, +2.1] | -1.0 [-7.3, +5.2] | -8.3 [-20.8, +2.1] | -4.2 [-14.6, +6.2] |
| 2 / 2 / unrelated | -3.1 [-8.3, +2.1] | -1.0 [-7.3, +5.2] | -6.2 [-12.5, 0.0] | -4.2 [-14.6, +6.2] |
| 2 / 8 / competing | -4.2 [-12.5, +3.1] | -2.1 [-9.4, +4.2] | -6.2 [-18.8, +4.2] | -2.1 [-12.5, +8.3] |
| 2 / 8 / unrelated | -2.1 [-8.3, +3.1] | +2.1 [-5.2, +9.4] | -6.2 [-14.6, +2.1] | -2.1 [-10.4, +6.2] |
| 2 / 32 / competing | -4.2 [-12.5, +3.1] | -2.1 [-9.4, +5.2] | -6.2 [-16.7, +4.2] | -4.2 [-14.6, +6.2] |
| 2 / 32 / unrelated | -1.0 [-8.3, +6.2] | +4.2 [-4.2, +12.5] | -6.2 [-18.8, +4.2] | -2.1 [-14.6, +8.3] |

</details>

<details><summary>Panel B, seed 202. Paired unrestricted changes in percentage points [95% interval]</summary>

| Facts / delay / writes | Individual vs v2.2 | Individual vs opposite | Joint vs v2.2 | Joint vs opposite |
| --- | --- | --- | --- | --- |
| 1 / 0 / immediate | -4.2 [-14.6, +6.2] | -6.2 [-14.6, +2.1] | — | — |
| 1 / 2 / competing | +6.2 [-4.2, +16.7] | -6.2 [-16.7, +4.2] | — | — |
| 1 / 2 / unrelated | -2.1 [-14.6, +10.4] | -6.2 [-16.7, +4.2] | — | — |
| 1 / 8 / competing | +2.1 [-10.4, +14.6] | -4.2 [-16.7, +10.4] | — | — |
| 1 / 8 / unrelated | 0.0 [-12.5, +12.5] | -4.2 [-14.6, +6.2] | — | — |
| 1 / 32 / competing | +2.1 [-6.2, +10.4] | -6.2 [-14.6, +2.1] | — | — |
| 1 / 32 / unrelated | +4.2 [-4.2, +12.5] | 0.0 [-8.3, +8.3] | — | — |
| 2 / 0 / immediate | +3.1 [-7.3, +13.5] | -2.1 [-10.4, +6.2] | -6.2 [-20.8, +8.3] | -6.2 [-20.8, +8.3] |
| 2 / 2 / competing | +7.3 [-3.1, +17.7] | -5.2 [-13.5, +3.1] | 0.0 [-14.6, +12.6] | -12.5 [-27.1, +2.1] |
| 2 / 2 / unrelated | -2.1 [-14.6, +10.4] | -8.3 [-18.7, +1.0] | -14.6 [-29.2, -2.1] | -16.7 [-33.3, -2.1] |
| 2 / 8 / competing | +3.1 [-8.3, +15.6] | -4.2 [-14.6, +8.3] | -6.2 [-25.0, +12.5] | -12.5 [-29.2, +4.2] |
| 2 / 8 / unrelated | 0.0 [-12.5, +12.5] | -6.2 [-16.7, +4.2] | -14.6 [-31.2, 0.0] | -16.7 [-31.2, -4.2] |
| 2 / 32 / competing | +3.1 [-8.3, +14.6] | -4.2 [-13.5, +5.2] | -6.2 [-22.9, +10.4] | -10.4 [-25.0, +2.1] |
| 2 / 32 / unrelated | +2.1 [-9.4, +13.5] | -2.1 [-11.5, +8.3] | -10.4 [-27.1, +4.2] | -10.4 [-25.0, +2.1] |

</details>

## All readouts and state controls

Each readout column gives unrestricted / 32-way correct answers out of N on its own bank. The selected reader also receives the reciprocal bank, zero bank and disabled injection on identical queries. The independently verified matched storage diagnostics and exact initialization parity cover the archived fields. Rows use the same denominator for all readouts and bank interventions.

<details><summary>Panel A, seed 201. All matched counts</summary>

| Facts / delay / writes | N | Selected | Opposite | Initialized | Direct v2.2 | Swapped | Zero | Disabled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 48 | 17 / 48 | 16 / 48 | 19 / 48 | 19 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / competing | 48 | 17 / 48 | 16 / 48 | 20 / 48 | 20 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / unrelated | 48 | 17 / 48 | 16 / 48 | 19 / 48 | 19 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / competing | 48 | 16 / 48 | 16 / 48 | 20 / 48 | 20 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / unrelated | 48 | 17 / 47 | 15 / 48 | 19 / 48 | 19 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / competing | 48 | 18 / 48 | 15 / 48 | 19 / 48 | 19 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / unrelated | 48 | 18 / 47 | 15 / 48 | 20 / 48 | 20 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 2 / 0 / immediate | 96 | 36 / 96 | 32 / 96 | 36 / 95 | 36 / 95 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / competing | 96 | 35 / 96 | 31 / 96 | 37 / 96 | 37 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / unrelated | 96 | 37 / 95 | 29 / 96 | 35 / 96 | 35 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / competing | 96 | 35 / 96 | 32 / 96 | 37 / 96 | 37 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / unrelated | 96 | 35 / 94 | 30 / 96 | 35 / 96 | 35 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / competing | 96 | 36 / 96 | 31 / 96 | 35 / 95 | 35 / 95 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / unrelated | 96 | 37 / 95 | 30 / 96 | 36 / 95 | 36 / 95 | 0 / 0 | 0 / 2 | 0 / 2 |

</details>

<details><summary>Panel A, seed 202. All matched counts</summary>

| Facts / delay / writes | N | Selected | Opposite | Initialized | Direct v2.2 | Swapped | Zero | Disabled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 48 | 22 / 48 | 21 / 48 | 22 / 48 | 22 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / competing | 48 | 20 / 48 | 21 / 48 | 22 / 47 | 22 / 47 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / unrelated | 48 | 22 / 48 | 22 / 48 | 22 / 48 | 22 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / competing | 48 | 23 / 48 | 21 / 48 | 23 / 47 | 23 / 47 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / unrelated | 48 | 22 / 48 | 20 / 48 | 23 / 48 | 23 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / competing | 48 | 22 / 48 | 21 / 48 | 23 / 48 | 23 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / unrelated | 48 | 22 / 48 | 22 / 48 | 23 / 48 | 23 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 2 / 0 / immediate | 96 | 41 / 96 | 41 / 96 | 41 / 96 | 41 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / competing | 96 | 39 / 96 | 40 / 96 | 40 / 96 | 40 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / unrelated | 96 | 42 / 96 | 42 / 96 | 40 / 96 | 40 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / competing | 96 | 41 / 96 | 41 / 96 | 40 / 93 | 40 / 93 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / unrelated | 96 | 41 / 96 | 40 / 96 | 40 / 95 | 40 / 95 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / competing | 96 | 42 / 96 | 41 / 96 | 38 / 94 | 38 / 94 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / unrelated | 96 | 41 / 96 | 42 / 96 | 40 / 96 | 40 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |

</details>

<details><summary>Panel B, seed 201. All matched counts</summary>

| Facts / delay / writes | N | Selected | Opposite | Initialized | Direct v2.2 | Swapped | Zero | Disabled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 48 | 28 / 47 | 28 / 48 | 29 / 48 | 29 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / competing | 48 | 28 / 47 | 28 / 48 | 29 / 48 | 29 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / unrelated | 48 | 27 / 47 | 28 / 48 | 29 / 48 | 29 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / competing | 48 | 26 / 47 | 29 / 48 | 30 / 48 | 30 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / unrelated | 48 | 27 / 47 | 27 / 48 | 29 / 48 | 29 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / competing | 48 | 27 / 47 | 28 / 48 | 29 / 48 | 29 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / unrelated | 48 | 28 / 46 | 27 / 48 | 29 / 48 | 29 / 48 | 0 / 0 | 0 / 1 | 0 / 1 |
| 2 / 0 / immediate | 96 | 52 / 94 | 53 / 96 | 55 / 96 | 55 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / competing | 96 | 52 / 94 | 53 / 96 | 56 / 96 | 56 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / unrelated | 96 | 52 / 94 | 53 / 96 | 55 / 96 | 55 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / competing | 96 | 52 / 94 | 54 / 96 | 56 / 96 | 56 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / unrelated | 96 | 53 / 94 | 51 / 96 | 55 / 96 | 55 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / competing | 96 | 51 / 94 | 53 / 96 | 55 / 96 | 55 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / unrelated | 96 | 54 / 94 | 50 / 96 | 55 / 96 | 55 / 96 | 0 / 0 | 0 / 2 | 0 / 2 |

</details>

<details><summary>Panel B, seed 202. All matched counts</summary>

| Facts / delay / writes | N | Selected | Opposite | Initialized | Direct v2.2 | Swapped | Zero | Disabled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 48 | 25 / 48 | 28 / 48 | 27 / 47 | 27 / 47 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / competing | 48 | 27 / 48 | 30 / 48 | 24 / 46 | 24 / 46 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 2 / unrelated | 48 | 23 / 48 | 26 / 48 | 24 / 47 | 24 / 47 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / competing | 48 | 27 / 48 | 29 / 48 | 26 / 46 | 26 / 46 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 8 / unrelated | 48 | 25 / 48 | 27 / 48 | 25 / 47 | 25 / 47 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / competing | 48 | 27 / 48 | 30 / 48 | 26 / 46 | 26 / 46 | 0 / 0 | 0 / 1 | 0 / 1 |
| 1 / 32 / unrelated | 48 | 29 / 48 | 29 / 48 | 27 / 46 | 27 / 46 | 0 / 0 | 0 / 1 | 0 / 1 |
| 2 / 0 / immediate | 96 | 52 / 96 | 54 / 96 | 49 / 94 | 49 / 94 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / competing | 96 | 52 / 96 | 57 / 96 | 45 / 94 | 45 / 94 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 2 / unrelated | 96 | 45 / 96 | 53 / 96 | 47 / 95 | 47 / 95 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / competing | 96 | 53 / 96 | 57 / 96 | 50 / 94 | 50 / 94 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 8 / unrelated | 96 | 48 / 96 | 54 / 96 | 48 / 95 | 48 / 95 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / competing | 96 | 52 / 96 | 56 / 96 | 49 / 94 | 49 / 94 | 0 / 0 | 0 / 2 | 0 / 2 |
| 2 / 32 / unrelated | 96 | 54 / 96 | 56 / 96 | 52 / 94 | 52 / 94 | 0 / 0 | 0 / 2 | 0 / 2 |

</details>

## Native margins and likelihood

The signed crossed interaction D uses the candidate cue-pair logits. The vocabulary margin is the target logit minus its strongest unrestricted rival. Cross-entropy is the negative log probability of the true token in nats. Positive changes in cross-entropy increase loss.

<details><summary>Panel A, seed 201. Margins and cross-entropy [95% interval]</summary>

| Facts / delay / writes | D (logits) | Own margin (logits) | Own CE (nats) | CE vs v2.2 | CE vs opposite |
| --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | — | -0.520 [-1.083, +0.065] | +3.679 [+3.113, +4.261] | +0.225 [+0.062, +0.377] | +0.144 [-0.122, +0.379] |
| 1 / 2 / competing | — | -0.509 [-1.077, +0.073] | +3.693 [+3.121, +4.287] | +0.220 [+0.055, +0.375] | +0.150 [-0.110, +0.383] |
| 1 / 2 / unrelated | — | -0.545 [-1.114, +0.051] | +3.740 [+3.173, +4.324] | +0.233 [+0.066, +0.388] | +0.151 [-0.117, +0.395] |
| 1 / 8 / competing | — | -0.612 [-1.174, -0.033] | +3.779 [+3.205, +4.372] | +0.239 [+0.066, +0.401] | +0.180 [-0.086, +0.418] |
| 1 / 8 / unrelated | — | -0.522 [-1.102, +0.077] | +3.758 [+3.188, +4.352] | +0.236 [+0.063, +0.390] | +0.158 [-0.108, +0.396] |
| 1 / 32 / competing | — | -0.535 [-1.101, +0.051] | +3.749 [+3.187, +4.329] | +0.252 [+0.089, +0.404] | +0.194 [-0.058, +0.419] |
| 1 / 32 / unrelated | — | -0.541 [-1.120, +0.054] | +3.731 [+3.166, +4.315] | +0.230 [+0.063, +0.385] | +0.172 [-0.091, +0.406] |
| 2 / 0 / immediate | +11.716 [+10.536, +12.890] | -0.458 [-1.000, +0.093] | +3.590 [+3.042, +4.150] | +0.177 [+0.013, +0.324] | +0.084 [-0.174, +0.309] |
| 2 / 2 / competing | +11.683 [+10.497, +12.867] | -0.477 [-1.021, +0.076] | +3.605 [+3.057, +4.173] | +0.172 [+0.005, +0.328] | +0.081 [-0.173, +0.305] |
| 2 / 2 / unrelated | +11.666 [+10.477, +12.846] | -0.509 [-1.069, +0.065] | +3.670 [+3.119, +4.236] | +0.195 [+0.036, +0.336] | +0.105 [-0.148, +0.329] |
| 2 / 8 / competing | +11.581 [+10.390, +12.761] | -0.532 [-1.065, +0.013] | +3.694 [+3.144, +4.258] | +0.201 [+0.035, +0.353] | +0.132 [-0.129, +0.359] |
| 2 / 8 / unrelated | +11.617 [+10.430, +12.797] | -0.508 [-1.065, +0.058] | +3.700 [+3.146, +4.266] | +0.201 [+0.038, +0.344] | +0.116 [-0.138, +0.336] |
| 2 / 32 / competing | +11.595 [+10.405, +12.787] | -0.474 [-1.012, +0.067] | +3.642 [+3.106, +4.189] | +0.190 [+0.028, +0.340] | +0.124 [-0.123, +0.342] |
| 2 / 32 / unrelated | +11.611 [+10.422, +12.803] | -0.489 [-1.049, +0.074] | +3.652 [+3.106, +4.215] | +0.176 [+0.010, +0.326] | +0.096 [-0.159, +0.318] |

</details>

<details><summary>Panel A, seed 202. Margins and cross-entropy [95% interval]</summary>

| Facts / delay / writes | D (logits) | Own margin (logits) | Own CE (nats) | CE vs v2.2 | CE vs opposite |
| --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | — | -0.638 [-1.229, -0.067] | +3.592 [+3.070, +4.140] | +0.166 [-0.012, +0.343] | +0.235 [+0.144, +0.330] |
| 1 / 2 / competing | — | -0.676 [-1.297, -0.078] | +3.645 [+3.105, +4.206] | +0.183 [+0.006, +0.358] | +0.235 [+0.143, +0.329] |
| 1 / 2 / unrelated | — | -0.572 [-1.158, -0.010] | +3.560 [+3.037, +4.101] | +0.162 [-0.013, +0.337] | +0.230 [+0.143, +0.322] |
| 1 / 8 / competing | — | -0.607 [-1.212, -0.024] | +3.655 [+3.118, +4.230] | +0.181 [-0.006, +0.365] | +0.235 [+0.143, +0.332] |
| 1 / 8 / unrelated | — | -0.630 [-1.238, -0.051] | +3.564 [+3.056, +4.093] | +0.167 [-0.009, +0.344] | +0.233 [+0.145, +0.325] |
| 1 / 32 / competing | — | -0.622 [-1.229, -0.038] | +3.622 [+3.077, +4.193] | +0.166 [-0.021, +0.349] | +0.239 [+0.148, +0.334] |
| 1 / 32 / unrelated | — | -0.598 [-1.189, -0.042] | +3.533 [+3.013, +4.079] | +0.159 [-0.024, +0.342] | +0.232 [+0.144, +0.325] |
| 2 / 0 / immediate | +12.706 [+11.571, +13.833] | -0.668 [-1.305, -0.050] | +3.586 [+3.047, +4.149] | +0.152 [-0.005, +0.303] | +0.228 [+0.150, +0.305] |
| 2 / 2 / competing | +12.550 [+11.422, +13.663] | -0.700 [-1.345, -0.076] | +3.614 [+3.069, +4.179] | +0.153 [-0.005, +0.307] | +0.226 [+0.146, +0.308] |
| 2 / 2 / unrelated | +12.629 [+11.507, +13.727] | -0.625 [-1.259, -0.008] | +3.565 [+3.018, +4.135] | +0.149 [-0.006, +0.298] | +0.224 [+0.147, +0.301] |
| 2 / 8 / competing | +12.454 [+11.317, +13.581] | -0.732 [-1.375, -0.108] | +3.661 [+3.101, +4.248] | +0.148 [-0.015, +0.308] | +0.226 [+0.148, +0.306] |
| 2 / 8 / unrelated | +12.517 [+11.404, +13.615] | -0.674 [-1.335, -0.048] | +3.600 [+3.054, +4.175] | +0.146 [-0.008, +0.292] | +0.228 [+0.150, +0.305] |
| 2 / 32 / competing | +12.422 [+11.290, +13.535] | -0.708 [-1.348, -0.090] | +3.635 [+3.071, +4.220] | +0.143 [-0.020, +0.303] | +0.235 [+0.155, +0.317] |
| 2 / 32 / unrelated | +12.521 [+11.397, +13.623] | -0.638 [-1.279, -0.031] | +3.568 [+3.023, +4.144] | +0.135 [-0.022, +0.289] | +0.229 [+0.150, +0.309] |

</details>

<details><summary>Panel B, seed 201. Margins and cross-entropy [95% interval]</summary>

| Facts / delay / writes | D (logits) | Own margin (logits) | Own CE (nats) | CE vs v2.2 | CE vs opposite |
| --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | — | +0.276 [-0.466, +1.005] | +3.363 [+2.675, +4.065] | +0.136 [-0.039, +0.318] | +0.353 [+0.119, +0.606] |
| 1 / 2 / competing | — | +0.238 [-0.515, +0.978] | +3.392 [+2.693, +4.106] | +0.127 [-0.053, +0.312] | +0.368 [+0.128, +0.622] |
| 1 / 2 / unrelated | — | +0.239 [-0.510, +0.972] | +3.376 [+2.687, +4.072] | +0.134 [-0.046, +0.319] | +0.361 [+0.118, +0.615] |
| 1 / 8 / competing | — | +0.142 [-0.562, +0.841] | +3.440 [+2.757, +4.137] | +0.130 [-0.053, +0.318] | +0.402 [+0.179, +0.645] |
| 1 / 8 / unrelated | — | +0.251 [-0.469, +0.966] | +3.340 [+2.662, +4.030] | +0.111 [-0.064, +0.295] | +0.327 [+0.087, +0.581] |
| 1 / 32 / competing | — | +0.130 [-0.585, +0.847] | +3.437 [+2.745, +4.142] | +0.137 [-0.051, +0.333] | +0.417 [+0.178, +0.677] |
| 1 / 32 / unrelated | — | +0.247 [-0.471, +0.964] | +3.354 [+2.672, +4.052] | +0.136 [-0.044, +0.323] | +0.350 [+0.105, +0.613] |
| 2 / 0 / immediate | +10.394 [+9.465, +11.338] | +0.184 [-0.496, +0.867] | +3.350 [+2.695, +4.016] | +0.139 [-0.022, +0.300] | +0.352 [+0.143, +0.569] |
| 2 / 2 / competing | +10.371 [+9.450, +11.309] | +0.169 [-0.508, +0.852] | +3.360 [+2.698, +4.030] | +0.130 [-0.034, +0.295] | +0.355 [+0.135, +0.580] |
| 2 / 2 / unrelated | +10.363 [+9.435, +11.305] | +0.169 [-0.513, +0.857] | +3.362 [+2.707, +4.018] | +0.139 [-0.027, +0.305] | +0.359 [+0.142, +0.583] |
| 2 / 8 / competing | +10.298 [+9.386, +11.227] | +0.104 [-0.566, +0.776] | +3.409 [+2.754, +4.074] | +0.136 [-0.032, +0.304] | +0.385 [+0.172, +0.605] |
| 2 / 8 / unrelated | +10.341 [+9.420, +11.274] | +0.157 [-0.515, +0.839] | +3.349 [+2.699, +4.005] | +0.125 [-0.037, +0.288] | +0.343 [+0.124, +0.571] |
| 2 / 32 / competing | +10.291 [+9.366, +11.226] | +0.107 [-0.562, +0.786] | +3.399 [+2.742, +4.065] | +0.142 [-0.029, +0.314] | +0.409 [+0.187, +0.636] |
| 2 / 32 / unrelated | +10.328 [+9.398, +11.270] | +0.185 [-0.481, +0.862] | +3.337 [+2.688, +3.998] | +0.141 [-0.025, +0.308] | +0.357 [+0.138, +0.585] |

</details>

<details><summary>Panel B, seed 202. Margins and cross-entropy [95% interval]</summary>

| Facts / delay / writes | D (logits) | Own margin (logits) | Own CE (nats) | CE vs v2.2 | CE vs opposite |
| --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | — | +0.164 [-0.454, +0.748] | +3.293 [+2.661, +3.940] | +0.238 [+0.086, +0.391] | +0.307 [+0.200, +0.409] |
| 1 / 2 / competing | — | +0.187 [-0.469, +0.799] | +3.331 [+2.653, +4.013] | +0.214 [+0.067, +0.365] | +0.283 [+0.176, +0.384] |
| 1 / 2 / unrelated | — | +0.066 [-0.539, +0.645] | +3.337 [+2.712, +3.963] | +0.311 [+0.162, +0.462] | +0.340 [+0.253, +0.431] |
| 1 / 8 / competing | — | +0.130 [-0.545, +0.758] | +3.325 [+2.651, +4.005] | +0.218 [+0.063, +0.377] | +0.278 [+0.158, +0.387] |
| 1 / 8 / unrelated | — | +0.078 [-0.517, +0.659] | +3.374 [+2.722, +4.026] | +0.328 [+0.180, +0.483] | +0.350 [+0.265, +0.437] |
| 1 / 32 / competing | — | +0.209 [-0.467, +0.822] | +3.295 [+2.630, +3.966] | +0.205 [+0.061, +0.357] | +0.275 [+0.176, +0.373] |
| 1 / 32 / unrelated | — | +0.262 [-0.329, +0.814] | +3.253 [+2.630, +3.873] | +0.288 [+0.137, +0.445] | +0.326 [+0.247, +0.407] |
| 2 / 0 / immediate | +12.414 [+11.235, +13.660] | +0.050 [-0.540, +0.598] | +3.360 [+2.737, +4.008] | +0.294 [+0.126, +0.468] | +0.356 [+0.255, +0.465] |
| 2 / 2 / competing | +12.232 [+11.046, +13.487] | +0.018 [-0.579, +0.587] | +3.404 [+2.761, +4.060] | +0.294 [+0.128, +0.465] | +0.351 [+0.242, +0.469] |
| 2 / 2 / unrelated | +12.188 [+11.021, +13.418] | -0.059 [-0.637, +0.491] | +3.416 [+2.801, +4.040] | +0.379 [+0.195, +0.571] | +0.402 [+0.285, +0.527] |
| 2 / 8 / competing | +12.038 [+10.868, +13.274] | +0.015 [-0.591, +0.575] | +3.391 [+2.751, +4.048] | +0.288 [+0.125, +0.457] | +0.336 [+0.229, +0.450] |
| 2 / 8 / unrelated | +11.960 [+10.825, +13.152] | -0.078 [-0.621, +0.458] | +3.464 [+2.846, +4.096] | +0.404 [+0.213, +0.603] | +0.423 [+0.300, +0.560] |
| 2 / 32 / competing | +12.010 [+10.844, +13.231] | +0.042 [-0.560, +0.604] | +3.348 [+2.708, +4.006] | +0.271 [+0.106, +0.442] | +0.323 [+0.225, +0.429] |
| 2 / 32 / unrelated | +11.960 [+10.792, +13.197] | +0.106 [-0.441, +0.624] | +3.332 [+2.722, +3.947] | +0.357 [+0.179, +0.542] | +0.374 [+0.270, +0.487] |

</details>

## Ordinary language

Each estimate is the mean increase in target-token cross-entropy relative to reset Qwen, over 32 authored prompts per panel. The gate requires both upper confidence bounds to stay at or below +0.25 nats.

| Panel | Seed | Readout | Zero excess NLL [95%] | Carried excess NLL [95%] | Gate |
| --- | --- | --- | --- | --- | --- |
| A | 201 | Selected | +0.000 [+0.000, +0.000] | +0.054 [-0.012, +0.139] | Pass |
| A | 201 | Opposite | +0.000 [+0.000, +0.000] | +0.001 [-0.027, +0.032] | Pass |
| A | 201 | Initialized | +0.000 [+0.000, +0.000] | +0.013 [-0.018, +0.047] | Pass |
| A | 201 | Direct v2.2 | +0.000 [+0.000, +0.000] | +0.013 [-0.018, +0.047] | Pass |
| A | 202 | Selected | +0.000 [+0.000, +0.000] | +0.014 [-0.064, +0.096] | Pass |
| A | 202 | Opposite | +0.000 [+0.000, +0.000] | +0.013 [-0.019, +0.046] | Pass |
| A | 202 | Initialized | +0.000 [+0.000, +0.000] | +0.049 [-0.022, +0.134] | Pass |
| A | 202 | Direct v2.2 | +0.000 [+0.000, +0.000] | +0.049 [-0.022, +0.134] | Pass |
| B | 201 | Selected | +0.000 [+0.000, +0.000] | -0.003 [-0.081, +0.064] | Pass |
| B | 201 | Opposite | +0.000 [+0.000, +0.000] | +0.014 [-0.057, +0.109] | Pass |
| B | 201 | Initialized | +0.000 [+0.000, +0.000] | +0.023 [-0.030, +0.080] | Pass |
| B | 201 | Direct v2.2 | +0.000 [+0.000, +0.000] | +0.023 [-0.030, +0.080] | Pass |
| B | 202 | Selected | +0.000 [+0.000, +0.000] | +0.039 [-0.004, +0.089] | Pass |
| B | 202 | Opposite | +0.000 [+0.000, +0.000] | -0.018 [-0.038, +0.004] | Pass |
| B | 202 | Initialized | +0.000 [+0.000, +0.000] | +0.063 [-0.013, +0.152] | Pass |
| B | 202 | Direct v2.2 | +0.000 [+0.000, +0.000] | +0.063 [-0.013, +0.152] | Pass |

## Ordinary history and equal-byte replay

The registered reference subset covers the first four contexts for each immediate condition and the first context for each delayed condition. The entire short history fit in the 523,280-byte replay buffer. The recount checked identical intact and replay score records and paired selected-reader trials on those exact contexts. A confidence interval from one delayed context collapses to its observed contrast and gives no estimate of between-context uncertainty.

<details><summary>Panel A. Matched ordinary-history comparisons</summary>

| Facts / delay / writes | N | Intact hits | Replay hits | Selected − intact (201), pp [95%] | Selected − intact (202), pp [95%] |
| --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 8 | 4 | 4 | -25.0 [-75.0, +25.0] | -25.0 [-75.0, +25.0] |
| 1 / 2 / competing | 2 | 2 | 2 | -100.0 [-100.0, -100.0] | -100.0 [-100.0, -100.0] |
| 1 / 2 / unrelated | 2 | 2 | 2 | -100.0 [-100.0, -100.0] | -100.0 [-100.0, -100.0] |
| 1 / 8 / competing | 2 | 2 | 2 | -100.0 [-100.0, -100.0] | -100.0 [-100.0, -100.0] |
| 1 / 8 / unrelated | 2 | 2 | 2 | -100.0 [-100.0, -100.0] | -100.0 [-100.0, -100.0] |
| 1 / 32 / competing | 2 | 0 | 0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 1 / 32 / unrelated | 2 | 0 | 0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2 / 0 / immediate | 16 | 6 | 6 | -12.5 [-37.5, +12.5] | -12.5 [-37.5, +12.5] |
| 2 / 2 / competing | 4 | 4 | 4 | -100.0 [-100.0, -100.0] | -100.0 [-100.0, -100.0] |
| 2 / 2 / unrelated | 4 | 2 | 2 | -50.0 [-50.0, -50.0] | -50.0 [-50.0, -50.0] |
| 2 / 8 / competing | 4 | 3 | 3 | -75.0 [-75.0, -75.0] | -75.0 [-75.0, -75.0] |
| 2 / 8 / unrelated | 4 | 2 | 2 | -50.0 [-50.0, -50.0] | -50.0 [-50.0, -50.0] |
| 2 / 32 / competing | 4 | 0 | 0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2 / 32 / unrelated | 4 | 2 | 2 | -50.0 [-50.0, -50.0] | -50.0 [-50.0, -50.0] |

</details>

<details><summary>Panel B. Matched ordinary-history comparisons</summary>

| Facts / delay / writes | N | Intact hits | Replay hits | Selected − intact (201), pp [95%] | Selected − intact (202), pp [95%] |
| --- | --- | --- | --- | --- | --- |
| 1 / 0 / immediate | 8 | 7 | 7 | -50.0 [-87.5, -12.5] | -50.0 [-87.5, -12.5] |
| 1 / 2 / competing | 2 | 2 | 2 | -50.0 [-50.0, -50.0] | -50.0 [-50.0, -50.0] |
| 1 / 2 / unrelated | 2 | 2 | 2 | -50.0 [-50.0, -50.0] | -50.0 [-50.0, -50.0] |
| 1 / 8 / competing | 2 | 0 | 0 | +50.0 [+50.0, +50.0] | +100.0 [+100.0, +100.0] |
| 1 / 8 / unrelated | 2 | 0 | 0 | +50.0 [+50.0, +50.0] | +50.0 [+50.0, +50.0] |
| 1 / 32 / competing | 2 | 0 | 0 | +50.0 [+50.0, +50.0] | +50.0 [+50.0, +50.0] |
| 1 / 32 / unrelated | 2 | 0 | 0 | +50.0 [+50.0, +50.0] | +50.0 [+50.0, +50.0] |
| 2 / 0 / immediate | 16 | 12 | 12 | -25.0 [-43.8, -6.2] | -31.2 [-50.0, -12.5] |
| 2 / 2 / competing | 4 | 4 | 4 | -50.0 [-50.0, -50.0] | -50.0 [-50.0, -50.0] |
| 2 / 2 / unrelated | 4 | 2 | 2 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2 / 8 / competing | 4 | 1 | 1 | +25.0 [+25.0, +25.0] | +75.0 [+75.0, +75.0] |
| 2 / 8 / unrelated | 4 | 1 | 1 | +25.0 [+25.0, +25.0] | +25.0 [+25.0, +25.0] |
| 2 / 32 / competing | 4 | 2 | 2 | 0.0 [0.0, 0.0] | +25.0 [+25.0, +25.0] |
| 2 / 32 / unrelated | 4 | 1 | 1 | +25.0 [+25.0, +25.0] | +50.0 [+50.0, +50.0] |

</details>

## Varied grammar and free-running continuation

The preregistered primary gate blocked this extension. No extension trials were scored.

## Scope

The primary experiment measures single-token native recall in a fixed synthetic grammar. Each context appears across readers, delays and training seeds. The archive contains all 32 candidate logits, the full-vocabulary winner, largest rival, target rank and log partition. Recomputing the excluded vocabulary rows requires the original local runtime. Ordinary-language evidence covers the registered prompts. State trace equality covers the archived diagnostics. [Independent replay](verify23.py) · [Reproduction commands](REPLAY.md)
