# Native recall after reset · v2.4

**Overall decision PARTIAL.** The fixed-position, single-token task passed all primary gates (archived status `FULL`). Both extensions failed. Development selected **B_gate** before either sealed panel was scored. The other four arms are diagnostic comparisons. No sealed result can change the selected arm.

The [independent recount](results/seal_recount.json) checked 20,160 native query rows across 280 arm × panel × seed × condition cells, 1,280 language rows and 432 matched reference rows. The [raw archive](results/seal/qualification.jsonl.gz) has SHA-256 `27b94eeff0e4863e6d8a937b708a3b6be6817522943c2e224ca061932c409e83`.

The selected arm passed 4/4 complete panel–seed combinations and 56/56 individual condition gates. Each panel contains 24 independent twin contexts. The two fits share a panel's contexts, and the same twins recur across delays and interventions. Sums below count outcomes and do not increase the number of independent contexts. When all twins agree, a paired bootstrap interval can collapse to a point. This says nothing about certainty of success in a new population. The history reference for each stream is shared across seeds.

## Pass counts for every frozen arm

Accuracy requires at least 80% unrestricted recall immediately and 65% after delay. Bank specificity requires positive paired 95% lower bounds against both the reciprocal bank and zero. Binding requires at least 80% both-key recall per assignment and a positive lower bound on the crossed cue contrast D. Retention requires a nonnegative lower bound on delayed accuracy minus 0.8 times the matched immediate accuracy. Only applicable cells count in each denominator. A complete pass also requires language preservation.

| Arm | Panel | Seed | Accuracy | Banks | Binding | Retention | All cell tests | Language | Complete |
|---|---|---|---|---|---|---|---|---|---|
| A | A | 201 | 0/14 | 14/14 | 0/7 | 11/12 | 0/14 | pass | fail |
| A | A | 202 | 0/14 | 14/14 | 0/7 | 12/12 | 0/14 | pass | fail |
| A | B | 201 | 0/14 | 14/14 | 0/7 | 12/12 | 0/14 | pass | fail |
| A | B | 202 | 0/14 | 14/14 | 0/7 | 12/12 | 0/14 | pass | fail |
| B_direct | A | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| B_direct | A | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| B_direct | B | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| B_direct | B | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| C_direct | A | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| C_direct | A | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| C_direct | B | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| C_direct | B | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | fail | fail |
| B_gate | A | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| B_gate | A | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| B_gate | B | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| B_gate | B | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| C_gate | A | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| C_gate | A | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| C_gate | B | 201 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |
| C_gate | B | 202 | 14/14 | 14/14 | 7/7 | 12/12 | 14/14 | pass | pass |

## Unrestricted and 32-way hits by task

These are descriptive sums over both panels and seeds. The delayed rows pool six registered delay and interference conditions per task. Each crossed assignment supplies two individual queries. Both-key hits count assignments in which the native head answered both questions correctly. Candidate scores use only the 32 listed options after scoring the full vocabulary.

| Arm | Facts | Phase | Full | 32-way | Both full | Both 32-way | Swapped full | Zero full |
|---|---|---|---|---|---|---|---|---|
| A | 1 | immediate | 103/192 | 183/192 | — | — | 0/192 | 0/192 |
| A | 1 | delayed | 641/1152 | 1099/1152 | — | — | 0/1152 | 0/1152 |
| A | 2 | immediate | 209/384 | 366/384 | 48/192 | 174/192 | 0/384 | 0/384 |
| A | 2 | delayed | 1258/2304 | 2196/2304 | 282/1152 | 1044/1152 | 0/2304 | 0/2304 |
| B_direct | 1 | immediate | 192/192 | 192/192 | — | — | 0/192 | 0/192 |
| B_direct | 1 | delayed | 1152/1152 | 1152/1152 | — | — | 0/1152 | 0/1152 |
| B_direct | 2 | immediate | 384/384 | 384/384 | 192/192 | 192/192 | 0/384 | 0/384 |
| B_direct | 2 | delayed | 2304/2304 | 2304/2304 | 1152/1152 | 1152/1152 | 0/2304 | 0/2304 |
| C_direct | 1 | immediate | 192/192 | 192/192 | — | — | 0/192 | 0/192 |
| C_direct | 1 | delayed | 1152/1152 | 1152/1152 | — | — | 0/1152 | 0/1152 |
| C_direct | 2 | immediate | 384/384 | 384/384 | 192/192 | 192/192 | 0/384 | 0/384 |
| C_direct | 2 | delayed | 2304/2304 | 2304/2304 | 1152/1152 | 1152/1152 | 0/2304 | 0/2304 |
| B_gate | 1 | immediate | 192/192 | 192/192 | — | — | 0/192 | 0/192 |
| B_gate | 1 | delayed | 1152/1152 | 1152/1152 | — | — | 0/1152 | 0/1152 |
| B_gate | 2 | immediate | 384/384 | 384/384 | 192/192 | 192/192 | 0/384 | 0/384 |
| B_gate | 2 | delayed | 2304/2304 | 2304/2304 | 1152/1152 | 1152/1152 | 0/2304 | 0/2304 |
| C_gate | 1 | immediate | 192/192 | 192/192 | — | — | 0/192 | 0/192 |
| C_gate | 1 | delayed | 1152/1152 | 1152/1152 | — | — | 0/1152 | 0/1152 |
| C_gate | 2 | immediate | 384/384 | 384/384 | 192/192 | 192/192 | 0/384 | 0/384 |
| C_gate | 2 | delayed | 2304/2304 | 2304/2304 | 1152/1152 | 1152/1152 | 0/2304 | 0/2304 |

## Matched arm differences and regressions

Each contrast subtracts the second arm from the first on identical streams. Entries count cells where the entire pointwise paired 95% interval falls on the favorable or unfavorable side of zero. The final three columns give the count of negative accuracy differences, the lowest estimate with its interval and its location. A positive NLL difference indicates worse performance. The comparisons are exploratory and receive no multiplicity correction. The [summary](results/seal/summary.json) and independent recount retain all cells, ties and intervals.

| Difference | Full gain / loss of 56 | Both gain / loss of 28 | NLL better / worse of 56 | Full lower | Lowest full difference | Panel, seed, condition |
|---|---|---|---|---|---|---|
| B_direct-A | 56 / 0 | 28 / 0 | 56 / 0 | 0 | 0.396 [0.271, 0.521] | B, 201, 1/8/unrelated |
| C_direct-A | 56 / 0 | 28 / 0 | 56 / 0 | 0 | 0.396 [0.271, 0.521] | B, 201, 1/8/unrelated |
| B_gate-A | 56 / 0 | 28 / 0 | 56 / 0 | 0 | 0.396 [0.271, 0.521] | B, 201, 1/8/unrelated |
| C_gate-A | 56 / 0 | 28 / 0 | 56 / 0 | 0 | 0.396 [0.271, 0.521] | B, 201, 1/8/unrelated |
| C_direct-B_direct | 0 / 0 | 0 / 0 | 16 / 0 | 0 | 0.000 [0.000, 0.000] | A, 201, 1/0/immediate |
| B_gate-B_direct | 0 / 0 | 0 / 0 | 0 / 50 | 0 | 0.000 [0.000, 0.000] | A, 201, 1/0/immediate |
| C_gate-B_direct | 0 / 0 | 0 / 0 | 16 / 0 | 0 | 0.000 [0.000, 0.000] | A, 201, 1/0/immediate |
| B_gate-C_direct | 0 / 0 | 0 / 0 | 0 / 56 | 0 | 0.000 [0.000, 0.000] | A, 201, 1/0/immediate |
| C_gate-C_direct | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 0.000 [0.000, 0.000] | A, 201, 1/0/immediate |
| C_gate-B_gate | 0 / 0 | 0 / 0 | 56 / 0 | 0 | 0.000 [0.000, 0.000] | A, 201, 1/0/immediate |

## Selected arm by panel, fit and condition

The condition gives fact count, delay in chunks and interference. Full and 32-way show exact hits. The swapped column uses the reciprocal assignment for the same query. Zero matched the disabled residual exactly. Gains subtract the corresponding control's unrestricted accuracy from correct-bank accuracy. Intervals are pointwise 95% bootstrap intervals from 10,000 resamples of complete twin contexts. The language check below uses prompts. Decisions use unrounded values.

### Panel A

| Seed | Condition | Full | 32-way | Both full | Both 32-way | Swapped | Zero | Gain over swap | Gain over zero | Retention | D | Failed tests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 201 | 1/0/immediate | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | — | pass |
| 201 | 1/2/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/2/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/8/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/8/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/32/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/32/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 2/0/immediate | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | 76.972 [74.368, 79.495] | pass |
| 201 | 2/2/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 76.697 [74.098, 79.210] | pass |
| 201 | 2/2/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 76.452 [73.922, 78.879] | pass |
| 201 | 2/8/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 75.103 [72.621, 77.496] | pass |
| 201 | 2/8/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 74.924 [72.370, 77.377] | pass |
| 201 | 2/32/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 73.800 [71.344, 76.155] | pass |
| 201 | 2/32/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 73.644 [71.146, 76.026] | pass |
| 202 | 1/0/immediate | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | — | pass |
| 202 | 1/2/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/2/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/8/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/8/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/32/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/32/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 2/0/immediate | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | 70.457 [68.418, 72.468] | pass |
| 202 | 2/2/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 71.293 [69.160, 73.370] | pass |
| 202 | 2/2/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 70.871 [68.804, 72.912] | pass |
| 202 | 2/8/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 70.940 [68.802, 73.001] | pass |
| 202 | 2/8/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 70.500 [68.388, 72.560] | pass |
| 202 | 2/32/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 69.788 [67.780, 71.722] | pass |
| 202 | 2/32/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 69.164 [67.176, 71.087] | pass |

### Panel B

| Seed | Condition | Full | 32-way | Both full | Both 32-way | Swapped | Zero | Gain over swap | Gain over zero | Retention | D | Failed tests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 201 | 1/0/immediate | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | — | pass |
| 201 | 1/2/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/2/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/8/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/8/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/32/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 1/32/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 201 | 2/0/immediate | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | 77.437 [74.926, 79.924] | pass |
| 201 | 2/2/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 77.014 [74.441, 79.547] | pass |
| 201 | 2/2/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 76.995 [74.529, 79.458] | pass |
| 201 | 2/8/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 76.198 [73.620, 78.808] | pass |
| 201 | 2/8/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 75.986 [73.423, 78.541] | pass |
| 201 | 2/32/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 75.227 [72.545, 77.925] | pass |
| 201 | 2/32/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 75.110 [72.411, 77.821] | pass |
| 202 | 1/0/immediate | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | — | pass |
| 202 | 1/2/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/2/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/8/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/8/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/32/unrelated | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 1/32/competing | 48/48 | 48/48 | — | — | 0/48 | 0/48 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | — | pass |
| 202 | 2/0/immediate | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | — | 71.759 [69.152, 74.494] | pass |
| 202 | 2/2/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 72.795 [70.128, 75.519] | pass |
| 202 | 2/2/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 72.416 [69.762, 75.127] | pass |
| 202 | 2/8/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 73.082 [70.467, 75.777] | pass |
| 202 | 2/8/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 72.755 [70.073, 75.557] | pass |
| 202 | 2/32/unrelated | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 72.203 [69.560, 74.914] | pass |
| 202 | 2/32/competing | 96/96 | 96/96 | 48/48 | 48/48 | 0/96 | 0/96 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 [0.200, 0.200] | 71.790 [69.154, 74.506] | pass |


## Ordinary-language preservation

Each value is the mean excess next-token negative log likelihood in nats versus the disabled interface, with its paired 95% interval over 32 prompts. Both upper endpoints must be at most 0.25. This check covers a small fixed probe set. It cannot establish general language preservation.

| Arm | Panel | Seed | Zero | Carried | Decision |
|---|---|---|---|---|---|
| A | A | 201 | 0.0000 [0.0000, 0.0000] | 0.0210 [-0.0515, 0.1113] | pass |
| A | A | 202 | 0.0000 [0.0000, 0.0000] | 0.0655 [0.0031, 0.1321] | pass |
| A | B | 201 | 0.0000 [0.0000, 0.0000] | 0.0051 [-0.0240, 0.0330] | pass |
| A | B | 202 | 0.0000 [0.0000, 0.0000] | 0.0678 [-0.0054, 0.1501] | pass |
| B_direct | A | 201 | 0.0000 [0.0000, 0.0000] | 16.9234 [11.0562, 23.3856] | fail |
| B_direct | A | 202 | 0.0000 [0.0000, 0.0000] | 25.4035 [19.7331, 31.3111] | fail |
| B_direct | B | 201 | 0.0000 [0.0000, 0.0000] | 13.0239 [8.4774, 18.0750] | fail |
| B_direct | B | 202 | 0.0000 [0.0000, 0.0000] | 31.1518 [25.2582, 37.2052] | fail |
| C_direct | A | 201 | 0.0000 [0.0000, 0.0000] | 14.1479 [8.7549, 20.1098] | fail |
| C_direct | A | 202 | 0.0000 [0.0000, 0.0000] | 21.1905 [16.0620, 26.5001] | fail |
| C_direct | B | 201 | 0.0000 [0.0000, 0.0000] | 10.6666 [6.4776, 15.3656] | fail |
| C_direct | B | 202 | 0.0000 [0.0000, 0.0000] | 27.0071 [21.6759, 32.5298] | fail |
| B_gate | A | 201 | 0.0000 [0.0000, 0.0000] | -0.0098 [-0.0332, 0.0034] | pass |
| B_gate | A | 202 | 0.0000 [0.0000, 0.0000] | -0.0006 [-0.0024, 0.0013] | pass |
| B_gate | B | 201 | 0.0000 [0.0000, 0.0000] | -0.0000 [-0.0032, 0.0027] | pass |
| B_gate | B | 202 | 0.0000 [0.0000, 0.0000] | 0.0014 [-0.0015, 0.0057] | pass |
| C_gate | A | 201 | 0.0000 [0.0000, 0.0000] | 0.0006 [-0.0029, 0.0042] | pass |
| C_gate | A | 202 | 0.0000 [0.0000, 0.0000] | -0.0002 [-0.0014, 0.0010] | pass |
| C_gate | B | 201 | 0.0000 [0.0000, 0.0000] | 0.0008 [-0.0014, 0.0035] | pass |
| C_gate | B | 202 | 0.0000 [0.0000, 0.0000] | 0.0007 [-0.0013, 0.0031] | pass |

## Matched history controls

The first 12 immediate contexts and first four delayed contexts per panel and condition received two separate native history passes. All histories fit the 523,280-byte replay ring. Intact history and equal-byte replay returned identical scores, so their shared count appears once. The intact input used its actual history length. Delta compares the selected arm with either reference on this same subset. Joint counts and differences apply only to two facts. The four-context intervals are especially coarse. These small synthetic histories cannot establish a storage or latency advantage over replay.

| Panel | Seed | Condition | Head count | Intact = replay | Reference 32-way | Delta full | Head both | Reference both | Delta both |
|---|---|---|---|---|---|---|---|---|---|
| A | 201 | 1/0/immediate | 24/24 | 15/24 | 24/24 | 0.375 [0.167, 0.625] | — | — | — |
| A | 201 | 1/2/unrelated | 8/8 | 7/8 | 8/8 | 0.125 [0.000, 0.375] | — | — | — |
| A | 201 | 1/2/competing | 8/8 | 3/8 | 8/8 | 0.625 [0.500, 0.875] | — | — | — |
| A | 201 | 1/8/unrelated | 8/8 | 5/8 | 8/8 | 0.375 [0.000, 0.750] | — | — | — |
| A | 201 | 1/8/competing | 8/8 | 3/8 | 7/8 | 0.625 [0.250, 1.000] | — | — | — |
| A | 201 | 1/32/unrelated | 8/8 | 5/8 | 8/8 | 0.375 [0.000, 0.750] | — | — | — |
| A | 201 | 1/32/competing | 8/8 | 1/8 | 6/8 | 0.875 [0.625, 1.000] | — | — | — |
| A | 201 | 2/0/immediate | 48/48 | 27/48 | 31/48 | 0.438 [0.292, 0.583] | 24/24 | 7/24 | 0.708 [0.542, 0.875] |
| A | 201 | 2/2/unrelated | 16/16 | 13/16 | 13/16 | 0.188 [0.000, 0.375] | 8/8 | 5/8 | 0.375 [0.000, 0.750] |
| A | 201 | 2/2/competing | 16/16 | 10/16 | 10/16 | 0.375 [0.250, 0.500] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| A | 201 | 2/8/unrelated | 16/16 | 9/16 | 10/16 | 0.438 [0.250, 0.625] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| A | 201 | 2/8/competing | 16/16 | 11/16 | 12/16 | 0.312 [0.062, 0.625] | 8/8 | 4/8 | 0.500 [0.125, 0.875] |
| A | 201 | 2/32/unrelated | 16/16 | 8/16 | 10/16 | 0.500 [0.250, 0.812] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| A | 201 | 2/32/competing | 16/16 | 5/16 | 9/16 | 0.688 [0.375, 1.000] | 8/8 | 1/8 | 0.875 [0.625, 1.000] |
| A | 202 | 1/0/immediate | 24/24 | 15/24 | 24/24 | 0.375 [0.167, 0.625] | — | — | — |
| A | 202 | 1/2/unrelated | 8/8 | 7/8 | 8/8 | 0.125 [0.000, 0.375] | — | — | — |
| A | 202 | 1/2/competing | 8/8 | 3/8 | 8/8 | 0.625 [0.500, 0.875] | — | — | — |
| A | 202 | 1/8/unrelated | 8/8 | 5/8 | 8/8 | 0.375 [0.000, 0.750] | — | — | — |
| A | 202 | 1/8/competing | 8/8 | 3/8 | 7/8 | 0.625 [0.250, 1.000] | — | — | — |
| A | 202 | 1/32/unrelated | 8/8 | 5/8 | 8/8 | 0.375 [0.000, 0.750] | — | — | — |
| A | 202 | 1/32/competing | 8/8 | 1/8 | 6/8 | 0.875 [0.625, 1.000] | — | — | — |
| A | 202 | 2/0/immediate | 48/48 | 27/48 | 31/48 | 0.438 [0.292, 0.583] | 24/24 | 7/24 | 0.708 [0.542, 0.875] |
| A | 202 | 2/2/unrelated | 16/16 | 13/16 | 13/16 | 0.188 [0.000, 0.375] | 8/8 | 5/8 | 0.375 [0.000, 0.750] |
| A | 202 | 2/2/competing | 16/16 | 10/16 | 10/16 | 0.375 [0.250, 0.500] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| A | 202 | 2/8/unrelated | 16/16 | 9/16 | 10/16 | 0.438 [0.250, 0.625] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| A | 202 | 2/8/competing | 16/16 | 11/16 | 12/16 | 0.312 [0.062, 0.625] | 8/8 | 4/8 | 0.500 [0.125, 0.875] |
| A | 202 | 2/32/unrelated | 16/16 | 8/16 | 10/16 | 0.500 [0.250, 0.812] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| A | 202 | 2/32/competing | 16/16 | 5/16 | 9/16 | 0.688 [0.375, 1.000] | 8/8 | 1/8 | 0.875 [0.625, 1.000] |
| B | 201 | 1/0/immediate | 24/24 | 19/24 | 24/24 | 0.208 [0.083, 0.333] | — | — | — |
| B | 201 | 1/2/unrelated | 8/8 | 8/8 | 8/8 | 0.000 [0.000, 0.000] | — | — | — |
| B | 201 | 1/2/competing | 8/8 | 4/8 | 8/8 | 0.500 [0.125, 0.875] | — | — | — |
| B | 201 | 1/8/unrelated | 8/8 | 7/8 | 8/8 | 0.125 [0.000, 0.375] | — | — | — |
| B | 201 | 1/8/competing | 8/8 | 1/8 | 8/8 | 0.875 [0.625, 1.000] | — | — | — |
| B | 201 | 1/32/unrelated | 8/8 | 2/8 | 8/8 | 0.750 [0.500, 1.000] | — | — | — |
| B | 201 | 1/32/competing | 8/8 | 0/8 | 7/8 | 1.000 [1.000, 1.000] | — | — | — |
| B | 201 | 2/0/immediate | 48/48 | 31/48 | 33/48 | 0.354 [0.229, 0.479] | 24/24 | 9/24 | 0.625 [0.458, 0.792] |
| B | 201 | 2/2/unrelated | 16/16 | 10/16 | 10/16 | 0.375 [0.250, 0.500] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| B | 201 | 2/2/competing | 16/16 | 8/16 | 12/16 | 0.500 [0.250, 0.750] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| B | 201 | 2/8/unrelated | 16/16 | 9/16 | 9/16 | 0.438 [0.312, 0.500] | 8/8 | 1/8 | 0.875 [0.625, 1.000] |
| B | 201 | 2/8/competing | 16/16 | 5/16 | 10/16 | 0.688 [0.562, 0.750] | 8/8 | 0/8 | 1.000 [1.000, 1.000] |
| B | 201 | 2/32/unrelated | 16/16 | 7/16 | 10/16 | 0.562 [0.500, 0.688] | 8/8 | 0/8 | 1.000 [1.000, 1.000] |
| B | 201 | 2/32/competing | 16/16 | 3/16 | 10/16 | 0.812 [0.625, 1.000] | 8/8 | 0/8 | 1.000 [1.000, 1.000] |
| B | 202 | 1/0/immediate | 24/24 | 19/24 | 24/24 | 0.208 [0.083, 0.333] | — | — | — |
| B | 202 | 1/2/unrelated | 8/8 | 8/8 | 8/8 | 0.000 [0.000, 0.000] | — | — | — |
| B | 202 | 1/2/competing | 8/8 | 4/8 | 8/8 | 0.500 [0.125, 0.875] | — | — | — |
| B | 202 | 1/8/unrelated | 8/8 | 7/8 | 8/8 | 0.125 [0.000, 0.375] | — | — | — |
| B | 202 | 1/8/competing | 8/8 | 1/8 | 8/8 | 0.875 [0.625, 1.000] | — | — | — |
| B | 202 | 1/32/unrelated | 8/8 | 2/8 | 8/8 | 0.750 [0.500, 1.000] | — | — | — |
| B | 202 | 1/32/competing | 8/8 | 0/8 | 7/8 | 1.000 [1.000, 1.000] | — | — | — |
| B | 202 | 2/0/immediate | 48/48 | 31/48 | 33/48 | 0.354 [0.229, 0.479] | 24/24 | 9/24 | 0.625 [0.458, 0.792] |
| B | 202 | 2/2/unrelated | 16/16 | 10/16 | 10/16 | 0.375 [0.250, 0.500] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| B | 202 | 2/2/competing | 16/16 | 8/16 | 12/16 | 0.500 [0.250, 0.750] | 8/8 | 2/8 | 0.750 [0.500, 1.000] |
| B | 202 | 2/8/unrelated | 16/16 | 9/16 | 9/16 | 0.438 [0.312, 0.500] | 8/8 | 1/8 | 0.875 [0.625, 1.000] |
| B | 202 | 2/8/competing | 16/16 | 5/16 | 10/16 | 0.688 [0.562, 0.750] | 8/8 | 0/8 | 1.000 [1.000, 1.000] |
| B | 202 | 2/32/unrelated | 16/16 | 7/16 | 10/16 | 0.562 [0.500, 0.688] | 8/8 | 0/8 | 1.000 [1.000, 1.000] |
| B | 202 | 2/32/competing | 16/16 | 3/16 | 10/16 | 0.812 [0.625, 1.000] | 8/8 | 0/8 | 1.000 [1.000, 1.000] |

## Conditional extension and claim boundary

**Both extension tasks failed their gates.** See the [384 generation records](results/seal/extended_predictions.jsonl) and [paired extension estimates](results/seal/extension.json). Each row contains eight twin contexts. Hits require exact free-running output. Both gain intervals must exclude zero on the positive side and correct-bank accuracy must reach 80% in every row.

| Panel, seed, task | Correct | Swapped | Zero | Gain over swap | Gain over zero |
|---|---|---|---|---|---|
| A/201/position | 8/16 | 0/16 | 0/16 | 0.500 [0.125, 0.875] | 0.500 [0.125, 0.875] |
| A/201/two_token | 0/16 | 0/16 | 0/16 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| A/202/position | 8/16 | 0/16 | 0/16 | 0.500 [0.125, 0.875] | 0.500 [0.125, 0.875] |
| A/202/two_token | 0/16 | 0/16 | 0/16 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| B/201/position | 8/16 | 0/16 | 0/16 | 0.500 [0.125, 0.875] | 0.500 [0.125, 0.875] |
| B/201/two_token | 0/16 | 0/16 | 0/16 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| B/202/position | 8/16 | 0/16 | 0/16 | 0.500 [0.125, 0.875] | 0.500 [0.125, 0.875] |
| B/202/two_token | 0/16 | 0/16 | 0/16 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

The primary task uses synthetic one-token values at a fixed known STORE position. Native scores refer to the frozen head's next token after reset. Forward-time full-vocabulary maxima, rival logits and partition sums are archived receipts. Numerical replay verifies the derived statistics without regenerating the original logits. General semantic memory remains untested.
