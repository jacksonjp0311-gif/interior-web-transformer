# v2.0 held-out native associative-memory qualification

**PARTIAL.** Both panels and both fitted seeds met the initial single-fact milestone. The full set of requirements remains unmet.

Development selected `additive-gated`. The sealed panel results below use its two frozen seeds. The development decision was `PASS`.

| Panel | Training seed | Correct unrestricted | Correct 32-way | Swapped unrestricted | Zero unrestricted | Initial milestone |
|---|---|---|---|---|---|---|
| A | 201 | 11/32 | 24/32 | 0/32 | 0/32 | PASS |
| A | 202 | 9/32 | 27/32 | 0/32 | 0/32 | PASS |
| B | 201 | 14/32 | 32/32 | 0/32 | 0/32 | PASS |
| B | 202 | 15/32 | 32/32 | 0/32 | 0/32 | PASS |

The raw archive contains 2,048 associative-matrix trial rows, 128 ordinary/historical reference rows and 64 ordinary-language rows. Uncertainty resamples complete context groups independently within each panel and seed (10,000 draws). Each seed is one fit. Its multiple questions share the same underlying group and do not increase the number of independent contexts.

## Immediate native recall

Each cell uses the same query and recipient target for all four memory conditions. One- and two-fact tasks use 16 independent groups per panel. The four-fact capacity measurement uses the first four. Entries give exact hits/trials followed by the 95% whole-group interval in percentage points. The global decision uses Qwen’s full vocabulary; the candidate decision ranks the 32 registered words.

### Unrestricted vocabulary

| Panel | Seed | Facts | Correct | Swapped | Zero | Disabled |
|---|---|---|---|---|---|---|
| A | 201 | 1 | 11/32 [18.8, 53.1] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| A | 202 | 1 | 9/32 [12.5, 43.8] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| A | 201 | 2 | 19/64 [15.6, 45.3] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] |
| A | 202 | 2 | 18/64 [12.5, 46.9] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] |
| A | 201 | 4 | 9/32 [6.2, 50.0] | 4/32 [0.0, 25.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| A | 202 | 4 | 6/32 [0.0, 37.5] | 2/32 [0.0, 18.8] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| B | 201 | 1 | 14/32 [31.2, 56.2] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| B | 202 | 1 | 15/32 [31.2, 62.5] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| B | 201 | 2 | 24/64 [25.0, 50.0] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] |
| B | 202 | 2 | 26/64 [23.4, 57.8] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] | 0/64 [0.0, 0.0] |
| B | 201 | 4 | 17/32 [34.4, 68.8] | 10/32 [25.0, 43.8] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| B | 202 | 4 | 14/32 [37.5, 50.0] | 8/32 [25.0, 25.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |

### 32-way candidates

| Panel | Seed | Facts | Correct | Swapped | Zero | Disabled |
|---|---|---|---|---|---|---|
| A | 201 | 1 | 24/32 [59.4, 90.6] | 0/32 [0.0, 0.0] | 1/32 [0.0, 9.4] | 1/32 [0.0, 9.4] |
| A | 202 | 1 | 27/32 [71.9, 93.8] | 0/32 [0.0, 0.0] | 1/32 [0.0, 9.4] | 1/32 [0.0, 9.4] |
| A | 201 | 2 | 48/64 [59.4, 89.1] | 0/64 [0.0, 0.0] | 1/64 [0.0, 4.7] | 1/64 [0.0, 4.7] |
| A | 202 | 2 | 54/64 [73.4, 93.8] | 0/64 [0.0, 0.0] | 1/64 [0.0, 4.7] | 1/64 [0.0, 4.7] |
| A | 201 | 4 | 25/32 [62.5, 93.8] | 12/32 [21.9, 50.0] | 3/32 [0.0, 18.8] | 3/32 [0.0, 18.8] |
| A | 202 | 4 | 24/32 [56.2, 93.8] | 11/32 [18.8, 50.0] | 3/32 [0.0, 18.8] | 3/32 [0.0, 18.8] |
| B | 201 | 1 | 32/32 [100.0, 100.0] | 0/32 [0.0, 0.0] | 1/32 [0.0, 9.4] | 1/32 [0.0, 9.4] |
| B | 202 | 1 | 32/32 [100.0, 100.0] | 0/32 [0.0, 0.0] | 1/32 [0.0, 9.4] | 1/32 [0.0, 9.4] |
| B | 201 | 2 | 64/64 [100.0, 100.0] | 0/64 [0.0, 0.0] | 2/64 [0.0, 9.4] | 2/64 [0.0, 9.4] |
| B | 202 | 2 | 63/64 [95.3, 100.0] | 0/64 [0.0, 0.0] | 2/64 [0.0, 9.4] | 2/64 [0.0, 9.4] |
| B | 201 | 4 | 32/32 [100.0, 100.0] | 16/32 [50.0, 50.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |
| B | 202 | 4 | 31/32 [90.6, 100.0] | 16/32 [50.0, 50.0] | 0/32 [0.0, 0.0] | 0/32 [0.0, 0.0] |

### Bank controls and crossed binding

Accuracy contrasts are correct minus control in percentage points, with paired 95% intervals. The crossed interaction uses fixed first-value-minus-second-value logits at the first two keys. It is undefined for one-key trials. At four facts, the other two bindings stay fixed across the reciprocal swap.

| Panel | Seed | Facts | Full Δ swap | Full Δ zero | 32-way Δ swap | 32-way Δ zero | Crossed D [logits] |
|---|---|---|---|---|---|---|---|
| A | 201 | 1 | +34.4 [+18.8, +53.1] | +34.4 [+18.8, +53.1] | +75.0 [+59.4, +90.6] | +71.9 [+56.2, +87.5] | — |
| A | 202 | 1 | +28.1 [+12.5, +43.8] | +28.1 [+12.5, +43.8] | +84.4 [+71.9, +93.8] | +81.2 [+68.8, +93.8] | — |
| A | 201 | 2 | +29.7 [+15.6, +45.3] | +29.7 [+15.6, +45.3] | +75.0 [+59.4, +89.1] | +73.4 [+57.8, +85.9] | +7.341 [+6.293, +8.368] |
| A | 202 | 2 | +28.1 [+12.5, +46.9] | +28.1 [+12.5, +46.9] | +84.4 [+73.4, +93.8] | +82.8 [+71.9, +92.2] | +7.434 [+6.399, +8.411] |
| A | 201 | 4 | +15.6 [+6.2, +25.0] | +28.1 [+6.2, +50.0] | +40.6 [+31.2, +50.0] | +68.8 [+53.1, +90.6] | +7.363 [+6.569, +8.157] |
| A | 202 | 4 | +12.5 [0.0, +25.0] | +18.8 [0.0, +37.5] | +40.6 [+31.2, +50.0] | +65.6 [+50.0, +81.2] | +6.983 [+4.819, +8.408] |
| B | 201 | 1 | +43.8 [+31.2, +56.2] | +43.8 [+31.2, +56.2] | +100.0 [+100.0, +100.0] | +96.9 [+90.6, +100.0] | — |
| B | 202 | 1 | +46.9 [+31.2, +62.5] | +46.9 [+31.2, +62.5] | +100.0 [+100.0, +100.0] | +96.9 [+90.6, +100.0] | — |
| B | 201 | 2 | +37.5 [+25.0, +50.0] | +37.5 [+25.0, +50.0] | +100.0 [+100.0, +100.0] | +96.9 [+90.6, +100.0] | +7.371 [+6.714, +8.114] |
| B | 202 | 2 | +40.6 [+23.4, +57.8] | +40.6 [+23.4, +57.8] | +98.4 [+95.3, +100.0] | +95.3 [+87.5, +100.0] | +8.505 [+7.700, +9.386] |
| B | 201 | 4 | +21.9 [+6.2, +34.4] | +53.1 [+34.4, +68.8] | +50.0 [+50.0, +50.0] | +100.0 [+100.0, +100.0] | +8.158 [+6.375, +10.068] |
| B | 202 | 4 | +18.8 [+12.5, +25.0] | +43.8 [+37.5, +50.0] | +46.9 [+40.6, +50.0] | +96.9 [+90.6, +100.0] | +9.170 [+7.850, +11.225] |

### Four-fact capacity

Unrestricted hits by whether the queried binding changed under the donor assignment. This four-group comparison is descriptive.

| Panel | Seed | Queried keys | Correct | Swapped | Zero |
|---|---|---|---|---|---|
| A | 201 | First two, exchanged | 5/16 | 0/16 | 0/16 |
| A | 201 | Last two, fixed | 4/16 | 4/16 | 0/16 |
| A | 202 | First two, exchanged | 4/16 | 0/16 | 0/16 |
| A | 202 | Last two, fixed | 2/16 | 2/16 | 0/16 |
| B | 201 | First two, exchanged | 7/16 | 0/16 | 0/16 |
| B | 201 | Last two, fixed | 10/16 | 10/16 | 0/16 |
| B | 202 | First two, exchanged | 6/16 | 0/16 | 0/16 |
| B | 202 | Last two, fixed | 8/16 | 8/16 | 0/16 |

## Delays and competing writes

Each delay adds the specified number of fresh chunks after two facts. In the competing condition every added chunk writes a distractor assignment. A delay scope of four groups denotes the prespecified characterization after an initial-milestone miss. The full delay qualification uses 16 groups per panel. The retention contrast subtracts 0.8 times immediate accuracy on those same groups; it has units of percentage points.

### Panel A

| Seed | Chunks | Interference | Groups | Full correct | Full swapped | Full zero | 32-way correct [% CI] | Crossed D [logits] | Retention, full | Retention, 32-way |
|---|---|---|---|---|---|---|---|---|---|---|
| 201 | 2 | unrelated | 16 | 17/64 | 0/64 | 0/64 | 46/64 [56.2, 85.9] | +7.108 [+6.102, +8.115] | +2.8 [−4.1, +8.1] | +11.9 [+6.6, +16.2] |
| 202 | 2 | unrelated | 16 | 14/64 | 0/64 | 0/64 | 52/64 [68.8, 92.2] | +7.289 [+6.248, +8.277] | −0.6 [−5.6, +4.1] | +13.7 [+7.2, +19.7] |
| 201 | 2 | competing | 16 | 18/64 | 0/64 | 0/64 | 47/64 [57.8, 87.5] | +7.196 [+6.182, +8.201] | +4.4 [+0.6, +8.1] | +13.4 [+9.1, +17.2] |
| 202 | 2 | competing | 16 | 21/64 | 0/64 | 0/64 | 55/64 [75.0, 95.3] | +7.364 [+6.342, +8.332] | +10.3 [+5.3, +15.6] | +18.4 [+15.6, +21.2] |
| 201 | 8 | unrelated | 16 | 12/64 | 0/64 | 0/64 | 46/64 [56.2, 85.9] | +6.655 [+5.692, +7.561] | −5.0 [−13.8, +3.4] | +11.9 [+4.1, +18.4] |
| 202 | 8 | unrelated | 16 | 6/64 | 0/64 | 0/64 | 47/64 [60.9, 84.4] | +6.702 [+5.721, +7.642] | −13.1 [−26.2, −2.8] | +5.9 [−1.6, +12.8] |
| 201 | 8 | competing | 16 | 6/64 | 0/64 | 0/64 | 48/64 [59.4, 89.1] | +6.655 [+5.761, +7.547] | −14.4 [−27.5, −3.1] | +15.0 [+10.0, +19.7] |
| 202 | 8 | competing | 16 | 12/64 | 0/64 | 0/64 | 53/64 [71.9, 92.2] | +6.868 [+5.869, +7.845] | −3.8 [−13.1, +4.1] | +15.3 [+10.3, +20.3] |
| 201 | 32 | unrelated | 16 | 1/64 | 0/64 | 0/64 | 17/64 [14.1, 40.6] | +3.104 [+2.671, +3.525] | −22.2 [−34.4, −11.2] | −33.4 [−47.8, −19.1] |
| 202 | 32 | unrelated | 16 | 2/64 | 0/64 | 0/64 | 28/64 [31.2, 56.2] | +3.822 [+3.216, +4.437] | −19.4 [−32.5, −8.1] | −23.8 [−32.2, −15.3] |
| 201 | 32 | competing | 16 | 0/64 | 0/64 | 0/64 | 13/64 [9.4, 32.8] | +3.109 [+2.675, +3.534] | −23.8 [−36.3, −12.5] | −39.7 [−51.9, −27.2] |
| 202 | 32 | competing | 16 | 1/64 | 0/64 | 0/64 | 27/64 [31.2, 51.6] | +3.944 [+3.330, +4.569] | −20.9 [−35.9, −8.4] | −25.3 [−32.5, −17.2] |

### Panel B

| Seed | Chunks | Interference | Groups | Full correct | Full swapped | Full zero | 32-way correct [% CI] | Crossed D [logits] | Retention, full | Retention, 32-way |
|---|---|---|---|---|---|---|---|---|---|---|
| 201 | 2 | unrelated | 16 | 22/64 | 0/64 | 0/64 | 64/64 [100.0, 100.0] | +7.247 [+6.563, +8.017] | +4.4 [−0.3, +8.4] | +20.0 [+20.0, +20.0] |
| 202 | 2 | unrelated | 16 | 23/64 | 0/64 | 0/64 | 62/64 [92.2, 100.0] | +8.304 [+7.509, +9.170] | +3.4 [−7.2, +14.4] | +18.1 [+14.7, +20.0] |
| 201 | 2 | competing | 16 | 21/64 | 0/64 | 0/64 | 64/64 [100.0, 100.0] | +7.195 [+6.523, +7.961] | +2.8 [−3.8, +9.4] | +20.0 [+20.0, +20.0] |
| 202 | 2 | competing | 16 | 22/64 | 0/64 | 0/64 | 63/64 [95.3, 100.0] | +8.300 [+7.481, +9.201] | +1.9 [−9.1, +10.6] | +19.7 [+19.1, +20.0] |
| 201 | 8 | unrelated | 16 | 18/64 | 0/64 | 0/64 | 61/64 [87.5, 100.0] | +6.772 [+6.108, +7.542] | −1.9 [−10.3, +6.6] | +15.3 [+7.5, +20.0] |
| 202 | 8 | unrelated | 16 | 18/64 | 0/64 | 0/64 | 59/64 [84.4, 98.4] | +7.720 [+6.916, +8.619] | −4.4 [−16.6, +7.2] | +13.4 [+5.6, +19.4] |
| 201 | 8 | competing | 16 | 13/64 | 0/64 | 0/64 | 61/64 [87.5, 100.0] | +6.628 [+5.957, +7.417] | −9.7 [−17.2, −2.5] | +15.3 [+7.5, +20.0] |
| 202 | 8 | competing | 16 | 13/64 | 0/64 | 0/64 | 55/64 [76.5, 95.3] | +7.535 [+6.705, +8.483] | −12.2 [−26.3, +1.6] | +7.2 [−3.4, +16.3] |
| 201 | 32 | unrelated | 16 | 3/64 | 0/64 | 0/64 | 32/64 [35.9, 64.1] | +3.583 [+3.165, +4.054] | −25.3 [−35.0, −15.0] | −30.0 [−44.1, −15.9] |
| 202 | 32 | unrelated | 16 | 2/64 | 0/64 | 0/64 | 18/64 [15.6, 40.6] | +3.550 [+3.134, +4.020] | −29.4 [−41.9, −17.5] | −50.6 [−62.8, −37.8] |
| 201 | 32 | competing | 16 | 2/64 | 0/64 | 0/64 | 30/64 [31.2, 62.5] | +3.435 [+3.053, +3.879] | −26.9 [−35.9, −17.8] | −33.1 [−48.8, −17.5] |
| 202 | 32 | competing | 16 | 2/64 | 0/64 | 0/64 | 25/64 [21.9, 57.8] | +3.692 [+3.259, +4.179] | −29.4 [−43.1, −15.6] | −39.7 [−56.6, −21.3] |

## Matched native residual contrasts

Each vector is the final normalized residual under the correct bank minus the same query’s residual under the named control. Its projection onto the true-minus-foil vocabulary-head row difference is the memory-specific change in the native logit margin. Positive values favor the recipient. Cosines average only defined lanes. A zero vector has no cosine. All norms and projections include pointwise 95% intervals. Delayed geometries and pre-normalization squared norms are preserved in the numerical archive.

| Panel | Seed | Facts | Control | Mean contrast norm | Head projection [logits] | Mean cosine | Defined lanes |
|---|---|---|---|---|---|---|---|
| A | 201 | 1 | swapped | 107.745 [105.070, 110.297] | +15.283 [+13.379, +17.188] | 0.1307 | 32/32 |
| A | 201 | 1 | zero | 86.425 [84.842, 87.869] | +7.642 [+6.690, +8.594] | 0.0809 | 32/32 |
| A | 201 | 1 | none | 86.425 [84.842, 87.869] | +7.642 [+6.690, +8.594] | 0.0809 | 32/32 |
| A | 202 | 1 | swapped | 110.429 [107.777, 113.059] | +17.132 [+15.081, +19.245] | 0.1425 | 32/32 |
| A | 202 | 1 | zero | 87.043 [85.846, 88.113] | +8.566 [+7.540, +9.622] | 0.0901 | 32/32 |
| A | 202 | 1 | none | 87.043 [85.846, 88.113] | +8.566 [+7.540, +9.622] | 0.0901 | 32/32 |
| A | 201 | 2 | swapped | 103.038 [96.616, 109.747] | +14.682 [+12.586, +16.736] | 0.1306 | 64/64 |
| A | 201 | 2 | zero | 86.845 [86.070, 87.606] | +7.341 [+6.293, +8.368] | 0.0773 | 64/64 |
| A | 201 | 2 | none | 86.845 [86.070, 87.606] | +7.341 [+6.293, +8.368] | 0.0773 | 64/64 |
| A | 202 | 2 | swapped | 96.063 [88.405, 103.016] | +14.868 [+12.798, +16.821] | 0.1423 | 64/64 |
| A | 202 | 2 | zero | 86.997 [85.991, 87.906] | +7.434 [+6.399, +8.411] | 0.0785 | 64/64 |
| A | 202 | 2 | none | 86.997 [85.991, 87.906] | +7.434 [+6.399, +8.411] | 0.0785 | 64/64 |
| A | 201 | 4 | swapped | 55.716 [49.622, 61.729] | +7.363 [+6.569, +8.157] | 0.0705 | 32/32 |
| A | 201 | 4 | zero | 87.139 [86.338, 87.669] | +7.198 [+6.341, +7.869] | 0.0755 | 32/32 |
| A | 201 | 4 | none | 87.139 [86.338, 87.669] | +7.198 [+6.341, +7.869] | 0.0755 | 32/32 |
| A | 202 | 4 | swapped | 47.316 [40.708, 51.860] | +6.983 [+4.819, +8.408] | 0.0735 | 32/32 |
| A | 202 | 4 | zero | 86.115 [84.437, 87.555] | +6.928 [+5.732, +8.125] | 0.0738 | 32/32 |
| A | 202 | 4 | none | 86.115 [84.437, 87.555] | +6.928 [+5.732, +8.125] | 0.0738 | 32/32 |
| B | 201 | 1 | swapped | 106.866 [104.960, 108.780] | +16.304 [+15.076, +17.554] | 0.1356 | 32/32 |
| B | 201 | 1 | zero | 85.261 [84.061, 86.419] | +8.152 [+7.538, +8.777] | 0.0851 | 32/32 |
| B | 201 | 1 | none | 85.261 [84.061, 86.419] | +8.152 [+7.538, +8.777] | 0.0851 | 32/32 |
| B | 202 | 1 | swapped | 108.840 [106.210, 111.505] | +17.352 [+15.764, +19.031] | 0.1417 | 32/32 |
| B | 202 | 1 | zero | 84.887 [83.438, 86.288] | +8.676 [+7.882, +9.516] | 0.0908 | 32/32 |
| B | 202 | 1 | none | 84.887 [83.438, 86.288] | +8.676 [+7.882, +9.516] | 0.0908 | 32/32 |
| B | 201 | 2 | swapped | 97.155 [90.206, 104.146] | +14.742 [+13.427, +16.228] | 0.1356 | 64/64 |
| B | 201 | 2 | zero | 85.851 [84.985, 86.763] | +7.371 [+6.714, +8.114] | 0.0765 | 64/64 |
| B | 201 | 2 | none | 85.851 [84.985, 86.763] | +7.371 [+6.714, +8.114] | 0.0765 | 64/64 |
| B | 202 | 2 | swapped | 107.529 [100.065, 115.436] | +17.010 [+15.400, +18.773] | 0.1415 | 64/64 |
| B | 202 | 2 | zero | 86.016 [85.120, 86.858] | +8.505 [+7.700, +9.386] | 0.0880 | 64/64 |
| B | 202 | 2 | none | 86.016 [85.120, 86.858] | +8.505 [+7.700, +9.386] | 0.0880 | 64/64 |
| B | 201 | 4 | swapped | 59.324 [51.000, 65.534] | +8.158 [+6.375, +10.068] | 0.0668 | 32/32 |
| B | 201 | 4 | zero | 86.695 [85.685, 87.705] | +8.298 [+7.032, +9.468] | 0.0829 | 32/32 |
| B | 201 | 4 | none | 86.695 [85.685, 87.705] | +8.298 [+7.032, +9.468] | 0.0829 | 32/32 |
| B | 202 | 4 | swapped | 69.950 [56.124, 83.424] | +9.170 [+7.850, +11.225] | 0.0702 | 32/32 |
| B | 202 | 4 | zero | 86.733 [85.636, 87.829] | +8.796 [+7.693, +10.189] | 0.0878 | 32/32 |
| B | 202 | 4 | none | 86.733 [85.636, 87.829] | +8.796 [+7.693, +10.189] | 0.0878 | 32/32 |

## Ordinary language

Each panel uses eight separate held-out prompts. The excess target NLL is positive when memory makes the ordinary next word less probable. The registered tolerance is an upper paired 95% limit of +0.25 nats, separately for a zero matrix and a carried two-fact matrix.

| Panel | Seed | Matrix | Excess NLL [nats] | Tolerance |
|---|---|---|---|---|
| A | 201 | zero | 0.0000 [0.0000, 0.0000] | PASS |
| A | 201 | carried | 0.0000 [0.0000, 0.0000] | PASS |
| A | 202 | zero | 0.0000 [0.0000, 0.0000] | PASS |
| A | 202 | carried | −0.0012 [−0.0023, −0.0002] | PASS |
| B | 201 | zero | 0.0000 [0.0000, 0.0000] | PASS |
| B | 201 | carried | +0.0045 [0.0000, +0.0131] | PASS |
| B | 202 | zero | 0.0000 [0.0000, 0.0000] | PASS |
| B | 202 | carried | +0.0093 [−0.0021, +0.0301] | PASS |

## Intact context, token replay and historical graft

These comparators share the evaluated questions. Immediate references use four groups per panel. The delay-8 reference uses one group under each interference condition. Equal-byte replay is a token-history comparator. The historical graft was evaluated at one and two immediate facts. Each entry gives unrestricted / 32-way hits, each out of the listed denominator; omitted conditions have no observation.

| Panel | Condition | Groups | Trials | Intact | Replay | Historical correct | Historical swapped | Historical zero |
|---|---|---|---|---|---|---|---|---|
| A | 1 fact | 4 | 8 | 7 / 8 | 7 / 8 | 0 / 1 | 0 / 1 | 0 / 1 |
| A | 2 facts | 4 | 16 | 13 / 13 | 13 / 13 | 0 / 1 | 0 / 1 | 0 / 1 |
| A | 4 facts | 4 | 32 | 22 / 22 | 22 / 22 | — | — | — |
| A | Two facts, delay 8/unrelated | 1 | 4 | 4 / 4 | 4 / 4 | — | — | — |
| A | Two facts, delay 8/competing | 1 | 4 | 1 / 2 | 1 / 2 | — | — | — |
| B | 1 fact | 4 | 8 | 8 / 8 | 8 / 8 | 0 / 0 | 0 / 0 | 0 / 0 |
| B | 2 facts | 4 | 16 | 13 / 13 | 13 / 13 | 0 / 0 | 0 / 0 | 0 / 0 |
| B | 4 facts | 4 | 32 | 27 / 27 | 27 / 27 | — | — | — |
| B | Two facts, delay 8/unrelated | 1 | 4 | 3 / 3 | 3 / 3 | — | — | — |
| B | Two facts, delay 8/competing | 1 | 4 | 0 / 3 | 0 / 3 | — | — | — |

## Resource accounting and deployment comparison

The sealed worker recorded 1855.125 wall seconds, 12069.656 CPU seconds and a peak working set of 17.918 GiB. The supervisor receipt reports worker status `complete`.

Measured persistent matrix size per stream in the archived native rows was 524,288 bytes.

The following deployment measurements, when available, use one case per panel, task and method with the first fitted seed. Each row is one separate single-lane timing. The method order reverses between the single and crossed tasks. These timings describe the measured inputs on this workstation.

| Panel | Task | Method | Unrestricted answer | Store ms | Query ms | Total ms | Retained bytes |
|---|---|---|---|---|---|---|---|
| A | single | associative | miss | 147.7 | 9323.5 | 9471.1 | 524,288 |
| A | single | historical | miss | 6683.3 | 10204.3 | 16887.6 | 524,288 |
| A | single | intact | hit | 0.0 | 11002.6 | 11002.6 | 20 |
| A | single | replay | hit | 0.2 | 10994.1 | 10994.3 | 524,288 |
| A | crossed | replay | hit | 0.1 | 12122.9 | 12123.0 | 524,288 |
| A | crossed | intact | hit | 0.0 | 12766.0 | 12766.0 | 40 |
| A | crossed | historical | miss | 12841.8 | 8349.4 | 21191.2 | 524,288 |
| A | crossed | associative | miss | 284.0 | 7657.2 | 7941.2 | 524,288 |
| B | single | associative | miss | 157.9 | 8277.6 | 8435.5 | 524,288 |
| B | single | historical | miss | 6208.3 | 7732.7 | 13941.0 | 524,288 |
| B | single | intact | hit | 0.0 | 9642.6 | 9642.6 | 20 |
| B | single | replay | hit | 0.1 | 9760.7 | 9760.8 | 524,288 |
| B | crossed | replay | hit | 0.1 | 11005.6 | 11005.6 | 524,288 |
| B | crossed | intact | hit | 0.0 | 11071.0 | 11071.1 | 40 |
| B | crossed | historical | miss | 12136.3 | 8051.7 | 20188.0 | 524,288 |
| B | crossed | associative | hit | 308.5 | 7810.7 | 8119.1 | 524,288 |

## Provenance and scope

The unrestricted winner and the full-vocabulary log partition are native forward-time receipts. Candidate logits recover the 32-way answers and fixed-target margins. Combining the true-token logit with the archived full-vocabulary log partition recovers native target NLL. Residual scalar products reconcile the matched displacement against the actual native margin. The full residual vectors are not exported. [Registered summary](results/seal/summary.json) · [Native predictions and matched geometry](results/seal/qualification.jsonl) · [Worker resource receipt](results/seal/resource.json) · [Statistical protocol](STATS.md) · [Independent verifier](verify20.py)
