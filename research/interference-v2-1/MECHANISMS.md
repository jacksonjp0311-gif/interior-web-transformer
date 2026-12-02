# v2.1 read geometry and output competition

The sealed scorer returned **HOLD**. The report reconciles 20,160 rows from completed panel, condition, seed and role cells against the archived per-group unrestricted accuracy, margin and NLL. 0 additional rows belonged to incomplete cells. Both seeds used the same panel contexts. The tables pool their observations descriptively; matched uncertainty is reported per panel and seed. [Sealed observations](results/seal/qualification.jsonl.gz) · [Panel and seed-level summary](results/seal/summary.json)

On crossed assignments the selected fit scored **147/384** unrestricted immediately and **145/384** after 32 competing writes. Its same-architecture warm start scored 75/384 and 67/384, respectively. The old fitted writer and readout scored 100/384 and 9/384 on these same requests. After 32 competing writes the selected fit ranked the target first among 32 candidates on 362/384 requests. Its median full-vocabulary target margin was -0.85 logits, compared with -6.32 for the old fit. The paired training contrasts and query-level rank distributions below quantify how much was inherited, added by training, and still lost to native vocabulary competition.

The selected fit received v2.1 training. Its warm start uses the same writer and readout with inherited trained v2.0 weights. Its initialization uses the seeded v2.0 initializer in that architecture. The v2.0 fit and initialization use the original 64-dimensional additive writer and readout. Inherited v2.0 training and v2.1 training can therefore be compared separately. Exactly identical models shared a native evaluation; their logical rows were retained. [Scorer and model fingerprints](qualification21.py)

## Native competition at immediate and 32-write endpoints

Margin is the true logit minus the strongest distinct token over the full vocabulary. A rank of one is a native hit. Distributions report the median and interquartile range among all completed decisions. The frequent rival counts cover misses only. Candidate accuracy uses the registered 32 words.

| Facts / delay / writes | Role | Full | 32-way | Target rank | Full margin (logits) | NLL (nats) | Top rival IDs (misses) |
|---|---|---|---|---|---|---|---|
| 1 / 0 / immediate | Selected fit | 72/192 | 179/192 | 2.0 [1.0, 7.0] | -0.98 [-2.49, 1.52] | 3.38 [1.55, 4.76] | 54390 (8), 59321 (7) |
| 1 / 0 / immediate | Selected warm start | 41/192 | 158/192 | 10.5 [2.0, 61.0] | -2.45 [-3.95, -0.26] | 4.95 [3.09, 6.56] | 1455 (24), 220 (17) |
| 1 / 0 / immediate | Selected initialization | 28/192 | 132/192 | 38.0 [4.0, 330.2] | -3.14 [-4.70, -1.35] | 6.13 [4.17, 8.02] | 1455 (56), 1118 (34) |
| 1 / 0 / immediate | v2.0 fit | 51/192 | 168/192 | 6.0 [1.0, 26.0] | -1.75 [-3.60, 0.15] | 4.46 [2.37, 5.99] | 1118 (12), 2313 (12) |
| 1 / 0 / immediate | v2.0 initialization | 46/192 | 148/192 | 14.5 [2.0, 126.0] | -2.21 [-3.92, -0.06] | 5.40 [3.17, 7.17] | 1455 (34), 1118 (26) |
| 2 / 0 / immediate | Selected fit | 147/384 | 364/384 | 2.0 [1.0, 6.0] | -0.75 [-2.46, 1.45] | 3.27 [1.61, 4.60] | 59321 (15), 15683 (15) |
| 2 / 0 / immediate | Selected warm start | 75/384 | 318/384 | 10.0 [2.0, 52.5] | -2.30 [-3.95, -0.43] | 4.84 [3.17, 6.44] | 1455 (50), 220 (34) |
| 2 / 0 / immediate | Selected initialization | 54/384 | 267/384 | 36.5 [4.8, 199.0] | -3.06 [-4.87, -1.28] | 6.02 [4.17, 7.50] | 1455 (109), 1118 (64) |
| 2 / 0 / immediate | v2.0 fit | 100/384 | 335/384 | 6.0 [1.0, 27.2] | -1.89 [-3.49, 0.14] | 4.34 [2.56, 5.96] | 2313 (29), 1118 (23) |
| 2 / 0 / immediate | v2.0 initialization | 101/384 | 300/384 | 13.0 [1.0, 85.2] | -2.19 [-3.85, 0.11] | 5.20 [3.25, 6.72] | 1455 (71), 1118 (47) |
| 1 / 32 / competing | Selected fit | 72/192 | 178/192 | 2.0 [1.0, 7.0] | -0.90 [-2.68, 1.54] | 3.39 [1.52, 4.92] | 54390 (8), 1455 (7) |
| 1 / 32 / competing | Selected warm start | 34/192 | 153/192 | 13.0 [2.0, 84.2] | -2.49 [-4.16, -0.56] | 5.20 [3.26, 6.75] | 1455 (24), 2313 (20) |
| 1 / 32 / competing | Selected initialization | 25/192 | 124/192 | 51.0 [6.0, 375.2] | -3.35 [-4.97, -1.54] | 6.34 [4.46, 8.12] | 1455 (59), 1118 (35) |
| 1 / 32 / competing | v2.0 fit | 5/192 | 78/192 | 291.5 [42.5, 1266.8] | -6.32 [-8.92, -3.78] | 8.27 [6.54, 10.20] | 2313 (46), 1455 (30) |
| 1 / 32 / competing | v2.0 initialization | 6/192 | 58/192 | 526.0 [88.8, 1752.5] | -4.87 [-6.17, -3.31] | 8.39 [6.78, 9.68] | 1455 (49), 1118 (36) |
| 1 / 32 / unrelated | Selected fit | 73/192 | 178/192 | 2.0 [1.0, 7.0] | -0.77 [-2.65, 1.43] | 3.37 [1.58, 4.87] | 59321 (8), 1455 (7) |
| 1 / 32 / unrelated | Selected warm start | 33/192 | 153/192 | 14.0 [2.0, 80.5] | -2.50 [-4.14, -0.57] | 5.15 [3.26, 6.67] | 1455 (22), 220 (19) |
| 1 / 32 / unrelated | Selected initialization | 23/192 | 123/192 | 50.0 [6.8, 381.0] | -3.45 [-4.97, -1.60] | 6.36 [4.49, 8.14] | 1455 (59), 1118 (34) |
| 1 / 32 / unrelated | v2.0 fit | 5/192 | 75/192 | 232.0 [42.0, 1377.2] | -5.47 [-7.37, -3.53] | 7.94 [6.07, 9.71] | 1455 (40), 5436 (33) |
| 1 / 32 / unrelated | v2.0 initialization | 2/192 | 46/192 | 778.0 [164.5, 2145.5] | -5.90 [-7.00, -4.38] | 8.86 [7.34, 9.95] | 1118 (67), 1455 (43) |
| 2 / 32 / competing | Selected fit | 145/384 | 362/384 | 2.0 [1.0, 7.0] | -0.85 [-2.63, 1.32] | 3.32 [1.53, 4.75] | 54390 (14), 59321 (14) |
| 2 / 32 / competing | Selected warm start | 67/384 | 312/384 | 11.0 [2.0, 75.8] | -2.47 [-4.02, -0.68] | 5.03 [3.30, 6.70] | 1455 (51), 2313 (38) |
| 2 / 32 / competing | Selected initialization | 41/384 | 256/384 | 48.0 [6.0, 258.0] | -3.30 [-5.00, -1.50] | 6.20 [4.48, 7.74] | 1455 (123), 1118 (73) |
| 2 / 32 / competing | v2.0 fit | 9/384 | 148/384 | 302.5 [41.8, 1135.0] | -6.32 [-8.62, -3.97] | 8.26 [6.57, 10.07] | 2313 (88), 1455 (58) |
| 2 / 32 / competing | v2.0 initialization | 10/384 | 101/384 | 501.0 [100.8, 1662.8] | -4.91 [-6.40, -3.35] | 8.31 [6.86, 9.61] | 1455 (87), 1118 (79) |
| 2 / 32 / unrelated | Selected fit | 146/384 | 362/384 | 2.0 [1.0, 6.0] | -0.70 [-2.53, 1.42] | 3.27 [1.65, 4.77] | 59321 (18), 1455 (15) |
| 2 / 32 / unrelated | Selected warm start | 66/384 | 311/384 | 11.0 [2.0, 70.8] | -2.46 [-4.07, -0.66] | 5.07 [3.31, 6.63] | 1455 (45), 220 (41) |
| 2 / 32 / unrelated | Selected initialization | 40/384 | 249/384 | 50.0 [7.0, 281.5] | -3.33 [-5.05, -1.55] | 6.18 [4.51, 7.77] | 1455 (119), 1118 (72) |
| 2 / 32 / unrelated | v2.0 fit | 9/384 | 142/384 | 266.5 [50.8, 1220.0] | -5.57 [-7.31, -3.68] | 7.93 [6.32, 9.49] | 5436 (69), 1455 (67) |
| 2 / 32 / unrelated | v2.0 initialization | 7/384 | 84/384 | 778.0 [177.8, 2117.0] | -5.88 [-7.06, -4.44] | 8.82 [7.42, 9.91] | 1118 (127), 220 (102) |

## Storage and alignment on the same requests

The selected writer/readout in completed sealed cells was `ridge62` / `corrected`. Across 12,096 queried observations with a ridge state, including repeated measurements of the same bank, the smallest terminal inverse-covariance eigenvalue was 0.0824781, the largest asymmetry was 0, and the smallest observed write denominator was 1.28777. The sealed comparison also contains no selective local-clipping trajectories. The development factorial and the sealed selected-family comparison have different coverage. [Numerical fixtures](fixtures.json)

Cap is the product of all global scales strictly after the queried fact's storage, including any later original fact. Local clipping counts trials with any addressed slice clipped. Distractor overlap is the mean absolute address dot product between the target key and distractor writes only. Own query overlap is the absolute dot product with the queried fact's write address. Anchor cosine compares the raw read vector with the contextual value feature of the queried fact. It precedes the trained residual projection and frozen vocabulary head. The ridge minimum is the smallest measured eigenvalue of the final symmetrized inverse covariance. An empty field means the writer or endpoint lacks the relevant measurement.

| Facts / delay / writes | Role | Mean cap | Locally clipped | Distractor overlap | Own query overlap | Anchor cosine | Ridge min eigenvalue |
|---|---|---|---|---|---|---|---|
| 1 / 0 / immediate | Selected fit | — | — | — | 0.940 | 0.979 | 0.80000 |
| 1 / 0 / immediate | Selected warm start | — | — | — | 0.932 | 0.984 | 0.80000 |
| 1 / 0 / immediate | Selected initialization | — | — | — | 1.000 | 1.000 | 0.86938 |
| 1 / 0 / immediate | v2.0 fit | 1.000 | — | — | 0.932 | 0.984 | — |
| 1 / 0 / immediate | v2.0 initialization | 1.000 | — | — | 1.000 | 1.000 | — |
| 2 / 0 / immediate | Selected fit | — | — | — | 0.939 | 0.976 | 0.53063 |
| 2 / 0 / immediate | Selected warm start | — | — | — | 0.934 | 0.980 | 0.57601 |
| 2 / 0 / immediate | Selected initialization | — | — | — | 1.000 | 0.999 | 0.62247 |
| 2 / 0 / immediate | v2.0 fit | 1.000 | — | — | 0.934 | 0.973 | — |
| 2 / 0 / immediate | v2.0 initialization | 1.000 | — | — | 1.000 | 0.990 | — |
| 1 / 32 / competing | Selected fit | — | — | 0.183 | 0.940 | 0.972 | 0.08454 |
| 1 / 32 / competing | Selected warm start | — | — | 0.116 | 0.932 | 0.975 | 0.14119 |
| 1 / 32 / competing | Selected initialization | — | — | 0.125 | 1.000 | 0.997 | 0.14243 |
| 1 / 32 / competing | v2.0 fit | 0.429 | — | 0.115 | 0.932 | 0.664 | — |
| 1 / 32 / competing | v2.0 initialization | 0.508 | — | 0.123 | 1.000 | 0.675 | — |
| 1 / 32 / unrelated | Selected fit | — | — | 0.183 | 0.940 | 0.972 | 0.08454 |
| 1 / 32 / unrelated | Selected warm start | — | — | 0.116 | 0.932 | 0.974 | 0.14125 |
| 1 / 32 / unrelated | Selected initialization | — | — | 0.125 | 1.000 | 0.997 | 0.14243 |
| 1 / 32 / unrelated | v2.0 fit | 0.413 | — | 0.115 | 0.932 | 0.660 | — |
| 1 / 32 / unrelated | v2.0 initialization | 0.459 | — | 0.123 | 1.000 | 0.636 | — |
| 2 / 32 / competing | Selected fit | — | — | 0.186 | 0.939 | 0.970 | 0.08248 |
| 2 / 32 / competing | Selected warm start | — | — | 0.115 | 0.934 | 0.973 | 0.13988 |
| 2 / 32 / competing | Selected initialization | — | — | 0.124 | 1.000 | 0.997 | 0.14065 |
| 2 / 32 / competing | v2.0 fit | 0.416 | — | 0.113 | 0.934 | 0.661 | — |
| 2 / 32 / competing | v2.0 initialization | 0.495 | — | 0.122 | 1.000 | 0.668 | — |
| 2 / 32 / unrelated | Selected fit | — | — | 0.186 | 0.939 | 0.970 | 0.08248 |
| 2 / 32 / unrelated | Selected warm start | — | — | 0.115 | 0.934 | 0.971 | 0.13993 |
| 2 / 32 / unrelated | Selected initialization | — | — | 0.124 | 1.000 | 0.997 | 0.14065 |
| 2 / 32 / unrelated | v2.0 fit | 0.401 | — | 0.113 | 0.934 | 0.657 | — |
| 2 / 32 / unrelated | v2.0 initialization | 0.447 | — | 0.122 | 1.000 | 0.623 | — |

## Trained and inherited differences

Selected minus warm compares added v2.1 training with identical architecture. The intervals below come from the registered whole-context bootstrap paired within each panel and seed. The last two contrasts are signed changes in full-vocabulary hit counts on identical cases. Warm minus v2.0 fit compares architectures with inherited parameters. V2.0 fit minus v2.0 initialization measures the earlier training contribution on these fresh contexts.

| Facts / delay / writes | Panel | Seed | Selected − warm (pp), 95% CI | Selected − warm margin, 95% CI | Warm − v2.0 fit hits | v2.0 fit − init hits | Trials per role |
|---|---|---|---|---|---|---|---|
| 1 / 0 / immediate | A | 201 | 14.58 [0.00, 29.17] | 1.36 [0.79, 1.91] | -2 | 3 | 48 |
| 1 / 0 / immediate | A | 202 | 16.67 [8.33, 27.08] | 1.25 [0.83, 1.68] | -3 | 0 | 48 |
| 1 / 0 / immediate | B | 201 | 20.83 [10.42, 33.33] | 2.14 [1.64, 2.61] | -2 | -1 | 48 |
| 1 / 0 / immediate | B | 202 | 12.50 [0.00, 27.08] | 1.22 [0.69, 1.69] | -3 | 3 | 48 |
| 2 / 0 / immediate | A | 201 | 14.58 [3.12, 28.12] | 1.29 [0.74, 1.81] | -4 | 1 | 96 |
| 2 / 0 / immediate | A | 202 | 16.67 [8.33, 26.04] | 1.40 [0.94, 1.87] | -7 | 0 | 96 |
| 2 / 0 / immediate | B | 201 | 23.96 [13.54, 34.38] | 2.05 [1.52, 2.56] | -8 | -3 | 96 |
| 2 / 0 / immediate | B | 202 | 19.79 [7.27, 33.33] | 1.36 [0.85, 1.83] | -6 | 1 | 96 |
| 1 / 32 / competing | A | 201 | 16.67 [4.17, 31.25] | 1.37 [0.78, 1.96] | 8 | 1 | 48 |
| 1 / 32 / competing | A | 202 | 20.83 [10.42, 33.33] | 1.39 [0.92, 1.89] | 6 | -1 | 48 |
| 1 / 32 / competing | B | 201 | 25.00 [10.42, 39.58] | 2.06 [1.57, 2.50] | 6 | -1 | 48 |
| 1 / 32 / competing | B | 202 | 16.67 [2.08, 31.25] | 1.69 [1.10, 2.24] | 9 | 0 | 48 |
| 1 / 32 / unrelated | A | 201 | 14.58 [2.08, 29.17] | 1.61 [1.06, 2.14] | 8 | 1 | 48 |
| 1 / 32 / unrelated | A | 202 | 25.00 [14.58, 37.50] | 1.37 [0.87, 1.90] | 6 | 0 | 48 |
| 1 / 32 / unrelated | B | 201 | 27.08 [12.50, 41.67] | 2.02 [1.53, 2.46] | 5 | 1 | 48 |
| 1 / 32 / unrelated | B | 202 | 16.67 [2.08, 31.25] | 1.62 [1.05, 2.14] | 9 | 1 | 48 |
| 2 / 32 / competing | A | 201 | 13.54 [2.08, 26.04] | 1.36 [0.81, 1.91] | 17 | 1 | 96 |
| 2 / 32 / competing | A | 202 | 16.67 [7.29, 27.08] | 1.55 [1.07, 2.04] | 13 | -1 | 96 |
| 2 / 32 / competing | B | 201 | 26.04 [16.67, 35.42] | 2.01 [1.51, 2.48] | 11 | 0 | 96 |
| 2 / 32 / competing | B | 202 | 25.00 [12.50, 38.54] | 1.84 [1.28, 2.35] | 17 | -1 | 96 |
| 2 / 32 / unrelated | A | 201 | 12.50 [2.08, 23.96] | 1.48 [0.94, 2.01] | 17 | 1 | 96 |
| 2 / 32 / unrelated | A | 202 | 18.75 [10.42, 28.12] | 1.53 [1.06, 2.04] | 11 | 1 | 96 |
| 2 / 32 / unrelated | B | 201 | 25.00 [15.62, 34.38] | 2.00 [1.50, 2.48] | 15 | -1 | 96 |
| 2 / 32 / unrelated | B | 202 | 27.08 [15.62, 39.58] | 1.82 [1.36, 2.25] | 14 | 1 | 96 |

Matched bank interventions identify the effect of supplying the correct numerical state for that fixed query. Cap products, address overlaps, eigenvalues and cosines describe the computed trajectory. A correlation with lower native margin does not isolate which operation caused a miss. Changed writer features, read weights and language competition can change together. Stronger causal localization would need separate interventions. Each role's raw correct, swapped, zero and disabled decisions, including the target and rival logits, remain available for per-case inspection. [Method derivations](MATH.md) · [Native controls](STATS.md)

## Development writer comparison

The final selection split also tested writers outside the winning architecture. These rows hold two facts across 32 writes, use the same corrected readout design and include both fitted seeds on shared stimuli. Each family learned its own parameters. Earlier development selection used this same evidence. [Development observations](results/fit/development.jsonl.gz)

| Writes | Writer | Trials | Full hits | Mean cap | Locally clipped trials | Distractor overlap | Anchor cosine | Ridge min eigenvalue |
|---|---|---|---|---|---|---|---|---|
| competing | additive62 | 64 | 4 | 0.432 | — | 0.127 | 0.633 | — |
| competing | additive64 | 64 | 4 | 0.404 | — | 0.134 | 0.582 | — |
| competing | ridge62 | 64 | 24 | — | — | 0.173 | 0.973 | 0.08613 |
| competing | selective62 | 64 | 15 | — | 0 | 0.349 | 0.846 | — |
| unrelated | additive62 | 64 | 14 | 0.891 | — | 0.127 | 0.814 | — |
| unrelated | additive64 | 64 | 12 | 0.839 | — | 0.134 | 0.788 | — |
| unrelated | ridge62 | 64 | 25 | — | — | 0.173 | 0.974 | 0.08614 |
| unrelated | selective62 | 64 | 13 | — | 0 | 0.349 | 0.892 | — |
