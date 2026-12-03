# Where ordered recall failed

Delay counts attempted STOREs. Both panel B selectors discarded one competitor, so 32 presented chunks produced 31 committed competitors there. These supplementary descriptions use the [closed predictions](results/seal/predictions.jsonl.gz) with SHA-256 `20051de95d32be5f4c95d1d8bc2245ad33e346bbf19b274d040fcbf028460808`. They do not change the primary gates. Each family has 9,216 records, drawn from 24 twin contexts across two panels. Both seeds, variants, queries, reciprocal assignments and delays repeat those contexts. Raw and native winners are recorded head outputs. The diagnostic can check receipt consistency, not regenerate vectors or logits.

## First sequence error

Each question contributes once. For the first wrong token, assign missing or mismatched write/read address first, then inactive confidence, then a wrong raw winner or a raw win displaced after blending. A missing alignment includes an absent write ordinal. Early and late here require that the entire overlapping prefix is correct. These labels describe the executed path. They do not identify a unique cause of failure. The inherited reader lacks ordinal-address and stop instrumentation.

| Arm | N | Exact | Short first | Long first | Address | Inactive | Raw miss | Blend loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | 9216 | 9216 | 0 | 0 | 0 | 0 | 0 | 0 |
| partitioned | 9216 | 8558 | 432 | 80 | 0 | 0 | 12 | 134 |
| v24 | 9216 | 0 | 0 | 759 | — | — | 8435 | 22 |

## Actual native and raw winners by target ordinal

Expected includes missing generations. A missing ordinal counts as a miss for both winners. Reached counts the target positions actually emitted. Alignment compares unit addresses for the referenced fact at that ordinal, with cosine at least 0.99999. Its denominator covers only recorded pairs. Active counts accepted memory reads among reached positions. Rescue and loss count native-only and raw-only wins at the same step. Raw winners do not define a separate generated trajectory.

| Arm | Ordinal | Reached / expected | Active / reached | Aligned / paired | Raw / expected | Native / expected | Rescue | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| partitioned | 1 | 9,216/9,216 | 9,216/9,216 | 9,216/9,216 | 9,200/9,216 | 9,070/9,216 | 4 | 134 |
| partitioned | 2 | 6,480/6,912 | 6,480/6,480 | 6,480/6,480 | 6,480/6,912 | 6,480/6,912 | 0 | 0 |
| partitioned | 3 | 4,432/4,608 | 4,432/4,432 | 4,432/4,432 | 4,432/4,608 | 4,432/4,608 | 0 | 0 |
| partitioned | 4 | 2,208/2,304 | 2,208/2,208 | 2,208/2,208 | 2,208/2,304 | 2,208/2,304 | 0 | 0 |
| shared | 1 | 9,216/9,216 | 9,216/9,216 | 9,216/9,216 | 9,216/9,216 | 9,216/9,216 | 0 | 0 |
| shared | 2 | 6,912/6,912 | 6,912/6,912 | 6,912/6,912 | 6,912/6,912 | 6,912/6,912 | 0 | 0 |
| shared | 3 | 4,608/4,608 | 4,608/4,608 | 4,608/4,608 | 4,608/4,608 | 4,608/4,608 | 0 | 0 |
| shared | 4 | 2,304/2,304 | 2,304/2,304 | 2,304/2,304 | 2,304/2,304 | 2,304/2,304 | 0 | 0 |
| v24 | 1 | 9,216/9,216 | — | — | 756/9,216 | 759/9,216 | 25 | 22 |
| v24 | 2 | 6,912/6,912 | — | — | 861/6,912 | 849/6,912 | 17 | 29 |
| v24 | 3 | 4,608/4,608 | — | — | 848/4,608 | 815/4,608 | 2 | 35 |
| v24 | 4 | 2,304/2,304 | — | — | 800/2,304 | 802/2,304 | 37 | 35 |

## End signals and excess output

Short and long include all length errors irrespective of token accuracy. Stop counts positive active end signals exactly at the target length. Cap counts correct lengths that relied on the four-token ceiling without an active stop. Prefix counts all expected tokens correct with extra output ignored. v2.4 always emits four tokens in this comparison. Its exact score for short answers is therefore constrained by the lack of a stopping interface. The prefix check does not affect qualification.

| Arm | Facts | Delay | N | Exact | Prefix | Short | Long | Stop | Cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partitioned | 1 | 0 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| partitioned | 1 | 2 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| partitioned | 1 | 8 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| partitioned | 1 | 32 | 768 | 600 | 616 | 128 | 16 | 624 | 0 |
| partitioned | 2 | 0 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| partitioned | 2 | 2 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| partitioned | 2 | 8 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| partitioned | 2 | 32 | 1536 | 1046 | 1110 | 304 | 64 | 1168 | 0 |
| shared | 1 | 0 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| shared | 1 | 2 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| shared | 1 | 8 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| shared | 1 | 32 | 768 | 768 | 768 | 0 | 0 | 768 | 0 |
| shared | 2 | 0 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| shared | 2 | 2 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| shared | 2 | 8 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| shared | 2 | 32 | 1536 | 1536 | 1536 | 0 | 0 | 1536 | 0 |
| v24 | 1 | 0 | 768 | 0 | 96 | 0 | 576 | — | 192 |
| v24 | 1 | 2 | 768 | 0 | 76 | 0 | 576 | — | 192 |
| v24 | 1 | 8 | 768 | 0 | 60 | 0 | 576 | — | 192 |
| v24 | 1 | 32 | 768 | 0 | 49 | 0 | 576 | — | 192 |
| v24 | 2 | 0 | 1536 | 0 | 144 | 0 | 1152 | — | 384 |
| v24 | 2 | 2 | 1536 | 0 | 128 | 0 | 1152 | — | 384 |
| v24 | 2 | 8 | 1536 | 0 | 109 | 0 | 1152 | — | 384 |
| v24 | 2 | 32 | 1536 | 0 | 97 | 0 | 1152 | — | 384 |

## Repeats, shared starts and punctuation

Categories overlap. Repeated targets contain any repeated token. Required adjacent pairs count positions at which two consecutive identical target tokens were both emitted correctly. Unwanted echo counts sequences containing an adjacent duplicate outside any required repeat position, including excess output. Shared starts require two reciprocal values with the same initial token. Fork scores the first position where the two targets differ, whether or not the prefix was correct. A punctuation token has a source word containing no alphanumeric character.

| Arm | Exact repeated | Required adjacent pairs | Unwanted echo | Exact shared | Correct fork | Exact punctuated | Punctuation tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| shared | 2,688/2,688 | 1,536/1,536 | 0/9,216 | 4,608/4,608 | 4,608/4,608 | 2,304/2,304 | 2,304/2,304 |
| partitioned | 2,544/2,688 | 1,454/1,536 | 2/9,216 | 4,256/4,608 | 4,368/4,608 | 2,176/2,304 | 2,216/2,304 |
| v24 | 0/2,688 | 0/1,536 | 8,764/9,216 | 0/4,608 | 576/4,608 | 0/2,304 | 0/2,304 |

## Paired exact-sequence contrasts

All contrasts below are percentage point differences with descriptive pointwise 95% percentile intervals. Within each twin, average both seeds, both assignments and the applicable queries before resampling 10,000 times with seed 210901, stratified into two equally weighted panels. Resample the same twins on both sides. No multiplicity correction. Identical observations can give a collapsed interval even when generalization is uncertain.

### Factorial interventions

Each estimate compares factor 1 against factor 0 while averaging over the other two factors and four delays. Each side includes 12 twins per panel. Counts are pooled over panels and seeds. Key position reverses key and relation field order at STORE and READ together. Value position moves the suffix around the span. Wording changes the lexical cues.

| Arm | Facts | Per side | Key position | Value position | Wording |
|---|---:|---:|---:|---:|---:|
| shared | 1 | 1536 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| shared | 2 | 3072 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| partitioned | 1 | 1536 | +0.00 [-0.52, +0.65] | +0.00 [+0.00, +0.00] | -0.26 [-0.91, +0.26] |
| partitioned | 2 | 3072 | +0.07 [-0.39, +0.52] | +0.00 [+0.00, +0.00] | +0.20 [-0.26, +0.65] |
| v24 | 1 | 1536 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| v24 | 2 | 3072 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Delays relative to immediate

Average all eight variants within each twin. Positive estimates indicate higher exact accuracy after competing writes. Each contrast uses 12 twin groups per panel.

| Arm | Facts | Per side | 2 − 0 | 8 − 0 | 32 − 0 |
|---|---:|---:|---:|---:|---:|
| shared | 1 | 768 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| shared | 2 | 1536 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| partitioned | 1 | 768 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -21.88 [-33.33, -11.46] |
| partitioned | 2 | 1536 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -31.90 [-39.97, -23.96] |
| v24 | 1 | 768 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| v24 | 2 | 1536 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Within-length comparisons

Lengths use different identities. The differences here compare arms on the same identities within each length. There is no paired causal contrast between lengths. Each row uses only three twins per panel, retaining all variants and delays. Intervals are correspondingly coarse.

| Facts | Length | Per arm | Shared | Partitioned | v2.4 | Shared − v2.4 | Partitioned − v2.4 | Shared − partitioned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 768 | 100.00% | 96.35% | 0.00% | +100.00 [+100.00, +100.00] | +96.35 [+93.75, +97.66] | +3.65 [+2.34, +6.25] |
| 1 | 2 | 768 | 100.00% | 85.94% | 0.00% | +100.00 [+100.00, +100.00] | +85.94 [+81.77, +88.54] | +14.06 [+11.46, +18.23] |
| 1 | 3 | 768 | 100.00% | 97.92% | 0.00% | +100.00 [+100.00, +100.00] | +97.92 [+93.75, +100.00] | +2.08 [+0.00, +6.25] |
| 1 | 4 | 768 | 100.00% | 97.92% | 0.00% | +100.00 [+100.00, +100.00] | +97.92 [+93.75, +100.00] | +2.08 [+0.00, +6.25] |
| 2 | 1 | 1536 | 100.00% | 94.40% | 0.00% | +100.00 [+100.00, +100.00] | +94.40 [+91.67, +97.14] | +5.60 [+2.86, +8.33] |
| 2 | 2 | 1536 | 100.00% | 88.28% | 0.00% | +100.00 [+100.00, +100.00] | +88.28 [+86.20, +90.36] | +11.72 [+9.64, +13.80] |
| 2 | 3 | 1536 | 100.00% | 92.45% | 0.00% | +100.00 [+100.00, +100.00] | +92.45 [+90.62, +93.75] | +7.55 [+6.25, +9.38] |
| 2 | 4 | 1536 | 100.00% | 92.97% | 0.00% | +100.00 [+100.00, +100.00] | +92.97 [+91.41, +93.75] | +7.03 [+6.25, +8.59] |

## Address geometry by panel, fit and arm

Each row summarizes 192 assignment banks (12 twins × 8 variants × 2 assignments). Each bank is counted once across the two queries. The address count, numerical rank and participation ratio are unweighted bank means. Pairs count unordered pairs within each bank, then sum across banks. Collisions include absolute cosines of at least 0.9. Near-identical counts require signed cosine at least 0.999999. Maximum is the largest recorded absolute cosine in the row. Repeated writes are included. Ranks and inner products are numerical receipts. See [the equations](MATH.md).

| Panel | Seed | Arm | Facts | Delay | Writes | Rank | Effective | Pairs | Collisions | Near-identical | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 201 | partitioned | 1 | 0 | 2.50 | 2.50 | 2.50 | 480 | 0 | 0 | 0.000000 |
| A | 201 | partitioned | 1 | 2 | 4.50 | 4.50 | 4.00 | 1632 | 0 | 0 | 0.615364 |
| A | 201 | partitioned | 1 | 8 | 10.50 | 10.50 | 7.00 | 9696 | 0 | 0 | 0.849017 |
| A | 201 | partitioned | 1 | 32 | 34.50 | 17.50 | 11.29 | 111072 | 0 | 0 | 0.849017 |
| A | 201 | partitioned | 2 | 0 | 5.00 | 5.00 | 4.77 | 2400 | 0 | 0 | 0.586770 |
| A | 201 | partitioned | 2 | 2 | 7.00 | 7.00 | 6.11 | 4512 | 0 | 0 | 0.615364 |
| A | 201 | partitioned | 2 | 8 | 13.00 | 13.00 | 8.72 | 15456 | 0 | 0 | 0.849017 |
| A | 201 | partitioned | 2 | 32 | 37.00 | 19.00 | 12.20 | 128352 | 0 | 0 | 0.849017 |
| A | 201 | shared | 1 | 0 | 2.50 | 2.50 | 2.44 | 480 | 0 | 0 | 0.249888 |
| A | 201 | shared | 1 | 2 | 4.50 | 4.50 | 4.30 | 1632 | 0 | 0 | 0.346237 |
| A | 201 | shared | 1 | 8 | 10.50 | 10.50 | 9.06 | 9696 | 0 | 0 | 0.391205 |
| A | 201 | shared | 1 | 32 | 34.50 | 34.50 | 22.33 | 111072 | 0 | 0 | 0.454615 |
| A | 201 | shared | 2 | 0 | 5.00 | 5.00 | 4.64 | 2400 | 0 | 0 | 0.344063 |
| A | 201 | shared | 2 | 2 | 7.00 | 7.00 | 6.39 | 4512 | 0 | 0 | 0.356628 |
| A | 201 | shared | 2 | 8 | 13.00 | 13.00 | 10.86 | 15456 | 0 | 0 | 0.391205 |
| A | 201 | shared | 2 | 32 | 37.00 | 37.00 | 23.26 | 128352 | 0 | 0 | 0.454615 |
| A | 202 | partitioned | 1 | 0 | 2.50 | 2.50 | 2.50 | 480 | 0 | 0 | 0.000000 |
| A | 202 | partitioned | 1 | 2 | 4.50 | 4.50 | 4.22 | 1632 | 0 | 0 | 0.492451 |
| A | 202 | partitioned | 1 | 8 | 10.50 | 10.50 | 7.49 | 9696 | 0 | 0 | 0.741226 |
| A | 202 | partitioned | 1 | 32 | 34.50 | 17.50 | 11.69 | 111072 | 0 | 0 | 0.741226 |
| A | 202 | partitioned | 2 | 0 | 5.00 | 5.00 | 4.63 | 2400 | 0 | 0 | 0.550739 |
| A | 202 | partitioned | 2 | 2 | 7.00 | 7.00 | 6.15 | 4512 | 0 | 0 | 0.550739 |
| A | 202 | partitioned | 2 | 8 | 13.00 | 13.00 | 9.08 | 15456 | 0 | 0 | 0.741226 |
| A | 202 | partitioned | 2 | 32 | 37.00 | 19.00 | 12.62 | 128352 | 0 | 0 | 0.741226 |
| A | 202 | shared | 1 | 0 | 2.50 | 2.50 | 2.45 | 480 | 0 | 0 | 0.269240 |
| A | 202 | shared | 1 | 2 | 4.50 | 4.50 | 4.27 | 1632 | 0 | 0 | 0.287153 |
| A | 202 | shared | 1 | 8 | 10.50 | 10.50 | 9.01 | 9696 | 0 | 0 | 0.420897 |
| A | 202 | shared | 1 | 32 | 34.50 | 34.50 | 21.35 | 111072 | 0 | 0 | 0.420897 |
| A | 202 | shared | 2 | 0 | 5.00 | 5.00 | 4.63 | 2400 | 0 | 0 | 0.405624 |
| A | 202 | shared | 2 | 2 | 7.00 | 7.00 | 6.29 | 4512 | 0 | 0 | 0.405624 |
| A | 202 | shared | 2 | 8 | 13.00 | 13.00 | 10.69 | 15456 | 0 | 0 | 0.420897 |
| A | 202 | shared | 2 | 32 | 37.00 | 37.00 | 22.34 | 128352 | 0 | 0 | 0.420897 |
| B | 201 | partitioned | 1 | 0 | 2.50 | 2.50 | 2.50 | 480 | 0 | 0 | 0.000000 |
| B | 201 | partitioned | 1 | 2 | 4.42 | 4.42 | 4.02 | 1568 | 0 | 0 | 0.646888 |
| B | 201 | partitioned | 1 | 8 | 10.33 | 10.33 | 7.00 | 9392 | 0 | 0 | 0.721835 |
| B | 201 | partitioned | 1 | 32 | 33.50 | 17.50 | 11.45 | 104640 | 0 | 0 | 0.721835 |
| B | 201 | partitioned | 2 | 0 | 5.00 | 5.00 | 4.69 | 2400 | 0 | 0 | 0.586203 |
| B | 201 | partitioned | 2 | 2 | 6.92 | 6.92 | 5.97 | 4400 | 0 | 0 | 0.786989 |
| B | 201 | partitioned | 2 | 8 | 12.83 | 12.83 | 8.65 | 15072 | 0 | 0 | 0.786989 |
| B | 201 | partitioned | 2 | 32 | 36.00 | 19.00 | 12.40 | 121440 | 0 | 0 | 0.786989 |
| B | 201 | shared | 1 | 0 | 2.50 | 2.50 | 2.42 | 480 | 0 | 0 | 0.375289 |
| B | 201 | shared | 1 | 2 | 4.42 | 4.42 | 4.13 | 1568 | 0 | 0 | 0.398326 |
| B | 201 | shared | 1 | 8 | 10.33 | 10.33 | 8.89 | 9392 | 0 | 0 | 0.398326 |
| B | 201 | shared | 1 | 32 | 33.50 | 33.50 | 22.02 | 104640 | 0 | 0 | 0.464959 |
| B | 201 | shared | 2 | 0 | 5.00 | 5.00 | 4.59 | 2400 | 0 | 0 | 0.506850 |
| B | 201 | shared | 2 | 2 | 6.92 | 6.92 | 6.20 | 4400 | 0 | 0 | 0.506850 |
| B | 201 | shared | 2 | 8 | 12.83 | 12.83 | 10.69 | 15072 | 0 | 0 | 0.506850 |
| B | 201 | shared | 2 | 32 | 36.00 | 36.00 | 23.05 | 121440 | 0 | 0 | 0.506850 |
| B | 202 | partitioned | 1 | 0 | 2.50 | 2.50 | 2.50 | 480 | 0 | 0 | 0.000000 |
| B | 202 | partitioned | 1 | 2 | 4.42 | 4.42 | 4.13 | 1568 | 0 | 0 | 0.414796 |
| B | 202 | partitioned | 1 | 8 | 10.33 | 10.33 | 7.01 | 9392 | 0 | 0 | 0.713084 |
| B | 202 | partitioned | 1 | 32 | 33.50 | 17.50 | 11.06 | 104640 | 0 | 0 | 0.729701 |
| B | 202 | partitioned | 2 | 0 | 5.00 | 5.00 | 4.64 | 2400 | 0 | 0 | 0.585486 |
| B | 202 | partitioned | 2 | 2 | 6.92 | 6.92 | 6.10 | 4400 | 0 | 0 | 0.625779 |
| B | 202 | partitioned | 2 | 8 | 12.83 | 12.83 | 8.73 | 15072 | 0 | 0 | 0.713084 |
| B | 202 | partitioned | 2 | 32 | 36.00 | 19.00 | 12.02 | 121440 | 0 | 0 | 0.729701 |
| B | 202 | shared | 1 | 0 | 2.50 | 2.50 | 2.45 | 480 | 0 | 0 | 0.200944 |
| B | 202 | shared | 1 | 2 | 4.42 | 4.42 | 4.19 | 1568 | 0 | 0 | 0.400783 |
| B | 202 | shared | 1 | 8 | 10.33 | 10.33 | 8.91 | 9392 | 0 | 0 | 0.400783 |
| B | 202 | shared | 1 | 32 | 33.50 | 33.50 | 21.70 | 104640 | 0 | 0 | 0.433109 |
| B | 202 | shared | 2 | 0 | 5.00 | 5.00 | 4.65 | 2400 | 0 | 0 | 0.355407 |
| B | 202 | shared | 2 | 2 | 6.92 | 6.92 | 6.29 | 4400 | 0 | 0 | 0.400783 |
| B | 202 | shared | 2 | 8 | 12.83 | 12.83 | 10.65 | 15072 | 0 | 0 | 0.448243 |
| B | 202 | shared | 2 | 32 | 36.00 | 36.00 | 22.71 | 121440 | 0 | 0 | 0.456944 |
