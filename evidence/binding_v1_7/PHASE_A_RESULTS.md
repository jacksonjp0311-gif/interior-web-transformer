# Historical crossed-binding audit

The fixed historical writer and native reader saw the same two values in crossed assignments A and C. Reversing their assignments changes which value each question should retrieve. Each replication has four independent contexts and 16 crossed query decisions (two assignments × two queried keys × four contexts). The one-value edits and order reversal use those same contexts. Replications A and B have disjoint word alphabets.

In replication A, the first unmet landmark was 1 · writer input (D interval, 65% two-choice, 10-point swap gain, swap gain interval). 0/45 physical stage readers passed. In replication B, the first unmet landmark was 1 · writer input (D interval, 65% two-choice, 10-point swap gain, swap gain interval). 0/45 physical stage readers passed. No physical-stage reader met the diagnostic criterion in both replications. This limits localization to what these readers could measure.

The six landmarks used in this summary are the first writer input, fifth committed bank, first query mixture and projection, fifth post-addition residual and native head. This is a descriptive traversal. Dense address, top-k address and dense value are parallel features. Input/value/deposit readers see both chronological write snapshots, whereas a commit reader sees only the named splice's second-event bank. The five writer features therefore do not form a serial causal ablation. Native recall is an observed output of the historical path; the external stage and ideal-control readers never feed it an answer.

## Native output and diagnostic controls

Intervals are pointwise percentiles from all 256 ordered resamples of four whole contexts with replacement. Percentages use the 16 crossed query decisions per replication. Candidate recall uses the split's 32 words. Full recall uses Qwen's unrestricted vocabulary. Native D is in logits. All other D values are in their respective external score units.

| Rep. | Native bank | D [95%] | Two-choice % [95%] | 32-way hits (% [95%]) | Full hits (% [95%]) | Full NLL, nats [95%] |
|---|---:|---:|---:|---:|---:|---:|
| A | own | 0.0102 [-0.000871, 0.0296] | 50 [50, 50] | 1/16 (6.25 [0, 18.75]%) | 0/16 (0 [0, 0]%) | 13.706 [12.737, 14.369] |
| A | swapped | -0.0102 [-0.0296, 0.000871] | 50 [50, 50] | 1/16 (6.25 [0, 18.75]%) | 0/16 (0 [0, 0]%) | 13.716 [12.737, 14.37] |
| A | zero | 0 [0, 0] | 50 [50, 50] | 0/16 (0 [0, 0]%) | 0/16 (0 [0, 0]%) | 14.183 [13.384, 14.814] |
| A | cross_context | 0.000119 [-2.84e-05, 0.000232] | 50 [50, 50] | 1/16 (6.25 [0, 18.75]%) | 0/16 (0 [0, 0]%) | 13.74 [12.761, 14.409] |
| B | own | 0.000475 [-0.000205, 0.00133] | 50 [50, 50] | 0/16 (0 [0, 0]%) | 0/16 (0 [0, 0]%) | 14.894 [14.489, 15.399] |
| B | swapped | -0.000475 [-0.00133, 0.000205] | 50 [50, 50] | 0/16 (0 [0, 0]%) | 0/16 (0 [0, 0]%) | 14.895 [14.489, 15.401] |
| B | zero | 0 [0, 0] | 50 [50, 50] | 0/16 (0 [0, 0]%) | 0/16 (0 [0, 0]%) | 15.455 [14.914, 15.997] |
| B | cross_context | 0.00634 [-0.00452, 0.02] | 50 [50, 50] | 0/16 (0 [0, 0]%) | 0/16 (0 [0, 0]%) | 14.881 [14.446, 15.41] |

| Diagnostic control | Rep. | D [95%] | Two-choice % [95%] | 32-way hits | Own−swap, pp [95%] | Vote |
|---|---:|---:|---:|---:|---:|---:|
| query only | A | 0 [0, 0] | 50 [50, 50] | 2/16 | 0 [0, 0] | FAIL |
| query only | B | 0 [0, 0] | 50 [50, 50] | 0/16 | 0 [0, 0] | FAIL |
| order plus query | A | 0 [0, 0] | 50 [50, 50] | 2/16 | 0 [0, 0] | FAIL |
| order plus query | B | 0 [0, 0] | 50 [50, 50] | 0/16 | 0 [0, 0] | FAIL |
| given both values | A | 0 [0, 0] | 50 [50, 50] | 8/16 | 0 [0, 0] | FAIL |
| given both values | B | 0 [0, 0] | 50 [50, 50] | 8/16 | 0 [0, 0] | FAIL |
| given orthogonal keys and values | A | 0.901 [0.853, 0.929] | 100 [100, 100] | 16/16 | 100 [100, 100] | PASS |
| given orthogonal keys and values | B | 0.921 [0.884, 0.959] | 100 [100, 100] | 16/16 | 100 [100, 100] | PASS |
| given matched random keys and values | A | 0.812 [0.747, 0.877] | 100 [100, 100] | 16/16 | 100 [100, 100] | PASS |
| given matched random keys and values | B | 0.939 [0.788, 1.058] | 100 [100, 100] | 16/16 | 100 [100, 100] | PASS |
| given independent random read/write keys and values | A | -0.0228 [-0.0566, 0.0106] | 50 [50, 50] | 6/16 | 0 [0, 0] | FAIL |
| given independent random read/write keys and values | B | 0.0444 [-0.00998, 0.101] | 75 [50, 100] | 6/16 | 50 [0, 100] | FAIL |

The bag, orthogonal and random controls receive the identities of both stored values. The associative controls also receive idealized address assignments. Matched random keys share a dictionary between write and read. Independent random keys have a second read dictionary. Their bank shape matches the historical bank and all candidate vectors use the fixed lexical embedding Gram. Query-only and order-plus-query predictions are external baselines trained on the same four training contexts. [Exact controls and assumptions](MATH.md)

## Which stages preserve the measured interaction?

A stage passes only if the lower interval endpoint for D is positive, correct-bank two-choice accuracy is at least 65%, and its paired gain over reciprocal swap is at least 10 points with positive lower endpoint, separately in A and B.

| Measured feature sequence | A earliest unmet criterion | B earliest unmet criterion |
|---|---:|---:|
| First writer, value branch | 1 · writer input (D interval, 65% two-choice, 10-point swap gain, swap gain interval) | 1 · writer input (D interval, 65% two-choice, 10-point swap gain, swap gain interval) |
| First writer, address branch | 1 · writer input (D interval, 65% two-choice, 10-point swap gain, swap gain interval) | 1 · writer input (D interval, 65% two-choice, 10-point swap gain, swap gain interval) |
| Query access to first read | 5 · committed bank (D interval, 65% two-choice, 10-point swap gain, swap gain interval) | 5 · committed bank (D interval, 65% two-choice, 10-point swap gain, swap gain interval) |
| Late read to native answer | 5 · query mixture (D interval, 65% two-choice, 10-point swap gain, swap gain interval) | 5 · query mixture (D interval, 65% two-choice, 10-point swap gain, swap gain interval) |

| Splice · feature | A D [95%] | A two-choice % [95%] | A 32-way | A vote | B D [95%] | B two-choice % [95%] | B 32-way | B vote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · writer input | -3.16e-05 [-0.000111, 2.18e-05] | 50 [50, 50] | 2/16 | FAIL | -2.98e-05 [-7.23e-05, 1.28e-05] | 50 [50, 50] | 2/16 | FAIL |
| 1 · dense address | 3.6e-06 [-0.000102, 0.000114] | 50 [50, 50] | 2/16 | FAIL | 2.38e-05 [-6.38e-05, 0.000138] | 50 [50, 50] | 2/16 | FAIL |
| 1 · top-k address | -1.74e-05 [-0.000493, 0.000376] | 50 [50, 50] | 1/16 | FAIL | -0.000214 [-0.000476, 3.16e-05] | 50 [50, 50] | 0/16 | FAIL |
| 1 · dense value | -1.23e-05 [-4.77e-05, 1.39e-05] | 50 [50, 50] | 0/16 | FAIL | -3.17e-05 [-9.35e-05, 3.01e-05] | 50 [50, 50] | 0/16 | FAIL |
| 1 · capped deposit | -1.84e-05 [-0.000494, 0.000374] | 50 [50, 50] | 1/16 | FAIL | -0.000208 [-0.00047, 4e-05] | 50 [50, 50] | 0/16 | FAIL |
| 1 · committed bank | -8.09e-05 [-0.000229, 6.67e-05] | 50 [50, 50] | 2/16 | FAIL | 1.72e-05 [-0.000171, 0.000272] | 50 [50, 50] | 0/16 | FAIL |
| 1 · query mixture | 1.61e-05 [-5.07e-06, 5.15e-05] | 50 [50, 50] | 2/16 | FAIL | 9.17e-06 [-5.42e-06, 2.96e-05] | 50 [50, 50] | 0/16 | FAIL |
| 1 · projected injection | 6.93e-06 [-5.57e-05, 7.68e-05] | 50 [50, 50] | 0/16 | FAIL | 2.93e-05 [-3.03e-05, 9.63e-05] | 50 [50, 50] | 2/16 | FAIL |
| 1 · post-addition residual | 1.28e-08 [-2.48e-08, 5.97e-08] | 50 [50, 50] | 2/16 | FAIL | -4.21e-09 [-1.79e-08, 9.04e-09] | 50 [50, 50] | 1/16 | FAIL |
| 2 · writer input | -2.02e-05 [-7.56e-05, 1.03e-05] | 50 [50, 50] | 2/16 | FAIL | -2.03e-05 [-4.69e-05, 6.24e-06] | 50 [50, 50] | 0/16 | FAIL |
| 2 · dense address | -4.19e-05 [-0.000102, 5.14e-06] | 50 [50, 50] | 2/16 | FAIL | -3.42e-05 [-4.96e-05, -1e-05] | 50 [50, 50] | 2/16 | FAIL |
| 2 · top-k address | 3.23e-05 [-0.000224, 0.00024] | 50 [50, 50] | 2/16 | FAIL | 1.95e-05 [-1.32e-07, 5.84e-05] | 50 [50, 50] | 0/16 | FAIL |
| 2 · dense value | -8.71e-06 [-3.43e-05, 8.41e-06] | 50 [50, 50] | 2/16 | FAIL | -1.23e-05 [-3.14e-05, 3.78e-06] | 50 [50, 50] | 0/16 | FAIL |
| 2 · capped deposit | 3.07e-05 [-0.000226, 0.000236] | 50 [50, 50] | 2/16 | FAIL | 1.79e-05 [-2.89e-06, 5.66e-05] | 50 [50, 50] | 0/16 | FAIL |
| 2 · committed bank | -5.33e-05 [-0.000284, 0.000149] | 50 [50, 50] | 0/16 | FAIL | 6.79e-05 [-5.68e-05, 0.000238] | 50 [50, 50] | 0/16 | FAIL |
| 2 · query mixture | 2.78e-06 [-8.73e-06, 1.49e-05] | 50 [50, 50] | 2/16 | FAIL | -7.24e-06 [-4.44e-05, 1.4e-05] | 50 [50, 50] | 0/16 | FAIL |
| 2 · projected injection | -6e-05 [-8.15e-05, -3.85e-05] | 50 [50, 50] | 0/16 | FAIL | -2.15e-05 [-8.61e-05, 1.48e-05] | 50 [50, 50] | 2/16 | FAIL |
| 2 · post-addition residual | 4.17e-06 [-1.07e-07, 1.26e-05] | 50 [50, 50] | 2/16 | FAIL | 3.18e-08 [-9.99e-08, 1.37e-07] | 50 [50, 50] | 2/16 | FAIL |
| 3 · writer input | -2.16e-05 [-7.5e-05, 1.01e-05] | 50 [50, 50] | 2/16 | FAIL | -1.9e-05 [-4.2e-05, 3.98e-06] | 50 [50, 50] | 0/16 | FAIL |
| 3 · dense address | 1.4e-05 [-2.54e-05, 5.51e-05] | 50 [50, 50] | 2/16 | FAIL | -2.09e-05 [-4.46e-05, -1.75e-06] | 50 [50, 50] | 0/16 | FAIL |
| 3 · top-k address | -0.00022 [-0.000577, -1.7e-05] | 50 [50, 50] | 0/16 | FAIL | -0.000355 [-0.000945, 3.24e-07] | 50 [50, 50] | 0/16 | FAIL |
| 3 · dense value | 2.49e-06 [-1.11e-05, 1.9e-05] | 56.25 [50, 68.75] | 2/16 | FAIL | -2.66e-06 [-2.64e-05, 2.1e-05] | 50 [50, 50] | 0/16 | FAIL |
| 3 · capped deposit | -0.00022 [-0.000579, -1.81e-05] | 50 [50, 50] | 0/16 | FAIL | -0.000344 [-0.000941, 1.73e-05] | 43.75 [31.25, 50] | 0/16 | FAIL |
| 3 · committed bank | -0.000109 [-0.000345, 0.000127] | 43.75 [31.25, 50] | 0/16 | FAIL | 0.000112 [3.69e-05, 0.000187] | 50 [50, 50] | 0/16 | FAIL |
| 3 · query mixture | 2.96e-06 [-5.29e-05, 6.83e-05] | 50 [50, 50] | 2/16 | FAIL | -3.23e-05 [-0.000113, 1.5e-05] | 50 [50, 50] | 2/16 | FAIL |
| 3 · projected injection | -9.01e-05 [-0.000264, 5.27e-05] | 50 [50, 50] | 0/16 | FAIL | -3.17e-07 [-5.12e-05, 2.91e-05] | 50 [50, 50] | 2/16 | FAIL |
| 3 · post-addition residual | -9.91e-07 [-2.84e-06, -2.01e-08] | 50 [50, 50] | 2/16 | FAIL | 4.92e-07 [-1.53e-07, 1.53e-06] | 50 [50, 50] | 0/16 | FAIL |
| 4 · writer input | -2.86e-05 [-0.000105, 1.29e-05] | 50 [50, 50] | 2/16 | FAIL | -2.03e-05 [-4.67e-05, 4.66e-06] | 50 [50, 50] | 0/16 | FAIL |
| 4 · dense address | 1.68e-05 [-2.79e-05, 5.73e-05] | 50 [50, 50] | 2/16 | FAIL | -1.56e-05 [-6.98e-05, 2.18e-05] | 50 [50, 50] | 0/16 | FAIL |
| 4 · top-k address | -8.52e-05 [-0.000234, 3.38e-05] | 56.25 [50, 68.75] | 0/16 | FAIL | 0.000153 [6.92e-05, 0.000238] | 50 [50, 50] | 0/16 | FAIL |
| 4 · dense value | 2.17e-06 [-2.43e-05, 2.34e-05] | 50 [50, 50] | 2/16 | FAIL | -1.25e-05 [-4.29e-05, 1.75e-05] | 50 [50, 50] | 0/16 | FAIL |
| 4 · capped deposit | -8.16e-05 [-0.000225, 3.29e-05] | 50 [50, 50] | 0/16 | FAIL | 0.000158 [7.46e-05, 0.000242] | 50 [50, 50] | 0/16 | FAIL |
| 4 · committed bank | -8.41e-05 [-0.000307, 0.000139] | 50 [50, 50] | 0/16 | FAIL | 3.32e-05 [-7.27e-05, 0.000139] | 50 [50, 50] | 0/16 | FAIL |
| 4 · query mixture | 2.67e-05 [-5.79e-05, 0.000127] | 50 [50, 50] | 2/16 | FAIL | -0.00013 [-0.000275, 4.62e-06] | 50 [50, 50] | 1/16 | FAIL |
| 4 · projected injection | 1.18e-06 [-3.01e-05, 2.9e-05] | 50 [50, 50] | 0/16 | FAIL | -2.19e-05 [-0.000155, 7.07e-05] | 50 [50, 50] | 0/16 | FAIL |
| 4 · post-addition residual | -1.73e-06 [-4.96e-06, 1.53e-08] | 50 [50, 50] | 2/16 | FAIL | -1.49e-06 [-3.11e-06, -4.93e-08] | 50 [50, 50] | 0/16 | FAIL |
| 5 · writer input | -4.15e-05 [-0.000135, 1.52e-05] | 56.25 [50, 68.75] | 2/16 | FAIL | -2.51e-05 [-4.43e-05, -2.66e-06] | 50 [50, 50] | 1/16 | FAIL |
| 5 · dense address | -3.7e-05 [-8.15e-05, 7.56e-06] | 50 [50, 50] | 2/16 | FAIL | -9.86e-06 [-4.77e-05, 1.91e-05] | 50 [50, 50] | 0/16 | FAIL |
| 5 · top-k address | -6.43e-05 [-0.00017, 3.03e-05] | 50 [50, 50] | 0/16 | FAIL | -0.000375 [-0.000696, -5.38e-05] | 50 [50, 50] | 0/16 | FAIL |
| 5 · dense value | -3.52e-05 [-0.000121, 2.09e-05] | 50 [50, 50] | 2/16 | FAIL | -4.99e-06 [-6.99e-05, 5.39e-05] | 50 [50, 50] | 1/16 | FAIL |
| 5 · capped deposit | -7.13e-05 [-0.000197, 2.81e-05] | 50 [50, 50] | 0/16 | FAIL | -0.000346 [-0.000641, -5.19e-05] | 50 [50, 50] | 0/16 | FAIL |
| 5 · committed bank | -0.000103 [-0.000278, 7.07e-05] | 50 [50, 50] | 1/16 | FAIL | -6.38e-05 [-0.000114, -9.19e-06] | 50 [50, 50] | 0/16 | FAIL |
| 5 · query mixture | 3.47e-06 [-0.00019, 0.000246] | 50 [50, 50] | 2/16 | FAIL | -0.000107 [-0.000235, 2.09e-05] | 50 [50, 50] | 2/16 | FAIL |
| 5 · projected injection | 0.000306 [-0.000448, 0.00137] | 50 [50, 50] | 0/16 | FAIL | 0.000132 [-3.72e-05, 0.00037] | 56.25 [50, 68.75] | 2/16 | FAIL |
| 5 · post-addition residual | 9.33e-06 [1.49e-06, 1.83e-05] | 50 [50, 50] | 2/16 | FAIL | -2.16e-07 [-1.66e-06, 1.29e-06] | 50 [50, 50] | 0/16 | FAIL |

## Address geometry

Each table entry first averages A and C within a context, then averages the four context values. Intervals resample whole contexts. The measured write vectors are normalized top-k write mass. Read vectors are normalized dense attention mass. Coherence is their within-pair cosine. The entropy effective rank is computed from the two normalized Gram eigenvalues. Values near one in the rank column correspond to nearly parallel directions.

| Rep. | Splice | Write coherence [95%] | Write effective rank [95%] | Read coherence [95%] | Read effective rank [95%] | Mean matched−cross address cosine [95%] |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 0.657 [0.469, 0.813] | 1.534 [1.323, 1.749] | 0.99999954 [0.99999913, 0.99999989] | 1.00000363 [1.00000094, 1.00000681] | 0.000184 [4.82e-05, 0.000316] |
| A | 2 | 0.719 [0.563, 0.875] | 1.454 [1.228, 1.68] | 0.99999963 [0.99999937, 0.99999988] | 1.00000302 [1.00000104, 1.00000501] | 9.23e-06 [-3.61e-05, 5.29e-05] |
| A | 3 | 0.813 [0.751, 0.875] | 1.342 [1.228, 1.456] | 0.99999901 [0.99999866, 0.99999963] | 1.00000754 [1.00000286, 1.00001016] | 0.000137 [-1.41e-06, 0.000321] |
| A | 4 | 0.751 [0.658, 0.844] | 1.436 [1.285, 1.567] | 0.99999764 [0.99999644, 0.99999911] | 1.00001698 [1.00000659, 1.0000253] | 3.33e-05 [-6.57e-05, 0.000135] |
| A | 5 | 0.658 [0.565, 0.751] | 1.567 [1.457, 1.678] | 0.99998759 [0.9999808, 0.99999352] | 1.0000797 [1.00004417, 1.00011972] | 0.000239 [-0.000183, 0.000811] |
| B | 1 | 0.532 [0.344, 0.688] | 1.688 [1.531, 1.854] | 0.99999951 [0.99999931, 0.99999983] | 1.00000391 [1.00000138, 1.0000055] | 0.000181 [6.76e-05, 0.000295] |
| B | 2 | 0.813 [0.75, 0.938] | 1.343 [1.114, 1.457] | 0.99999963 [0.99999938, 0.99999987] | 1.000003 [1.00000113, 1.00000496] | -1.7e-07 [-5.92e-06, 5.85e-06] |
| B | 3 | 0.813 [0.626, 1] | 1.303 [1, 1.606] | 0.99999895 [0.99999823, 0.99999962] | 1.00000795 [1.00000311, 1.00001315] | -1.42e-05 [-4.78e-05, 5.13e-06] |
| B | 4 | 0.658 [0.564, 0.751] | 1.567 [1.456, 1.679] | 0.99999574 [0.99999313, 0.99999834] | 1.00002939 [1.00001218, 1.0000466] | 0.000213 [7.78e-06, 0.000546] |
| B | 5 | 0.689 [0.626, 0.751] | 1.53 [1.455, 1.605] | 0.99998263 [0.99997223, 0.99999285] | 1.00010804 [1.00004832, 1.00016776] | 0.000527 [0.000135, 0.000912] |

## One-value changes and chronology

The target effect is the increase in preference for the new value over the replaced value at the edited key. The collateral effect measures the same preference change when asking about the other, unchanged key. A fixed-fact break is counted only when the original 32-way winner for that other key was correct. Conditional break rates can be undefined. Reversal stability counts equal 32-way winners on A and its reverse-order history; stable wrong answers also contribute.

| Rep. | Changed fact | Target, logits [95%] | Collateral, logits [95%] | Target−collateral [95%] | Other broken / previously correct | Reversal stable % [95%] |
|---|---:|---:|---:|---:|---:|---:|
| A | change1 | -0.02 [-0.0581, -0.000268] | -0.00124 [-0.00228, -0.000332] | -0.0188 [-0.0567, 0.00053] | 0/1 | 100 [100, 100] |
| A | change2 | 0.0213 [0.0006, 0.0619] | 0.00455 [0.00132, 0.00975] | 0.0168 [-0.00883, 0.0594] | 0/0 | 100 [100, 100] |
| B | change1 | -0.035 [-0.106, 0.00129] | -0.00249 [-0.00745, 0.000803] | -0.0325 [-0.0988, 0.00114] | 0/0 | 100 [100, 100] |
| B | change2 | -0.00314 [-0.00935, 0.00229] | -0.0276 [-0.071, -0.000618] | 0.0245 [0.00124, 0.0679] | 0/0 | 100 [100, 100] |

D cancels additive query-only and bank-only preferences. Positive D alone does not guarantee correct next-token prediction. The lexical probes extrapolate from just four train contexts and predict directions restricted to the span of the training answers. The 32 candidate embeddings and the natural question are available to each external reader. A negative result leaves other readers and binding representations unresolved. With only four independent context clusters per replication, intervals have coarse resolution and are not simultaneous across stages. The 256 label shuffles use a common candidate-column permutation within each draw. [All paired diagnostics and edit effects](PHASE_A_COUNTERFACTUALS.md) · [Methods](MATH.md)

The write recurrence and mixture closure receipts, independently recomputed stage votes and analytical control counts are available alongside the frozen observations. [Raw candidate scores](audit/audit_predictions.jsonl) · [Raw geometry](audit/audit_geometry.jsonl) · [Numerical intervals and controls](audit/audit_results.json) · [Independent verification](independent_audit.json)
