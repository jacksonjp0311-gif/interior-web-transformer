# First-writer observations and paired controls

## Original-grammar positive control

A and B each used 16 new distractor triples and 32 familiar-cue streams with the historical frozen ridge. This copy task preserves the format of the original 69/100 panel. The keyed task below uses separate streams, cue positions and readers. In both tasks a donor is the other member of the same twin pair. [Positive-control rows](positive_predictions.jsonl) · [Historical result](../matched/RESULTS.md)

| Replication | Own / donor / zero hits | Own accuracy % [95% CI] | Own − donor, pp [CI] | Own − zero, pp [CI] | Symmetric margin [CI] | Two-choice % [CI] | Gate |
|---|---|---|---|---|---|---|---|
| A | 26 / 0 / 1 of 32 | 81.2 [68.8, 93.8] | 81.2 [68.8, 93.8] | 78.1 [62.5, 90.6] | 0.218 [0.188, 0.247] | 100.0 [100.0, 100.0] | PASS |
| B | 24 / 0 / 1 of 32 | 75.0 [53.1, 93.8] | 75.0 [53.1, 93.8] | 71.9 [50.0, 90.6] | 0.227 [0.183, 0.272] | 96.9 [90.6, 100.0] | PASS |
| pooled | 50 / 0 / 2 of 64 | 78.1 [65.6, 89.1] | 78.1 [65.6, 89.1] | 75.0 [62.5, 85.9] | 0.222 [0.196, 0.249] | 98.4 [95.3, 100.0] | descriptive |

## Matched keyed streams

Both lanes of each twin and both domains of each context share the bootstrap draw. Every replication-by-domain cell contains 16 contexts, hence 32 streams. All stage readers were enrolled separately on independent labeled reference contexts. The margin is half the difference in the two banks’ preferences for the same two cue IDs, and is measured in that stage reader’s reference score dispersions. The two-choice measure awards half credit to a tie. The exact columns count top-1 hits among all 32 candidates. D is the mean Euclidean distance between the two feature vectors in a twin, using flattened slot matrices where applicable. Its units depend on the representation. [Calibration](calibration.json) · [Keyed trial rows](writer_predictions.jsonl)

The intervals are pointwise 95% paired context-bootstrap intervals. Each five-number distribution, each own-minus-donor and own-minus-zero contrast, and its uncertainty are available for both replications and their stratified pool in the statistical archive. Donor exchange reverses the signed symmetric margin and complements the balanced two-choice score. A shared zero observation gives zero margin and 50% two-choice accuracy. [Complete distributions and intervals](summary.json)

### Familiar cues

| Observation | Rep. | Mean D | Symmetric margin [95% CI] | Two-choice % [95% CI] | Own / donor / zero 32-way hits | Strong |
|---|---|---:|---|---|---|---|
| Writer input | A | 0.50852 | 2.922 [2.484, 3.340] | 96.9 [90.6, 100.0] | 23 / 0 / 1 | PASS |
| Writer input | B | 0.50227 | 3.149 [2.651, 3.596] | 100.0 [100.0, 100.0] | 24 / 0 / 1 | PASS |
| Dense value | A | 0.30671 | 0.635 [0.501, 0.776] | 68.8 [56.2, 81.2] | 9 / 1 / 1 | PASS |
| Dense value | B | 0.30006 | 1.320 [1.082, 1.553] | 78.1 [65.6, 90.6] | 10 / 0 / 1 | PASS |
| Address logits | A | 0.054558 | 0.969 [0.752, 1.205] | 71.9 [59.4, 84.4] | 4 / 1 / 1 | PASS |
| Address logits | B | 0.050138 | 1.489 [1.200, 1.782] | 84.4 [71.9, 93.8] | 6 / 0 / 1 | PASS |
| Binary slot mask | A | 1.4852 | 0.416 [0.095, 0.762] | 62.5 [50.0, 75.0] | 3 / 0 / 1 | FAIL |
| Binary slot mask | B | 1.2589 | -0.055 [-0.388, 0.272] | 46.9 [40.6, 50.0] | 1 / 1 / 1 | FAIL |
| Top-four weights | A | 0.37111 | 0.416 [0.096, 0.762] | 62.5 [50.0, 75.0] | 3 / 0 / 1 | FAIL |
| Top-four weights | B | 0.31446 | -0.054 [-0.386, 0.273] | 50.0 [50.0, 50.0] | 1 / 1 / 1 | FAIL |
| Uncapped routed matrix | A | 2.1618 | 0.431 [0.105, 0.784] | 59.4 [46.9, 71.9] | 2 / 1 / 1 | FAIL |
| Uncapped routed matrix | B | 1.8483 | -0.055 [-0.390, 0.275] | 50.0 [50.0, 50.0] | 1 / 1 / 1 | FAIL |
| Capped deposit | A | 1.4967 | 0.419 [0.097, 0.766] | 62.5 [50.0, 75.0] | 2 / 1 / 1 | FAIL |
| Capped deposit | B | 1.2831 | -0.051 [-0.380, 0.275] | 50.0 [50.0, 50.0] | 1 / 2 / 1 | FAIL |
| First updated bank | A | 0.14967 | 0.419 [0.097, 0.766] | 62.5 [50.0, 75.0] | 2 / 1 / 1 | FAIL |
| First updated bank | B | 0.12831 | -0.051 [-0.380, 0.275] | 50.0 [50.0, 50.0] | 1 / 2 / 1 | FAIL |
| Final committed bank | A | 0.25919 | 0.073 [-0.165, 0.302] | 56.2 [50.0, 65.6] | 1 / 0 / 1 | FAIL |
| Final committed bank | B | 0.30603 | 0.460 [0.213, 0.713] | 59.4 [50.0, 68.8] | 0 / 1 / 1 | FAIL |
| Unit dense value | A | 0.051534 | 2.783 [2.393, 3.142] | 96.9 [90.6, 100.0] | 21 / 0 / 1 | PASS |
| Unit dense value | B | 0.051518 | 3.021 [2.529, 3.458] | 93.8 [84.4, 100.0] | 25 / 0 / 1 | PASS |
| Pooled deposit direction | A | 0.051534 | 2.783 [2.393, 3.142] | 96.9 [90.6, 100.0] | 21 / 0 / 1 | PASS |
| Pooled deposit direction | B | 0.051518 | 3.021 [2.529, 3.458] | 93.8 [84.4, 100.0] | 25 / 0 / 1 | PASS |

### Unseen cues

| Observation | Rep. | Mean D | Symmetric margin [95% CI] | Two-choice % [95% CI] | Own / donor / zero 32-way hits | Strong |
|---|---|---:|---|---|---|---|
| Writer input | A | 0.71863 | 3.513 [3.202, 3.810] | 100.0 [100.0, 100.0] | 30 / 0 / 1 | PASS |
| Writer input | B | 0.77273 | 3.692 [3.429, 3.972] | 100.0 [100.0, 100.0] | 31 / 0 / 1 | PASS |
| Dense value | A | 0.42865 | 1.421 [1.211, 1.649] | 87.5 [75.0, 96.9] | 17 / 1 / 1 | PASS |
| Dense value | B | 0.45682 | 2.900 [2.557, 3.276] | 100.0 [100.0, 100.0] | 22 / 0 / 1 | PASS |
| Address logits | A | 0.073768 | 1.540 [1.314, 1.762] | 81.2 [68.8, 93.8] | 12 / 0 / 1 | PASS |
| Address logits | B | 0.08143 | 2.036 [1.739, 2.359] | 93.8 [84.4, 100.0] | 13 / 1 / 1 | PASS |
| Binary slot mask | A | 1.619 | 0.641 [0.281, 1.028] | 65.6 [56.2, 78.1] | 4 / 0 / 1 | PASS |
| Binary slot mask | B | 1.8731 | 0.906 [0.560, 1.248] | 68.8 [56.2, 81.2] | 5 / 2 / 1 | PASS |
| Top-four weights | A | 0.40455 | 0.641 [0.283, 1.029] | 65.6 [56.2, 78.1] | 4 / 0 / 1 | PASS |
| Top-four weights | B | 0.46799 | 0.905 [0.560, 1.247] | 68.8 [56.2, 81.2] | 5 / 2 / 1 | PASS |
| Uncapped routed matrix | A | 2.3653 | 0.664 [0.301, 1.061] | 65.6 [56.2, 78.1] | 4 / 0 / 1 | PASS |
| Uncapped routed matrix | B | 2.6753 | 0.910 [0.564, 1.252] | 68.8 [56.2, 81.2] | 4 / 2 / 1 | PASS |
| Capped deposit | A | 1.6485 | 0.648 [0.288, 1.037] | 65.6 [56.2, 78.1] | 4 / 0 / 1 | PASS |
| Capped deposit | B | 1.877 | 0.910 [0.564, 1.251] | 68.8 [56.2, 81.2] | 5 / 2 / 1 | PASS |
| First updated bank | A | 0.16485 | 0.648 [0.288, 1.037] | 65.6 [56.2, 78.1] | 4 / 0 / 1 | PASS |
| First updated bank | B | 0.1877 | 0.910 [0.564, 1.251] | 68.8 [56.2, 81.2] | 5 / 2 / 1 | PASS |
| Final committed bank | A | 0.29122 | 1.015 [0.659, 1.381] | 75.0 [59.4, 87.5] | 3 / 0 / 1 | PASS |
| Final committed bank | B | 0.33811 | 1.295 [0.893, 1.767] | 81.2 [68.8, 93.8] | 8 / 0 / 1 | PASS |
| Unit dense value | A | 0.07346 | 3.950 [3.622, 4.265] | 100.0 [100.0, 100.0] | 30 / 0 / 1 | PASS |
| Unit dense value | B | 0.078478 | 3.785 [3.527, 4.043] | 100.0 [100.0, 100.0] | 31 / 0 / 1 | PASS |
| Pooled deposit direction | A | 0.07346 | 3.950 [3.622, 4.265] | 100.0 [100.0, 100.0] | 30 / 0 / 1 | PASS |
| Pooled deposit direction | B | 0.078478 | 3.785 [3.527, 4.043] | 100.0 [100.0, 100.0] | 31 / 0 / 1 | PASS |

## Paired differences in balanced two-choice accuracy

Entries are the first named observation minus the second, in percentage points. A material decline requires the earlier observation to be strong and the paired decline to reach ten points with a positive lower endpoint in both replications. Mask and weights are two views of the same selection. The input-to-deposit anchor compares the endpoints of the original v1.2 transition. The last two rows assess the alternative reading of the same deposit. [Prespecified definitions](PROTOCOL.md)

| First minus second | Familiar A [CI] | Familiar B [CI] | Unseen A [CI] | Unseen B [CI] | Replicated decision, familiar / unseen |
|---|---|---|---|---|---|
| Writer input − Dense value | 28.1 [12.5, 40.6] | 21.9 [9.4, 34.4] | 12.5 [3.1, 25.0] | 0.0 [0.0, 0.0] | PASS / FAIL |
| Writer input − Address logits | 25.0 [12.5, 37.5] | 15.6 [6.2, 28.1] | 18.8 [6.2, 31.2] | 6.2 [0.0, 15.6] | PASS / FAIL |
| Address logits − Binary slot mask | 9.4 [-9.4, 28.1] | 37.5 [25.0, 50.0] | 15.6 [0.0, 31.2] | 25.0 [12.5, 37.5] | FAIL / FAIL |
| Address logits − Top-four weights | 9.4 [-9.4, 28.1] | 34.4 [21.9, 43.8] | 15.6 [0.0, 31.2] | 25.0 [12.5, 37.5] | FAIL / FAIL |
| Binary slot mask − Top-four weights | 0.0 [0.0, 0.0] | -3.1 [-9.4, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | descriptive |
| Dense value − Uncapped routed matrix | 9.4 [-9.4, 28.1] | 28.1 [15.6, 40.6] | 21.9 [6.2, 37.5] | 31.2 [18.8, 43.8] | FAIL / PASS |
| Top-four weights − Uncapped routed matrix | 3.1 [0.0, 9.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | FAIL / FAIL |
| Uncapped routed matrix − Capped deposit | -3.1 [-9.4, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | FAIL / FAIL |
| Capped deposit − First updated bank | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | FAIL / FAIL |
| First updated bank − Final committed bank | 6.2 [-9.4, 21.9] | -9.4 [-18.8, 0.0] | -9.4 [-31.2, 12.5] | -12.5 [-25.0, 0.0] | FAIL / FAIL |
| Writer input − Capped deposit | 34.4 [21.9, 50.0] | 50.0 [50.0, 50.0] | 34.4 [21.9, 43.8] | 31.2 [18.8, 43.8] | PASS / PASS |
| Pooled deposit direction − Capped deposit | 34.4 [21.9, 50.0] | 43.8 [34.4, 50.0] | 34.4 [21.9, 43.8] | 31.2 [18.8, 43.8] | PASS / PASS |
| Unit dense value − Pooled deposit direction | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | PASS / PASS |

## Reading the first transitions

The value and address projections share the same input. A material drop can have a later stage that is still strongly discriminative. Conversely a weak criterion result can occur without a qualifying paired decline. The table distinguishes the first observation that missed the strong gate from the first edge with a replicated material decline along each specified path. An address-only measurement asks whether the selected locations carry identity. Content can still be available in the values deposited there.

| Domain | Path | First observation below replicated strong gate | First replicated material decline | Historical anchor |
|---|---|---|---|---|
| Familiar | value | Uncapped routed matrix | Writer input → Dense value | PASS |
| Familiar | address weights | Top-four weights | Writer input → Address logits | PASS |
| Familiar | address mask | Binary slot mask | Writer input → Address logits | PASS |
| Unseen | value | All passed | Dense value → Uncapped routed matrix | PASS |
| Unseen | address weights | All passed | None observed | PASS |
| Unseen | address mask | All passed | None observed | PASS |

On familiar cues, the earliest replicated declines appeared at **both projections**. On unseen cues, the earliest qualified internal decline appeared from dense value to the flattened uncapped routed matrix. All measured unseen representations still met the strong-discrimination threshold. Neither domain showed a qualifying additional fall when capping the routed matrix or applying the first bank update. A fixed reader's ability to distinguish the pair also depended on the numeric representation of dense value itself. Normalizing the value before calibrating and applying its reader yielded higher two-choice accuracy on both familiar replications.

## What can be recovered from the isolated deposit

On the 128 keyed lanes, all four selected rows were subject to the norm cap. In exact arithmetic each saturated row is the unit dense value. Summing the rows and normalizing recovered that direction with a maximum absolute coordinate discrepancy of **1.12 × 10⁻⁸** across the observed lanes. The paired two-choice accuracies for this view and the unit-value view matched in every twin, and the absolute differences between their mean symmetric margins were below **6 × 10⁻⁷** in all four panels. The reconstructed first-bank recurrence matched the measured first bank on every lane. [Per-lane support, weights and cap checks](writer_predictions.jsonl)

Reading the same capped deposit through its pooled direction gave **46/64 familiar** and **61/64 unseen** exact hits under candidate enrollment. The flattened reader gave **3/64** and **9/64**. The two readers shared the frozen reference contexts and the calibration method. Both the replicated rescue and direction-agreement gates passed for each cue domain. This establishes measurement sensitivity to how the deposit is presented to the reader. At the end of the chunk the enrolled reader of the full flattened bank had **1/64** familiar and **11/64** unseen exact hits. The isolated first deposit and the fifth committed bank are distinct observations. A later bank combines multiple writes, and the study leaves its recoverable content and Qwen's causal use of that content unresolved. [Scores and paired intervals](summary.json)

An independent lane-by-lane recount reproduced 1,341 point estimates covering own, donor and zero observations, paired contrasts, twin distances, the original control and all reported transitions. Direct resampling of saved twin outcomes also reproduced 387 paired 95% intervals. Each decision uses both independent input replications, with a single shared frozen model and adapter. [Gate criteria](PROTOCOL.md) · [All gate outcomes](summary.json)
