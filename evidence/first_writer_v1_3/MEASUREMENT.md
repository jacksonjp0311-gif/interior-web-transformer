# What the first sparse deposit preserves

**Pooling the same four written rows recovered a cue-bearing direction.** The independently enrolled reader on their normalized sum recovered 46/64 familiar cue identities and 61/64 unseen identities in the 32-way task. The reader on the flattened deposit recovered 3/64 and 9/64, respectively. The paired two-choice improvement met the preregistered criterion in both domains and replications. This is evidence about how the deposit is measured. Every candidate, including each unseen identity, had labeled reference examples. [Preregistered comparison](PROTOCOL.md) · [Raw observations](writer_predictions.jsonl)

## Why a direction can be recovered

Let $v$ be the first writer's dense value at the last prefix of the storage chunk, $w_j$ the selected nonnegative weight for slot $j$, and $d_j$ its row in this write's deposit. The same $v$ feeds every selected slot. The implemented row cap gives

$$
d_j=\frac{w_j}{\max(1,w_j\lVert v\rVert)}v,
\qquad \sum_j d_j=\left(\sum_j\frac{w_j}{\max(1,w_j\lVert v\rVert)}\right)v .
$$

The coefficient of $v$ in the sum is positive whenever $v$ is nonzero and at least one slot has positive weight. The normalized sum therefore equals $v/\lVert v\rVert$ in exact arithmetic. When all four selected rows saturate, each is $v/\lVert v\rVert$ and the sum has norm four. In that case a flattened, uncentered cosine comparison of two deposits with supports $S,T$ multiplies the cosine between their value directions by $|S\cap T|/4$. This identity illustrates how the same directions can look different in slot coordinates. The actual classifier also centers observations and averages prototypes from separate contexts. Its score must be measured directly. [Write reconstruction and readers](run.py)

Every evaluation history selected four of 64 slots. All **512/512 selected rows** exceeded the cap, with uncapped norms ranging from 1.25229 to 1.60284. Weights ranged from 0.249208 to 0.250999. In total, 27 slots were used across the 128 histories, and 56 of the 64 twin pairs differed in at least one selected slot. The slot-sum norms lay between 3.9999995 and 4.0000005. The actual first bank matched the reconstructed recurrence with maximum absolute discrepancy zero. The fifth bank matched the carried state exactly. [Per-history routing and numerical checks](writer_predictions.jsonl)

| Cues | Rep. | Distinct slots used (of 64) | Selected rows capped (of 128) | Twin support overlap, median [min, max] (of 4) | Maximum direction coordinate error |
|---|---|---|---|---|---|
| Familiar | A | 19 | 128 | 3 [1, 4] | 1.12e-08 |
| Familiar | B | 17 | 128 | 3 [2, 4] | 7.45e-09 |
| Unseen | A | 22 | 128 | 2 [1, 4] | 1.12e-08 |
| Unseen | B | 20 | 128 | 2 [1, 3] | 7.45e-09 |

The largest coordinate difference between the two unit directions was $1.12\times10^{-8}$ across evaluation streams and the same to three significant figures in the separate calibration/reference streams. Over the evaluation rows, the largest absolute difference between the reported cosine and one was $3.11\times10^{-15}$, within double-precision reduction error. No stage-specific reader hit the reference-scale floor. [Calibration receipt](calibration.json)

## Matched reader comparison

Each pair was read with its own feature, its donor's feature and a literal zero. Two-choice accuracy credits ties by one half. All readers were fixed before evaluation. The table compares own-state results. Intervals are pointwise 95% paired bootstrap intervals from 20,000 resamples of whole contexts. Both twins and both domains stay together in a draw. Each replication contains 16 independent contexts. Paired gains reflect the same target evaluated through two views.

| Cues | Rep. | Flat deposit two-choice % [95% CI] | Pooled direction two-choice % [95% CI] | Paired gain, pp [95% CI] | 32-way hits, flat / pooled (of 32) | 32-way gain, pp [95% CI] |
|---|---|---|---|---|---|---|
| Familiar | A | 62.50 [50.00, 75.00] | 96.88 [90.62, 100.00] | 34.38 [21.88, 50.00] | 2 / 21 | 59.38 [40.62, 78.12] |
| Familiar | B | 50.00 [50.00, 50.00] | 93.75 [84.38, 100.00] | 43.75 [34.38, 50.00] | 1 / 25 | 75.00 [53.12, 90.62] |
| Unseen | A | 65.62 [56.25, 78.12] | 100.00 [100.00, 100.00] | 34.38 [21.88, 43.75] | 4 / 30 | 81.25 [65.62, 93.75] |
| Unseen | B | 68.75 [56.25, 81.25] | 100.00 [100.00, 100.00] | 31.25 [18.75, 43.75] | 5 / 31 | 81.25 [65.62, 93.75] |

Across all 128 lanes, the normalized dense-value reader and the normalized deposit-sum reader made identical two-choice decisions and had identical 32-way winners. The maximum absolute difference in their mean symmetric margin across the four panels was $5.85\times10^{-7}$ in reference-dispersion units. Their paired two-choice and 32-way gains were zero in every context. The margins vary across domains and replications. Within a panel they agreed for the two directions. [All margins and intervals](summary.json)

For the slot-sum reader the familiar pooled counts were 46 correct-bank, zero swapped and two zero-state hits out of 64. The unseen counts were 61, zero and two. For the flat deposit the corresponding counts were 3, 3 and 2 on familiar cues and 9, 2 and 2 on unseen cues. The own-minus-swapped advantage of the slot-sum reader shows that its judgments depended on which observed deposit it received. The original copy-grammar ridge's independent positive-control result was 50/64 correct versus 0/64 swapped and 2/64 zero. It read the final committed bank on a different grammar. [Keyed raw rows](writer_predictions.jsonl) · [Original-grammar rows](positive_predictions.jsonl)

## Earliest measured declines

The common writer input feeds two parallel branches. On familiar cues, the earliest replicated declines were **input to dense value** and **input to address scores**. Both downstream representations still met the strong discrimination threshold. The first weak familiar representations were the selected-slot mask/weights on the address path and the flattened uncapped matrix on the value path. The additional address-to-selection and value-to-routing declines each failed to qualify in A despite their larger point estimates in B. On unseen cues, all measured representations met the strong-discrimination threshold. The earliest replicated paired decline on the value path was **dense value to routed matrix**. No address-path edge met the decline criteria in both replications. In particular the unseen A estimate for address-to-selection had a lower paired endpoint of zero. [Replication decisions and paths](summary.json)

| Paired decline in two-choice accuracy, pp | Familiar A | Familiar B | Unseen A | Unseen B |
|---|---|---|---|---|
| input → value | 28.12 [12.50, 40.62] | 21.88 [9.38, 34.38] | 12.50 [3.12, 25.00] | 0.00 [0.00, 0.00] |
| input → address | 25.00 [12.50, 37.50] | 15.62 [6.25, 28.12] | 18.75 [6.25, 31.25] | 6.25 [0.00, 15.62] |
| address → mask | 9.38 [-9.38, 28.12] | 37.50 [25.00, 50.00] | 15.62 [0.00, 31.25] | 25.00 [12.50, 37.50] |
| address → weights | 9.38 [-9.38, 28.12] | 34.38 [21.88, 43.75] | 15.62 [0.00, 31.25] | 25.00 [12.50, 37.50] |
| value → routed | 9.38 [-9.38, 28.12] | 28.12 [15.62, 40.62] | 21.88 [6.25, 37.50] | 31.25 [18.75, 43.75] |
| weights → routed | 3.12 [0.00, 9.38] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| routed → deposit | -3.12 [-9.38, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| deposit → bank1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| bank1 → commit | 6.25 [-9.38, 21.88] | -9.38 [-18.75, 0.00] | -9.38 [-31.25, 12.50] | -12.50 [-25.00, 0.00] |

Neither domain showed a qualifying decline at the row cap. All rows saturating establishes that this operation removes the explicit scalar magnitude from each selected row under these conditions. Any relationship between the original magnitude and slot choice is outside that algebraic result. The observed rescue makes a direct explanation of weak flattened-deposit recall by disappearance of value direction untenable. The fraction of the measured loss attributable separately to addressing, to normalization before centering, or to the geometry of the flat reader remains unidentified.

## Claim boundaries

The first immediate bank satisfies $P_1=0.9P_0+0.1D$, so $D$ can be reconstructed if $P_0$ is known. The fifth committed bank also contains intervening writes and incorporates residual feedback. The single-deposit direction identity supplies no corresponding inverse for that mixed state. At the final bank the enrolled flat reader had 1/64 familiar and 11/64 unseen exact hits, with 1/64 and 0/64 on donors. Those counts are specific to that reader. No internal representation was causally perturbed during the observed forwards, and the graft's actual native read was never replaced by slot summation. The observational result supports directional recoverability for one isolated write. The earlier failures of transfer without enrollment, native transfer, capacity and utility remain part of the evidence. [Prior qualification decisions](../qualification_v1_2/GATES.md)
