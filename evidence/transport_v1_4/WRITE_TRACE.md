# First-write survival through bank accumulation and query reads

Each history supplies a first capped deposit followed by four additional writes. The tables use enrolled readers, independently calibrated for every observation, domain and replication. Candidate identities in the unseen alphabets have labeled examples in the independent reference contexts. The two 32-stream input replications share the checkpoint and adapter. [Protocol](PROTOCOL.md) · [Raw histories and query rows](writer_predictions.jsonl)

## Conditional contribution through the five writes

Let $D_i$ be the actual reconstructed deposit and $P_i=0.9P_{i-1}+0.1D_i$ the observed bank. Write $S(X)$ for the sum of slot rows. At site $s$ the first term is $F_s=0.1(0.9)^{s-1}S(D_1)$, and the remainder is $R_s=S(P_s)-F_s$. It includes the decayed near-zero initialization and later writes. The coefficient drops from 0.1 to 0.06561 by write five, conditional on those later deposits. Removing the first write could change them. The last column compares the norm of the first contribution with that of the bank sum. Interference or cancellation can lift the ratio above one. It is not an attribution of a fraction of squared energy.

| Cue panel | Write | Mean ‖bank sum‖ | Mean ‖first term‖ | Mean ‖remainder‖ | Cosine to first direction [95% interval] | First/bank norm ratio [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Familiar | 1 | 0.5546 | 0.4000 | 0.3262 | 0.814 [0.814, 0.814] | 0.721 [0.721, 0.722] |
| Familiar | 2 | 0.8493 | 0.3600 | 0.5277 | 0.936 [0.936, 0.937] | 0.424 [0.424, 0.424] |
| Familiar | 3 | 1.1425 | 0.3240 | 0.8342 | 0.965 [0.965, 0.966] | 0.284 [0.284, 0.284] |
| Familiar | 4 | 1.4142 | 0.2916 | 1.1321 | 0.974 [0.973, 0.975] | 0.206 [0.206, 0.206] |
| Familiar | 5 | 1.6541 | 0.2624 | 1.3991 | 0.976 [0.975, 0.977] | 0.159 [0.159, 0.159] |
| Unseen | 1 | 0.5546 | 0.4000 | 0.3262 | 0.814 [0.814, 0.814] | 0.721 [0.721, 0.721] |
| Unseen | 2 | 0.8491 | 0.3600 | 0.5276 | 0.936 [0.936, 0.936] | 0.424 [0.424, 0.424] |
| Unseen | 3 | 1.1424 | 0.3240 | 0.8341 | 0.965 [0.964, 0.965] | 0.284 [0.284, 0.284] |
| Unseen | 4 | 1.4140 | 0.2916 | 1.1320 | 0.974 [0.973, 0.974] | 0.206 [0.206, 0.206] |
| Unseen | 5 | 1.6518 | 0.2624 | 1.3971 | 0.975 [0.974, 0.976] | 0.159 [0.159, 0.159] |

The largest absolute element difference for the fully reconstructed recurrence on all 640 evaluated banks was 0. The fifth updated bank equaled the carried state in each lane. Means and percentile intervals above resample the 16 twin contexts in each replication 20,000 times with seed 140411. They describe the chosen four-token histories.

## Cue-specific discrimination along the primary path

The table gives pooled symmetric margin $M$, balanced two-choice accuracy and exact restricted hits. The two classification controls exchange entire twin banks or supply a zero input. At query stages the zero condition uses an actual forward from a literal zero incoming bank. Each replication separately determines its gate. Native scores are logits and the other margins use stage-specific enrollment scales. [All per-replication intervals](summary.json) · [All gates](GATES.md)

| Cue panel | Observation | Own M [95% CI] | Own two-choice % [95% CI] | 32-way hits own / donor / zero (of 64) | Strong A / B |
|---|---|---:|---:|---:|---|
| Familiar | `first` | 2.6013 [2.3331, 2.8541] | 100.00 [100.00, 100.00] | 55 / 0 / 2 | Pass / Pass |
| Familiar | `bank1` | 2.6020 [2.3340, 2.8546] | 100.00 [100.00, 100.00] | 55 / 0 / 2 | Pass / Pass |
| Familiar | `bank2` | 2.7456 [2.4753, 3.0014] | 98.44 [95.31, 100.00] | 56 / 1 / 2 | Pass / Pass |
| Familiar | `bank3` | 2.6646 [2.4048, 2.9176] | 100.00 [100.00, 100.00] | 59 / 0 / 2 | Pass / Pass |
| Familiar | `bank4` | 2.7530 [2.4866, 3.0146] | 98.44 [95.31, 100.00] | 57 / 1 / 2 | Pass / Pass |
| Familiar | `bank5` | 2.9265 [2.6471, 3.2069] | 98.44 [95.31, 100.00] | 56 / 1 / 2 | Pass / Pass |
| Familiar | `inj1` | 0.2572 [0.0779, 0.4441] | 59.38 [50.00, 68.75] | 16 / 2 / 2 | Fail / Fail |
| Familiar | `res1` | 0.2572 [0.0779, 0.4441] | 59.38 [50.00, 68.75] | 16 / 2 / 2 | Fail / Fail |
| Familiar | `inj3` | 0.0085 [-0.2024, 0.2178] | 51.56 [43.75, 59.38] | 11 / 2 / 2 | Fail / Fail |
| Familiar | `res3` | -0.0605 [-0.3234, 0.2037] | 45.31 [35.94, 54.69] | 5 / 3 / 2 | Fail / Fail |
| Familiar | `inj5` | 0.3387 [0.0664, 0.6117] | 67.19 [56.25, 76.56] | 24 / 3 / 2 | Fail / Pass |
| Familiar | `res5` | -0.0971 [-0.3659, 0.1630] | 48.44 [39.06, 57.81] | 5 / 4 / 2 | Fail / Fail |
| Familiar | `native` | -0.0032 [-0.0102, 0.0026] | 50.00 [50.00, 50.00] | 2 / 2 / 2 | Fail / Fail |
| Unseen | `first` | 4.1095 [3.9033, 4.3226] | 100.00 [100.00, 100.00] | 64 / 0 / 2 | Pass / Pass |
| Unseen | `bank1` | 4.1098 [3.9036, 4.3229] | 100.00 [100.00, 100.00] | 64 / 0 / 2 | Pass / Pass |
| Unseen | `bank2` | 4.1550 [3.9452, 4.3797] | 100.00 [100.00, 100.00] | 64 / 0 / 2 | Pass / Pass |
| Unseen | `bank3` | 4.1502 [3.9379, 4.3789] | 100.00 [100.00, 100.00] | 64 / 0 / 2 | Pass / Pass |
| Unseen | `bank4` | 4.1175 [3.9196, 4.3310] | 100.00 [100.00, 100.00] | 64 / 0 / 2 | Pass / Pass |
| Unseen | `bank5` | 4.3574 [4.2146, 4.5021] | 100.00 [100.00, 100.00] | 64 / 0 / 2 | Pass / Pass |
| Unseen | `inj1` | 0.6241 [0.4643, 0.7969] | 78.12 [68.75, 85.94] | 23 / 2 / 2 | Pass / Pass |
| Unseen | `res1` | 0.6241 [0.4643, 0.7969] | 78.12 [68.75, 85.94] | 23 / 2 / 2 | Pass / Pass |
| Unseen | `inj3` | 0.1885 [0.0737, 0.3280] | 65.62 [56.25, 75.00] | 15 / 1 / 2 | Fail / Pass |
| Unseen | `res3` | 0.1995 [0.0734, 0.3558] | 62.50 [53.12, 71.88] | 5 / 1 / 2 | Fail / Fail |
| Unseen | `inj5` | 0.7126 [0.4128, 1.0520] | 70.31 [60.94, 79.69] | 23 / 1 / 2 | Fail / Pass |
| Unseen | `res5` | 0.2014 [0.0170, 0.4134] | 59.38 [50.00, 68.75] | 9 / 3 / 2 | Fail / Fail |
| Unseen | `native` | 0.0041 [-0.0035, 0.0118] | 51.56 [50.00, 54.69] | 2 / 2 / 2 | Fail / Fail |

## Locating the first unresolved measurement

The path from bank 5 to injection 1 spans the history-to-query boundary. Comparing a learned reader injection to the post-read residual changes the representation and the enrolled template. Comparing a residual to native logits also changes the measurement rule. A drop is evidence about cue discrimination in these measurements. Native own/donor/zero interventions separately test effects on logits and recall.

- **Familiar.** Discrimination stayed strong across all five accumulated banks. It first fell below the strong criterion at the first reader injection. The paired bank-5-to-injection decline was 40.63 percentage points [25.00, 59.38] in A and 37.50 [25.00, 46.88] in B.
- **Unseen.** All five banks passed. The bank-5-to-injection decline was 21.88 points [9.38, 34.38] in both replications. The first injection and its immediate post-read residual still passed strong discrimination. In the separately prespecified survey of residuals at sites 1, 3 and 5, site 3 was the first that failed to qualify. The native head also failed.

The exact recurrence retains a scaled first-deposit term under the observed writes. A measurable component in this decomposition alone cannot tell whether a separate observer can recover the cue from the complete mixed bank. The paired reader scores and counterfactual query outcomes address those two questions independently. [Full study results](RESULTS.md)
