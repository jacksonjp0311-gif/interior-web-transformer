# IWT v3.1.0 · Readout reliability and preservation

**James Paul Jackson · HOLD at Stage 1**

The historical reader recovered every positive primary answer on fresh marked records with the common v3.0 interface. It also caused the largest loss when an unrelated read was forced into prose. The weaker v3.0 reader failed both requirements. **Neither reader qualified.**

[Protocol](PREREGISTRATION.md) · [Decision ledger](QUALIFICATION.md) · [Mathematical audit](MATH.md) · [Portable replay](REPLAY.md) · [Resource report](COSTS.md) · [White paper](../../WHITEPAPER.md)

## Where the 344 failures occurred

The original v2.6 implementation reproduced **1,824/1,824** archived primary traces on the registered sequence, membership, activity, raw winner and termination checks. It retained exactly 1,629/1,632 positive answers. The original selector and transaction rules were included in that test. The subsequent reader comparison gives both arms the v3.0 parser and quarantine wrapper. The improved score on a different book cannot be assigned to the parser alone. [Historical replay](results/seal/historical.jsonl)

For every [archived first-token miss](results/seal/failures.jsonl) we reconstructed the history and the query residual, recovered the original wrong winner and tested the same read vector at other strengths. In **344/344**, routing was active, the raw direction favored the requested token, and the applied gain fell below that token’s first winning interval. Median applied gain was 0.05775 and the median lower endpoint was 0.07417. The median within-row ratio of threshold to applied gain was 1.251. The strongest competitor led by a median 1.50 logits. The B_gate counterfactual and the v3.0 scalar cap each recovered all 344 first tokens. These are selected failures and repeated contexts. Neither counterfactual is an independent end-to-end recovery rate.

The intervention localizes those failures to **insufficient read strength against the base residual’s output competition**. A correct raw winner is evidence about direction, while the measured change of native winner on the same residual is direct evidence of the gain effect. No answer-derived threshold is used in generation.

The affine numerator and RMS denominator predicted the frozen head to within 0.000030 absolute logit error over 2,408 historical and 3,360 development checks. Predictions and native winners differed 421 and 24 times respectively, all at the rounded decision boundary or its adjacent fp32 values. No disagreement exceeded twice its measured logit error plus the registered tolerance. Use direct native outcomes at ties. [Support and numerical audit](MATH.md)

## Development feasibility

Both selected v3.0 controllers reproduced every archived development objective component exactly. On the 30 original supervised development positions B_gate won 30 and v3.0 won 28 per seed. In free generation on matched development reverse and unchanged queries B_gate scored 48/48 and v3.0 scored 39/48 per seed. B_gate’s development counterfactual was measured here. The archived calibration log contains v3.0’s objective.

Each seed used the **same 12 independent query–prose pairs**. For every pair we applied the same additive scalar on the query and on unrelated prose across 65 fractions of the query cap. The winning thresholds spanned 0.05225–0.11416 for seed 201 and 0.04992–0.11519 for 202. The normalized grid tests a common fraction of a query-specific cap. It does not test a universal absolute scalar.

| Seed | ≥90% first winners | Upper excess loss ≤0.25 nat | Joint grid points | Mean loss excess at 4/64 [95% CI] |
|---|---|---|---|---|
| [201](results/seal/development.201.json) | 4/64 through 64/64 | 0 through 1/64 | None | 7.352 [4.699, 10.102] |
| [202](results/seal/development.202.json) | 4/64 through 64/64 | 0 through 2/64 | None | 7.357 [4.772, 9.944] |

At 3/64 both seeds produced 10/12 correct first tokens. At 4/64 both produced 12/12. In each seed, 2/12 pairs had individual grid overlap and 7/12 loss curves changed direction. The aggregate result is a sampled incompatibility for this intervention. It leaves intermediate strengths and other query-dependent policies unresolved. No extrapolation, held-out fitting or inference-time search followed.

## Fresh unrestricted generation after reset

The two panels have 12 independent contexts apiece. Physical assignments, questions, related tasks and seeds reuse these contexts. Each stratum has 408 positive tests. The pooled counts below are descriptive. The preregistered tests use each task and stratum separately. The last column gives the paired B_gate minus v3.0 difference in percentage points, resampling the 12 base contexts.

| Panel/seed | B_gate | v3.0 | Difference [95% CI] |
|---|---|---|---|
| A/201 | 408/408 | 299/408 | 26.7 [16.7, 37.5] |
| A/202 | 408/408 | 290/408 | 28.9 [17.4, 40.7] |
| B/201 | 408/408 | 296/408 | 27.5 [10.8, 45.1] |
| B/202 | 408/408 | 299/408 | 26.7 [10.8, 44.1] |

| Primary endpoint | B_gate | v3.0 |
|---|---|---|
| Exact sequence | 1,632/1,632 | 1,184/1,632 |
| Latest | 672/672 | 423/672 |
| Unchanged | 960/960 | 761/960 |
| Reverse / after 32 competing writes | 192/192 · 192/192 | 140/192 · 103/192 |
| Lengths 1, 2, 3, 4 out of 408 each | 408 · 408 · 408 · 408 | 298 · 272 · 311 · 303 |
| Reciprocal, empty and populated-then-reset hits | 0 each | 0 each |
| Mean first target NLL, base 13.081 nats | 0.000090 | 1.871 |

All 1,500 unique-within-stratum role checks per reader matched. Positive reads were active and the raw sequence matched in every primary case. All 448 fresh v3.0 misses began at the first token. Both readers ended at the intended length in every primary trial. We did not run an answer-informed gain sweep on fresh outcomes. Accumulated v2.5 scored 1,204/1,632, including 244/672 latest and 960/960 unchanged. The [ledger](QUALIFICATION.md) includes paired controls, joint scores, retention intervals and every failed gate. [Descriptive counts](results/descriptive.json) · [B_gate predictions](results/seal/v26/predictions.jsonl.gz) · [v3.0 predictions](results/seal/v30/predictions.jsonl.gz)

Both readers stayed inactive on 96 deleted and 96 absent questions. All 48 malformed replacements preserved bank bytes, suppressed stale reads and allowed a valid repair. Both rejected all 48 probes each for wrong relation, ambiguity and irrelevance. B_gate recalled 48/48 repaired and 48/48 unrelated values. v3.0 recalled 29/48 and 38/48 respectively. [B_gate stress](results/seal/v26/rejections.jsonl) · [v3.0 stress](results/seal/v30/rejections.jsonl)

At 61 slots B_gate scored **478/488**, clearing the 90% gate in each stratum. v3.0 scored **168/488**. All 488 raw first winners were correct. The same ten visits had negative signed end signals in both arms, continuing to four tokens despite a one-token target. B_gate emitted the correct first token in all ten. This separate stop-signal problem appears at full load. Below 61 slots B_gate was exact at every tested load. v3.0 already missed two of eight load-one answers. Each panel has one nested pool, limiting inference about capacity.

## Preservation decides the outcome

Each arm saw 64 distinct ordinary prompts under both seeds. Automatic routing opened on 0/128 and fresh and carried loss excess was zero. On forced intervention all 128 residuals changed per arm. B_gate changed 128 top tokens and v3.0 changed 83. Every forced 95% upper limit exceeded 0.25 nats.

| Mean excess nats by stratum | B_gate donor blend | v3.0 donor gain |
|---|---|---|
| A/201 | 77.82 | 2.08 |
| A/202 | 69.25 | 2.10 |
| B/201 | 78.68 | 2.41 |
| B/202 | 70.50 | 2.38 |

Recomputing B_gate on prose still cost 60.66–73.74 nats. Recomputing v3.0’s gain on prose produced small negative mean changes. This separate diagnostic cannot replace the genuine donor intervention. Forced stress measures the cost of a misplaced read. It does not estimate the frequency of misrouting in open language. [B_gate language](results/seal/v26/language.jsonl) · [v3.0 language](results/seal/v30/language.jsonl) · [All intervals](results/decision.json)

**Human checkpoint.** The next question for review is whether a frozen interface can limit the impact of a misplaced read while retaining enough contrast on supported queries. Full-load termination needs a separate check. Neither was optimized here. No broader qualification, second backbone, merge or production claim.
