# IWT v3.2.0 Â· Bounded memory influence

**James Paul Jackson Â· HOLD at Stage 1**

The selected native reader produced **1,477/1,632** correct primary sequences after reset and ended every fresh ordered-load response at the intended length. Forced unrelated reads raised mean ordinary-language loss by **3.61â€“8.67 nats**. All four upper confidence limits exceeded the 0.25-nat ceiling. Revision, capacity and ordered accuracy also failed. The [decision](results/seal/summary.json) closes the broader and second-backbone stages.

[Preregistration](PREREGISTRATION.md) Â· [Gate ledger](QUALIFICATION.md) Â· [Probability audit](FRONTIER.md) Â· [Native method](MATH.md) Â· [Stopping](STOP.md) Â· [Reproduction](REPLAY.md) Â· [Resources](COSTS.md)

## What is mathematically possible?

The development question concerns **pointwise protection of every token on the same input**. The empirical release gate instead tests the upper confidence limit on mean excess loss when a genuine read is forced into unrelated prose. An impossibility result for the former cannot settle the latter.

For a mixture of baseline and B_gate probabilities, $q=(1-\alpha)p+\alpha m$, any $0\le\alpha\le1-e^{-0.25}$ limits the loss increase for every token to 0.25 nats in real arithmetic. Intersecting all rival inequalities with that interval produced the same counts for strict wins and deterministic tie-breaking. We measured all 248,320 logits on both assignments and both questions of 12 development contexts. These are 48 first positions per seed, with 24 distinct prompts repeated across assignments. Only the offline analysis used target labels.

| First-position diagnostic | Seed 201 | Seed 202 |
|---|---:|---:|
| Baseline winners | 0/48 | 0/48 |
| B_gate native winners | 48/48 | 48/48 |
| Reference mixture feasible and wins at cap | 44/48 | 44/48 |
| Best possible distribution under the same floor | 44/48 | 44/48 |
| Original additive ray has a winning strength | 48/48 | 48/48 |
| Every winning strength on that ray excluded by pointwise loss | 48/48 | 48/48 |

The four infeasible rows per seed were both assignments of the unchanged question in groups 2 and 4. Their required mixing weights started near 0.22324â€“0.22812, above 0.221199. Giving the entire free probability mass to the target still lost. This is a constraint on any distribution satisfying that stronger floor. For the other 44, the reference mixture itself demonstrates feasibility in probability space. It never emitted a token in the native test.

On the original additive ray, the smallest per-row certificate for worst-token excess over the **entire** winning interval was 0.59359 nats for seed 201 and 0.58578 for 202. The [analytic lower bound](FRONTIER.md) uses a fixed baseline distribution in the log-partition variational inequality and checks both interval ends and the possible stationary point. It requires no monotonicity or scalar sweep. Direct head checks differed from the reconstructed logits by less than 0.000025. The maximum measured mixture excess was 0.2500000000000018 in fp64, within rounding tolerance. These certificates address the fixed direction on these examples. A different residual direction or conditional policy remains a separate question.

[Development 201](results/seal/development.201.json) Â· [Development 202](results/seal/development.202.json) Â· [Archived selection](results/seal/selection.json)

## Development choice

The two new readers preconditioned the bank vector using covariance of the frozen vocabulary rows. The span rule bounded worst-case logit movement on its own input. The contrast rule used a smooth full-vocabulary objective with a displacement cap of 30% of the current residual norm. Both used structural stopping. Greedy output always came from the actual frozen native head. No target-conditioned mixture, candidate subset or token lookup was used.

| Reader | Exact sequences, each seed | Forced mean excess, 201 / 202 |
|---|---:|---:|
| v2.6 B_gate | 48/48 | 76.97 / 68.41 |
| v3.0 | 39/48 | 1.81 / 1.91 |
| Span | 0/48 | âˆ’0.00027 / âˆ’0.00019 |
| Contrast | 47/48 | 3.63 / 3.66 |

Neither candidate met both development criteria. Under the registered fallback, contrast was the only alternative above 90% exact in both seeds. The [worker log](results/seal/progress.jsonl) records selection before either fresh panel. The span result is retained as negative evidence. No second candidate was tried on the fresh panels.

## Matched fresh qualification

The common stack kept the v3.0 parser and rejection logic, bank, writer, addressing, frozen Qwen and all inherited checkpoints. The v2.6 comparison is its authentic B_gate reader inside that shared stack. [v3.1 verified the original end-to-end implementation](../readout-v3-1/RESULTS.md). The new identities required two-to-six-letter uppercase single-token codes. The present comparisons use identical books across readers. Scores across different releases are not matched. [Panel construction](DATA.md)

| Primary result | B_gate | v3.0 | Contrast |
|---|---:|---:|---:|
| Exact sequences | 1,632/1,632 | 1,050/1,632 | 1,477/1,632 |
| Latest | 672/672 | 487/672 | 619/672 |
| Unchanged | 960/960 | 563/960 | 858/960 |
| Immediate reverse | 192/192 | 137/192 | 174/192 |
| After 32 competing writes | 192/192 | 77/192 | 173/192 |
| Exact at lengths 1 / 2 / 3 / 4, each of 408 | 408 / 408 / 408 / 408 | 198 / 210 / 328 / 314 | 344 / 347 / 401 / 385 |
| Repaired / unrelated after rejection, each of 48 | 48 / 48 | 37 / 33 | 42 / 46 |
| First target NLL, unassisted 14.541 nats | 0.00036 | 2.690 | 0.952 |
| Swapped / empty / explicitly reset hits | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

[B_gate raw predictions](results/seal/v26/predictions.jsonl.gz) Â· [v3.0 raw predictions](results/seal/v30/predictions.jsonl.gz) Â· [Candidate raw predictions](results/seal/candidate/predictions.jsonl.gz) Â· [Ordered trials](results/seal/candidate/ordered.jsonl) Â· [Forced exposures](results/seal/candidate/language.jsonl)

The 1,632 positives are repeated observations on **24 independent base contexts**, 12 per panel. Each paired interval below resamples those 12 groups within its stratum. The seeds reuse contexts. Differences are contrast minus the named baseline in percentage points.

| Panel/seed | Contrast | Versus B_gate [95% CI] | Versus v3.0 [95% CI] |
|---|---:|---:|---:|
| A/201 | 354/408 | âˆ’13.2 [âˆ’25.5, âˆ’3.9] | +24.8 [12.0, 39.0] |
| A/202 | 355/408 | âˆ’13.0 [âˆ’25.7, âˆ’3.9] | +21.8 [7.8, 37.0] |
| B/201 | 384/408 | âˆ’5.9 [âˆ’15.0, âˆ’0.7] | +28.7 [18.1, 39.0] |
| B/202 | 384/408 | âˆ’5.9 [âˆ’15.0, âˆ’0.7] | +29.4 [20.1, 39.2] |

All three arms had 1,632 active first reads, 1,632 matching raw primary sequences and correct primary lengths. Of 155 contrast errors, 143 began at the first token and 12 at the second. A post hoc receipt check found that all 155 first mismatches occurred at the 30% displacement cap. The cap also bound on 95 correct first tokens. Saturation alone cannot show whether a different direction or strength would have fixed the errors. The first measured primary failure is therefore in native expression after a correct raw read. The mechanism behind each new error is unresolved. No answer-informed search was applied to fresh errors.

The pooled 90.50% exact rate cannot replace individual gates. For example, on A/201 reversal the candidate scored 20/24 latest and 21/24 unchanged. Across the 36 taskâ€“stratum cells, 20 unchanged, 12 latest, 14 joint and 14 length checks failed, with overlap. All candidate paired lower bounds against swapped and disabled passed, as did the registered retention contrasts. [Every task and failed check](QUALIFICATION.md) Â· [Machine-readable decisions](results/seal/primary.json) Â· [Descriptive totals](results/descriptive.json)

## Stopping and capacity

All ten archived v3.1 singleton overruns shared a negative signed end read. Ridge interference from other columns outweighed the positive self term on five addressâ€“seed groups, each repeated under both assignments. The structural rule checks whether a valid next ordinal is present using the same frozen numerical interface. It keeps no extra length field and makes up to one extra read per active noncap step. [Historical reconstruction and scope](STOP.md)

| Fresh test | B_gate exact | v3.0 exact | Contrast exact | Contrast correct length |
|---|---:|---:|---:|---:|
| All singleton loads | 1,351/1,376 | 490/1,376 | 1,189/1,376 | 1,376/1,376 |
| Singleton at 61 slots | 474/488 | 124/488 | 426/488 | 488/488 |
| Ordered at 8 slots | 22/24 | 14/24 | 22/24 | 24/24 |
| Ordered at 32 slots | 100/104 | 42/104 | 88/104 | 104/104 |
| Ordered at 61 slots | 185/200 | 55/200 | 172/200 | 200/200 |

The two original readers each missed the intended length on six singleton and eight ordered visits. The structural rule stopped correctly on all 328 ordered visits, including 80 four-token values at the hard cap. **282/328** ordered sequences were exact. End control did not resolve content errors. At full singleton occupancy the raw winner itself failed on 5/488 visits. All readers share that measurement. The nested histories have one pool per panel, so no independent per-slot confidence interval is available.

## Relevance and preservation

Each reader stayed inactive on all 192 deleted or absent requests, rejected and quarantined all 48 malformed replacements, and stayed inactive on 48 probes in each of the ambiguous, irrelevant and wrong-relation categories. All 128 automatic prose observations per reader preserved the unassisted loss exactly. There are 64 distinct prompts, each reused across seeds.

In the forced test every donor changed its recipient residual. Contrast transplanted the complete donor displacement without recomputing its strength on prose. Each donor and forced copy had matching hashes. The historical readers retained their original coefficient interventions. These are stress tests of each policyâ€™s deployed proposal, with no common displacement magnitude across policies.

| Panel/seed | B_gate mean | v3.0 mean | Contrast mean [95% CI] |
|---|---:|---:|---:|
| A/201 | 79.35 | 3.67 | 8.67 [6.36, 11.16] |
| A/202 | 71.85 | 3.67 | 8.51 [6.22, 10.98] |
| B/201 | 80.71 | 1.04 | 3.61 [2.02, 5.59] |
| B/202 | 71.67 | 1.02 | 3.62 [2.02, 5.61] |

Contrast changed 106/128 top predictions. Its paired forced cost exceeded v3.0 by 2.57â€“5.00 mean nats depending on stratum and was lower than B_gate by 63.33â€“77.10. The [paired language contrasts](results/descriptive.json) are descriptive post hoc checks. Recomputing on the recipient instead still cost 1.98â€“3.87 nats for contrast. It cannot replace the mandatory intervention.

**Human checkpoint.** The evidence separates the structural stopping repair from the remaining expression and preservation conflict. The original additive ray cannot satisfy the stronger pointwise requirement on these development pairs. The broader question of a jointly reliable native policy remains open. No natural-language extension, restart comparison or second backbone was scored. No model weights were changed or published.
