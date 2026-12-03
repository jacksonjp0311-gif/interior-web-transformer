# v2.3.0 native recall qualification

**HOLD at human review.** The frozen model’s bank influenced which word it produced after a true context reset. The selected controller recovered 181/384 crossed answers immediately, exactly as many as the published v2.2 reader on these same fresh streams. Both readers answered both keys correctly in 44/192 assignments. The 80% immediate and joint gates failed in each panel and seed. [Protocol](PREREGISTRATION.md) · [Raw predictions](results/seal/qualification.jsonl.gz) · [Independent recount](results/seal_recount.json)

## What Qwen answered

| Time and endpoint | v2.3 selected, 4 directions with region loss | Same width without added region loss | Frozen v2.2 D |
|---|---:|---:|---:|
| Immediate, unrestricted | 181/384 | 180/384 | 181/384 |
| Immediate, 32 candidates | 382/384 | 384/384 | 381/384 |
| Immediate, both keys unrestricted | 44/192 | 45/192 | 44/192 |
| After 32 competing writes, unrestricted | 181/384 | 181/384 | 177/384 |
| After 32 competing writes, 32 candidates | 382/384 | 384/384 | 379/384 |
| After 32 competing writes, both keys unrestricted | 46/192 | 46/192 | 42/192 |

The two fitted seeds answered the same questions within each of two disjoint panels. These sums count model responses and are descriptive. Each panel contains 24 independent twin contexts with two assignments and two crossed queries. Statistical comparisons use whole-context paired intervals within a panel and seed. The historical 242/384 immediate v2.2 result came from its own panels. Direct v2.2 D on the new panels is the matched comparator above. [v2.2 results](../expression-v2-2/RESULTS.md) · [All paired results](QUALIFICATION.md)

The correct bank beat both the reciprocal donor and zero state in 56/56 native comparisons. At immediate crossed retrieval and after 32 competing writes the selected reader scored 0/384 unrestricted with swapped banks and 0/384 with zero banks in each condition. The disabled-state check passed exactly. Across the four immediate comparisons the selected reader repaired 23 v2.2 errors and introduced 23. After 32 competing writes it repaired 31 and introduced 27. All 203 selected unrestricted misses at each time went to a token outside the candidate set. In 201 of those 203 misses at each time the correct word ranked first among the candidates. [Paired transitions](results/paired_transitions.json)

![Correct-bank individual and joint native recall, on both panels and seeds](recall.png)

Bars show the fraction of crossed answers or two-answer assignments correct. Error bars show pointwise 95% twin-context intervals. Dashed lines mark the applicable gate.

## Failures, regressions and controls

The immediate unrestricted floor passed in 0/8 comparisons, the delayed unrestricted floor in 0/48, and crossed joint binding in 0/28. Relative retention passed in 45/48. Its three failures were single facts after eight competing writes in A/201, single facts after two competing writes in A/202, and crossed facts after two unrelated writes in B/202. The distractor keys differ from the stored target keys. Same-key revision remains unmeasured. The four ordinary-language checks passed the registered upper bound of 0.25 nats excess NLL on 32 prompts per panel. [All condition-level gates](QUALIFICATION.md)

None of the 56 paired unrestricted-accuracy intervals favored the selected reader over v2.2 with a strictly positive lower bound. Two favored v2.2. In each panel, seed 201 regressed by 8.33 percentage points after eight competing writes on a single fact, with a pointwise 95% interval of −16.67 to −2.08 points. The regression did not replicate in seed 202. All 56 individual-accuracy intervals comparing the two fitted supervision arms included zero. Both arms inherited v2.2 D’s earlier oracle training. The comparison measures the added v2.3 supervision. [Paired contrasts, language and baselines](QUALIFICATION.md)

Intact Qwen and equal-byte replay were evaluated on the identical smaller reference subset. In immediate crossed retrieval both scored 6/16 on A and 12/16 on B. Delayed references used only one context per condition. Whole-panel memory comparisons and sparse reference measurements have different denominators. [Reference predictions and comparison](QUALIFICATION.md)

## Reachable answers and the trained controller

A target-informed solver found coefficients giving the correct word at least a one-logit lead over every native rival on **all 32 monitoring questions in each seed** at width 32. The four-direction solver found 19/32 and 20/32. At width 32 the independently deployed plain controller won unrestricted argmax on 19/32 for both seeds. The region-trained controller won on 11/32 and 18/32. Consequently every missed width-32 answer on these questions had a measured same-width intervention that would have made it win. A failed width-four search leaves its reachability unresolved. The solver never saw the sealed targets. [Geometry, native measurements and paired intervals](GEOMETRY_RESULTS.md) · [Derivation](MATH.md)

The weakest-link development ranking selected width four with region supervision. All 16 fits reached 640 updates, and none of the eight configurations passed all development memory criteria. The chosen controller’s mean development accuracy across the ranked cells was 47.22%, versus 42.88% for its matched plain controller. Its mean NLL was worse, 4.1488 versus 3.8628 nats. None of the common monitoring checkpoints met the stopping rule. [Selection](SELECTION.md) · [Development results](DEVELOPMENT_RESULTS.md)

**Diagnosis.** The first measured failure on the sealed task occurs immediately at unrestricted native answer selection. Correct-bank candidate rankings and the donor intervention establish usable binding information on this task. On the monitored development questions, learning to choose effective coefficients is a demonstrated bottleneck inside the 32-direction span. A target-aware rescue has a different input from the deployed reader. The experiment did not uniquely localize every error on unseen streams.

**Human review checkpoint.** The varied-grammar and multi-token extension received zero trials. The gates for entering v2.4 and v3.0 remain closed. A next study could test coefficient prediction on fresh paired streams with a single fixed basis, separately reporting cases with verified feasible interventions and the controller’s native success on those same cases. This proposal requires a new preregistration and human review. [Extension decision](results/seal/extension.json)

Both supervised stages together took 8,461.984 wall seconds with a 19.615 GiB sampled resident peak. The carried state remained 523,280 bytes per stream. Qualification used the original frozen Qwen head with 248,320 outputs. The public archive contains predictions, interval inputs, numerical solver evidence and checkpoint hashes. Native reproduction requires the matching local model and fitted tensors. [Costs](COSTS.md) · [Replay](REPLAY.md) · [Prior work](PRIOR_WORK.md) · [Release checks](RELEASE_CHECKS.md)
