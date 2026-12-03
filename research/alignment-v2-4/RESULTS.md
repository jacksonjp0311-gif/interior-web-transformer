# v2.4.0 · What survived the reset?

**PARTIAL.** Storing a word in the direction of its frozen output row made it the native top answer for every fixed-position, one-token question. The system failed when the key or value moved, and repeated the noun when asked for a color and noun. The primary scorer's `FULL` status covers only the first task. Both required extensions failed. Further qualification is blocked at human review.

[Preregistration](PREREGISTRATION.md) · [Development](DEVELOPMENT_RESULTS.md) · [Selection and hashes](SELECTION.md) · [All gates and paired intervals](QUALIFICATION.md) · [Evidence checks](RELEASE_CHECKS.md)

## What changed

The [previous review](../reliable-v2-3/RESULTS.md) found 181/384 immediate crossed answers correct for both the selected controller and inherited D on its own panels. The current experiment uses new identities, so the appropriate comparison is the same inherited D **on these same new queries**. Its new score was 209/384. Subtracting the historical 181 from a new score would mix different tests.

The Q4 Qwen3.6-35B-A3B backbone, graft, key, query, write confidence and recursive ridge update stayed frozen. At STORE, B takes the normalized output row including the final RMS scale for the token actually in the last position. C searches for a direction with more geometric clearance. Both multiply by the same value scale and update the same numerical state. At READ a reset query addresses that state. The system changes the residual before the ordinary final normalization and frozen vocabulary head. It never receives the answer ID, token history or a candidate list at READ. This is an engineered token-copy interface and requires known structural positions. [Derivation](MATH.md) · [Cache-free implementation](store24.py)

The two gate parameters control confidence and how much query background to retain. Each fitted gate saw 112 updates. The training and development books contained 64 and 32 twin groups. All four aligned variants were perfect on the selection questions. Only the gated variants also passed ordinary-language preservation. The rule preferred the simple B_gate over C_gate. [Published freeze](results/freeze.json)

## Sealed evidence

| System | Native top-1 across conditions | 32-way | Immediate crossed top-1 | Both keys immediately | Carried language gate |
|---|---:|---:|---:|---:|---|
| A, inherited D | 2,211/4,032 | 3,844/4,032 | 209/384 | 48/192 | Pass |
| B, direct | 4,032/4,032 | 4,032/4,032 | 384/384 | 192/192 | Fail |
| **B, gated** | **4,032/4,032** | **4,032/4,032** | **384/384** | **192/192** | **Pass** |
| C, direct | 4,032/4,032 | 4,032/4,032 | 384/384 | 192/192 | Fail |
| C, gated | 4,032/4,032 | 4,032/4,032 | 384/384 | 192/192 | Pass |

The two panels contain 24 twin groups each, 96 distinct primary word tokens in total, and eight reused key names per panel. None of those 96 token IDs occurred in this study's training or development facts, distractors, questions, candidate lists or language prompts. The tokens may be familiar to pretrained Qwen. The two fits, assignment reversals, queries and delays reuse the same underlying groups. The counts are repeated measurements, with **48 context clusters**. The paired bootstrap gives [1, 1] for each B_gate bank gain because every sampled group had the same result. This cannot establish zero population error. [Recount](results/seal_recount.json) · [Raw predictions](results/seal/qualification.jsonl.gz)

The selected system passed all 56 cell decisions, including one and two facts after 2, 8 and 32 unrelated or competing writes. Both keys were correct on all 192 assignments after 32 competing writes. Swapped and zero banks each gave 0/4,032 full-vocabulary wins. Both reset probes matched a fresh query to the recorded numerical precision. On the matched subset, intact Qwen and equal-byte replay each gave 236/432 unrestricted and 329/432 restricted, compared with 432/432 unrestricted for each selected seed. The references saw the same intact short text and made identical predictions. Their 432 rows are counted once, not multiplied by the number of fits. [Reset](results/seal/reset.json) · [Paired reference results](QUALIFICATION.md)

![Individual and joint recall after reset by panel, seed and encoder](recall.png)

## Which intervention mattered?

**Write-time direction.** Across 576 immediate one- and two-fact predictions, the original learned direction won in isolation on 295, the raw retrieved vector on 288 and the inherited system on 312. Changing only its expression to the direct blend produced 347 wins. With the original readout held fixed, replacing the stored value with B gave 576/576, a gain of 45.83 percentage points [37.67, 53.99] under a supplementary panel-stratified paired cluster bootstrap. The same intervention with C also gave 576/576. The raw B and C retrievals both kept every win at all tested delays. A low raw error norm relative to the stored value was useful only when that value was well aligned to begin with. This isolates a sufficient intervention for this grammar. The earlier misses do not prove information erasure. [Stage counts, effect sizes and distributions](TRANSITIONS.md)

**Solver cost.** C increased the median immediate target radius from 0.275 to 0.523 and the isolated native lead from 18.61 to 33.36 logits. Its extra clearance brought no observed top-1 advantage. Median uncached single-fact STORE took 0.164 s for B_gate and 2.217 s for C_gate on two matched requests each. The implementation of C checks both constructions. The resident double-precision geometry matrix and row norms add 4,070,461,440 shared bytes. B alone needs no such matrix. Two training directions have verified positive lower bounds without solver convergence to tolerance. No failed search was treated as impossibility. [Numerical checks](GEOMETRY_RESULTS.md)

**Gate and background.** Removing attenuation at fixed gain did not change a single B_gate recall win. The conservative blended-vector inequality certified zero of those 4,032 observed wins. It is sufficient only. The important measured difference was on ordinary prompts. B_direct raised mean carried-state target NLL by 13.02–31.15 nats across panel–seed combinations. For B_gate the largest upper 95% bound was 0.0057 nats against a 0.25 limit. Its zero-state difference was exactly zero. These 32 next-token prompts per panel do not establish general language preservation. The full gated versus direct comparison changes gain as well as attenuation.

## Why the release stopped

Each extension used eight groups per panel, both assignments and both fits. Every panel–seed combination scored 8/16 on varied syntax and positions and 0/16 exact greedy two-token sequences. Both fall below 80%. For the first task both paired gains were 0.50 [0.125, 0.875] in each combination. For two tokens both gains were zero. Each control scored zero on each task.

| Post-run breakdown of correct-bank generation | Exact |
|---|---:|
| Different syntax, both key selectors and final-value position preserved | 32/32 |
| Key moved in STORE or query, value still final | 0/16 |
| Key preserved, value moved away from final position | 0/8 |
| Both changed | 0/8 |
| Color followed by item | 0/64 |

The first remaining failure is **selecting what to store or address outside fixed positions**. This breakdown is descriptive. Each template is tied to a particular twin group, so positions, syntax and identities vary together. For color plus item, the aligned writer explicitly selects only the final item. In all 64 cases the reader emitted that item on both steps. This reveals a separate failure of ordered output. It does not establish that the color left no trace elsewhere. [Raw generations](results/seal/extended_predictions.jsonl) · [Extension gates](results/seal/extension.json) · [Selector and overlap audit](release24.py)

The next human decision is whether to preregister fresh matched twins crossing key position, value position and wording independently, with the same identities across those interventions. Separately score first-token selection and repetition under free generation. No additional fitting, capacity, contradiction, revision, paraphrase or compositional qualification was opened. No general semantic memory, architecture qualification or merge follows from this result.

The two guarded stages used 143.03 minutes and peaked at 23.522 GiB sampled working set. The carried state remained 523,280 bytes. Ordinary short token histories were far smaller, so the study establishes no compression or general latency advantage. [Costs](COSTS.md) · [Replay instructions](REPLAY.md) · [White paper](../../WHITEPAPER.md)
