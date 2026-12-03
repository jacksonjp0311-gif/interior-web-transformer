# IWT v2.6.0 · Mutable numerical knowledge

**HOLD at human review.** Replacing a numerical binding made the latest value recoverable in this marked synthetic grammar. The candidate passed revision, unchanged-fact retention, the registered capacity sweep and both conditional tests. It failed preservation under forced memory injection in **all four** panel–seed comparisons. Ordinary prompts never activated memory. These are different tests of language behavior.

[Preregistration](PREREGISTRATION.md) · [Decision ledger with paired intervals](QUALIFICATION.md) · [Data](DATA.md) · [Derivation](MATH.md) · [Costs](COSTS.md) · [Reproduction](REPLAY.md) · [White paper](../../WHITEPAPER.md)

## Does the order of conflicting writes matter?

The [v2.5 challenge](../ordered-v2-5/REVISION.md) reported 11/32 changed-key answers and 32/32 unchanged. It lacked a matched reverse order. Here we ran the original frozen system on the **new** streams with the same learned role predictors, address features, observed output-row encoding, end signal, confidence blend and unrestricted Qwen vocabulary head. The active bank solves ridge over current bindings only. No training took place. Reset traces verified 10 attention and 30 recurrent/convolution layers, with maximum logit discrepancy zero across the two historical checks. [Reset](results/seal/reset.json) · [Frozen inputs](results/seal/environment.json)

| Latest-value test | Active | Frozen v2.5 | Interpretation |
|---|---:|---:|---|
| A→B versus B→A, reciprocal backgrounds | 96/96 | 32/96 | Both queried values change in the donor |
| Same conflict, **only write order changes** | 96/96 | 33/96 | Unrelated binding and STORE multiset fixed |
| Correct in both orders within a pair | 48/48 | 0/48 | 24 distinct contexts evaluated under both seeds |
| A→B→A or its reverse | 96/96 | 96/96 | Latest also has the majority |
| Three old writes, one new | 96/96 | 0/96 | Latest conflicts with the majority |
| Grow | 96/96 | 23/96 | Longer replacement |
| Shrink | 94/96 | 18/96 | Two missed STOREs across seeds |
| Second relation present | 96/96 | 33/96 | Also query both other bindings |
| 32 competing chunks presented | 96/96 | 30/96 | Same revised and unrelated targets as immediate |

The strongest evidence is the order-only test. The candidate answered both orders in every pair. The frozen control never answered both orders correctly. Its equal-weight sufficient statistics are invariant to reordering in exact arithmetic. Each order-only paired 95% interval for the latest-answer gain had a lower limit of at least **50 percentage points**. The preregistered reciprocal reverse gains were 66.7, 62.5, 66.7 and 70.8 points in A/201, A/202, B/201 and B/202. The two comparisons have different backgrounds and denominators. [Order receipts](results/seal/order.jsonl) · [Exact grouped intervals](QUALIFICATION.md)

## What was retained and what failed?

Across the nine primary tasks, the candidate produced **670/672 latest** and **959/960 unchanged** sequences. Frozen v2.5 produced 232/672 and 959/960 respectively. All 1,629 correct active sequences had the positive end signal at the target length. There were three overruns and no premature terminations. Raw head and blended head agreed on sequence correctness on every positive primary example. The isolated symbolic control used predicted roles and got the same 1,629/1,632. It is a diagnostic with direct access to value IDs. It is excluded from deployment.

The reciprocal donor and empty controls each gave **0/1,632** exact. The minimum task-level paired lower bound over either control was 93.75 percentage points. The revised and other key were jointly correct on all 96 immediate reverse assignments and all 96 delayed assignments. Of 96 delayed banks, 60 actually accepted all 32 competitors, 32 accepted 31 and four accepted 30. Delays count presented chunks. Their final states held 33–40 ordinal slots. The retention contrast against 0.8 times immediate was 0.20 in every resample. These are repeated measurements on 12 context groups per panel, conditional on fixed distractor pools. Point intervals do not demonstrate zero population error.

**The earliest observed recall failure was STORE role rejection.** In panel B group 11, both selectors declined a shorter replacement. The bank still held the prior four-token sequence and generated it when asked. In B/201 group 3 the selector rejected the second relation, so no corresponding binding existed. The symbolic control failed on the same rows. Each of the 1,631 defined symbolic answers matched the active output, including the stale answers. That comparison does not prove reliability on other grammars. [Individual misses](QUALIFICATION.md#positive-primary-misses) · [Roles](results/seal/roles.jsonl) · [Transactions](results/seal/transactions.jsonl) · [Predictions](results/seal/predictions.jsonl.gz)

After explicit deletion and on never-written queries the active arm injected on **0/96** and **0/96**, respectively. Its outputs matched disabled Qwen on those queries. Frozen v2.5 has no deletion operation and activated on 96/96 deleted queries and 0/96 never-written queries. No injection means Qwen can still speak. It is not a semantic refusal.

## Capacity, policy and context baselines

All attempted addresses were queried at every load. Both seeds within each panel produced the following active and frozen totals, **per seed**, including both value assignments. The two assignments share a nested background. There is no independent row-level interval.

| Presented singleton facts | A exact | B exact |
|---:|---:|---:|
| 1 | 2/2 | 2/2 |
| 8 | 16/16 | 16/16 |
| 16 | 32/32 | 32/32 |
| 32 | 62/64 | 64/64 |
| 48 | 92/96 | 96/96 |
| 61 | 118/122 | 122/122 |

At the top of the matched sweep, A committed 59 ordinals and B committed 61. All 20 load misses across the nested measurements also lacked a correct symbolic answer. The separate [full-state control](results/seal/policy.jsonl) used the registered reserve order to reach 61 committed singletons in every stratum. Rejection left the entire payload byte-identical. Each bank returned 61/61 prior answers and declined the new binding. The FIFO copy returned 60/61 prior answers plus the new one. It dropped the oldest binding. Conditional on admission these snapshots do not establish a general capacity of 61 facts. Four-token facts consume four slots each.

[Ordinary full history and equal-byte token replay](results/seal/references.jsonl) shared identical prompts and yielded 0/40 exact and 9/40 target prefixes. Both always emit four tokens. They lack the signed stop. On those 40 queries the active arm had 40/40 exact in each seed. The small comparison uses four immediate contexts and one delayed context per panel. History used only 84–980 payload bytes. This gives no compression, latency or general superiority result.

## Conditional qualification and language limits

Primary passage opened the two fresh panels. [Grammar](results/seal/challenge.jsonl) gave 64/64. Scripted two-hop composition gave 60/64 jointly, with 16/16 on each extraA seed and 14/16 on each extraB seed. The latter pointwise 95% intervals are [62.5%, 100%] on eight clusters. All first hops were correct. Both assignments of extraB group 6 lost the second-hop fact at STORE under both seeds. The next question used the **actual** generated first token with a supplied relation. The renderer and familiar field markers limit the claim to this tested composition.

Ordinary prompts had zero excess loss and no routes on 128 active-arm measurements over 64 distinct prompts. A separate stress intervention supplied a known stored address while retaining each ordinary residual. All 128 residuals changed. Excess target NLL averaged **59.91–71.92 nats** across strata, far above the 0.25-nat ceiling. The frozen comparator also suffered, at 47.48–56.45 nats. In a post-run paired comparison the candidate added 12.43–15.46 nats beyond frozen, with positive pointwise lower bounds. Forced routing deliberately bypasses ordinary address selection. It measures the cost of a misroute without estimating its frequency. [Language receipts](results/seal/language.jsonl) · [Paired stress comparison](QUALIFICATION.md#ordinary-next-token-loss)

**Decision.** The revision mechanism qualified within the registered task. The overall system remains on HOLD because an active wrong read can dominate an otherwise ordinary prediction. The next human-reviewed study should measure false routing on fresh, nearly matching prompts and pair each with a legitimate memory request at the same binding. Score language loss and recall together. Keep selector rejections visible to the caller, especially when a failed update leaves a stale answer. No new run, training or merge is authorized by this report.
