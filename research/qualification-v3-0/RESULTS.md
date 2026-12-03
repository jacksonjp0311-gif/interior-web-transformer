# IWT v3.0 · Native recall and language preservation

**James Paul Jackson** · **HOLD at Stage 1**

The numerical bank returned the intended code at every measured step on the fresh primary questions. After the new controller added that read to Qwen’s residual, **344 of 1,632 sequences failed, all on the first token**. A stronger injection could also cause harm. Forcing an unrelated stored read into ordinary prompts raised mean target loss by 3.27–3.79 nats across the four fresh panel–seed comparisons. The preregistered ceiling was 0.25.

[Decision ledger](QUALIFICATION.md) · [Registered design](PREREGISTRATION.md) · [Architecture and math](ARCHITECTURE.md) · [Evidence replay](REPLAY.md) · [Costs](COSTS.md) · [White paper](../../WHITEPAPER.md)

## Which boundary failed?

Two fresh panels each contain 12 base contexts. Each appears with two physical assignments, under two pretrained reader seeds and across related tasks. Every score below is a repeated measurement. The [full ledger](QUALIFICATION.md) separates panels and seeds and reports paired intervals from resampling whole contexts. The nine primary tasks exclude the capacity sweep and null questions.

| Fresh positive queries | v3.0 native | Accumulated v2.5 | Inferred-role dictionary |
|---|---:|---:|---:|
| Latest value across tasks | 498/672 | 250/672 | 672/672 |
| Unchanged facts | 790/960 | 960/960 | 960/960 |
| Immediate reversal, latest only | 75/96 | 39/96 | 96/96 |
| Three old writes, one replacement | 75/96 | 0/96 | 96/96 |
| Restoration | 75/96 | 96/96 | 96/96 |
| Latest after 32 competitors | 53/96 | 40/96 | 96/96 |
| All primary positive queries | 1,288/1,632 | 1,210/1,632 | 1,632/1,632 |

The middle rows are subsets. Both reciprocal swapped banks and empty banks scored 0/1,632 on the positive primary endpoints. Immediate reversal improved over v2.5 in all four strata, with paired 95% lower limits between 4.2 and 20.8 percentage points. The absolute latest and unchanged gates still failed. An order-sensitive improvement over accumulated ridge cannot qualify the current system by itself.

* **Parsing and commit.** The grammar parser matched all 1,500 unique-input role checks counting the seeds separately. All 7,520 scheduled write or delete operations including repeated builds and loads reported success. The parser knows the templates. This is controlled syntax, with identities held out. [Role receipts](results/resume/fresh/roles.jsonl) · [Transaction evidence](results/resume/fresh/transactions.jsonl)
* **Address and read.** All 4,080 fresh positive primary steps had membership and an open route. Applying the frozen vocabulary head to the retrieved vector alone yielded every target sequence on those actual paths. Each sequence had the correct length with a signed stop. This diagnostic removes the ordinary residual and changes the expression condition. It is unavailable as a separate decoder in deployment.
* **Expression.** On the same first-step questions the raw vector produced 1,632 correct winners. The blended residual produced 1,288. Every first disagreement was already present before a generated prefix could affect the answer. Mean first-step relevance was 0.999 and strength 0.099. Mean target NLL over all 4,080 intended positions fell from 12.251 to 0.694 nats on the same actual prefixes. Improving target probability does not guarantee the highest logit. The immediate failure is localized to combining the read with the native residual. The experiment does not separate under-scaling, direction conflict and residual competition as causes. [Native winners, margins and target effects](results/resume/fresh/predictions.jsonl.gz)
* **Crowding.** The all-address sweep failed too. At 61 admitted singletons, all 488 first raw winners were correct. Only 148 blended first winners and 146 complete sequences were correct. Twelve trajectories continued past one token. At load one, six of eight were exact. These nested snapshots use one shared background per panel. They cannot establish a population capacity curve. A failure already at low load rules out crowding as a sufficient account.

## Stale knowledge and abstention

Every one of 48 five-token replacement attempts was rejected without changing the ridge payload. The quarantine header blocked all 48 stale reads. The 48 subsequent valid repairs all committed, but only **37/48** generated the restored sequence. The unrelated key generated **42/48** correct sequences. Both required end-to-end checks failed in at least one stratum. All 48 ambiguous, 48 irrelevant and 48 wrong-relation probes stayed inactive in their respective tests. Deleted and never-written keys each gave 0/96 activations. The API returns an explicit no-answer result on an inactive first read. Logged ordinary continuations are diagnostics and receive no candidate credit. These are finite synthetic rejection tests, without open-domain abstention evidence. [Stress rows](results/resume/fresh/rejections.jsonl) · [Grouped results](results/resume/rejections.json)

## Two different language interventions

The automatic route stayed closed on all 128 fresh ordinary checks (64 distinct prompts under two seeds). Fresh and carried NLL excess was exactly zero. Each forced test used a genuine donor's raw read and first-step strength, with relevance forced to one. All 128 residuals changed, and 96 top tokens changed. The mean peak absolute logit change was 18.42 and the mean KL from the base distribution was 3.71 nats.

| Fresh panel / seed | Forced excess NLL, paired 95% interval | Adaptive excess NLL |
|---|---:|---:|
| A / 201 | 3.787 [2.522, 5.109] | −0.008 |
| A / 202 | 3.271 [2.167, 4.457] | −0.007 |
| B / 201 | 3.437 [2.091, 4.865] | −0.014 |
| B / 202 | 3.619 [2.211, 5.106] | −0.015 |

The adaptive diagnostic recomputed alpha on the ordinary prompt, reducing average gain from 0.094 to 0.008. Its mean KL was 0.00273 nats. It cannot substitute for the failed forced test. These interventions measure harm given a wrong route, without establishing a real-world rate of wrong routes. [All language probes](results/resume/fresh/language.jsonl)

## Historical regression and decision

On the original marked v2.6 panels the archived system gave **1,629/1,632** positive primary answers. This revision gave **1,092/1,632**. The paired change was negative in all four comparisons with upper 95% limits below zero. Raw reads were correct throughout. Mean forced excess fell from the earlier 59.91–71.92 to 1.98–3.19 nats by stratum, but still missed the same threshold. The intervention uses v3.0's additive gain, while the older blend also attenuated the base residual. Both the selector and expression rule changed. This is an end-to-end regression comparison. [Prior evidence](../mutable-v2-6/RESULTS.md) · [Historical replay](results/resume/historical/decision.json) · [Paired comparison](QUALIFICATION.md#post-run-comparison-with-archived-v26)

**Stop at human review.** The revision, capacity, repair-expression and full forced-language requirements failed. No sentence qualification, restart trial, practical baseline comparison or second-backbone scoring occurred. Software-only serialization and isolation fixtures do not establish restart portability. The next human-reviewed experiment should hold admitted states and query residuals fixed and measure the minimum gain for the correct first-token winner against the maximum tolerable gain on independently matched prose. Use new contexts and report overlap or incompatibility before another fit. No merge or follow-on evaluation was performed.
