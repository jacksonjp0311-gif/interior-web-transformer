# Native recall and interference control, v2.1.0

**HOLD for human review.** The selected recursive ridge writer and corrected readout preserved a bank-dependent native answer through 32 competing writes much more often than the frozen v2.0 checkpoints on the same histories. The earliest failed gate was immediate full-vocabulary recall, before any distracting write occurred. Unseen one-token values often outranked the other 31 candidates while a word outside that set still won at Qwen’s native head. Neither the immediate 80% requirement nor the delayed 65% absolute floor was reached.

## Identical questions after a true reset

Each cell shows correct unrestricted answers over the full native vocabulary. The 32-way columns separately rerank the same logits over the candidate list. A crossed history pairs two known key locations with two previously unseen values. Joint recall requires the correct unrestricted answer for both keys under one assignment. Seeds share the 24 context groups in each panel. The panels have disjoint primary cue identities.

| Panel and seed | Single, native | Single, 32-way | Crossed, native | Crossed, 32-way | Both crossed answers, native | Crossed after 32 competing writes, native | Frozen v2.0, same delayed questions |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · 201 | 19/48 | 44/48 | 35/96 | 88/96 | 7/48 | 33/96 | 3/96 |
| A · 202 | 16/48 | 45/48 | 32/96 | 92/96 | 5/48 | 31/96 | 2/96 |
| B · 201 | 19/48 | 45/48 | 39/96 | 92/96 | 9/48 | 39/96 | 3/96 |
| B · 202 | 18/48 | 45/48 | 41/96 | 92/96 | 10/48 | 42/96 | 1/96 |

Swapping or zeroing the selected matrix yielded zero unrestricted hits in all four immediate single and crossed comparisons and all four 32-competing crossed comparisons. After those 32 writes, the paired 95% intervals for the crossed correct-minus-swapped gain, in percentage points, were +21.9 to +46.9 and +19.8 to +45.8 in A, and +27.1 to +54.2 and +30.2 to +57.3 in B. These pointwise intervals resample whole twin groups. Using shared groups across seeds does not double the independent sample size. [All native controls and intervals](QUALIFICATION_RESULTS.md) · [Gate ledger](QUALIFICATION_GATES.md)

![Crossed-fact native recall over 0, 2, 8 and 32 intervening writes for the two frozen v2.0 checkpoints and their v2.1 counterparts](retention.png)

## What development selected

All eight writer/readout combinations trained for 112 additional updates in each seed. The shared stopping rule reached its step ceiling. The eight independent selection groups ranked the 62-address ridge writer with the corrected readout first. The native accuracy of its worst selection cell was 34.375%. At 32 competing writes, the ridge/corrected pair scored 11/32 and 13/32 on development, versus 3/32 and 1/32 for additive-62 with the same corrected readout and update budget. Paired gains were +25.0 points [9.4, 40.6] and +37.5 [25.0, 46.9]. The same development fits achieved zero joint unrestricted hits in 16 immediate assignments per seed. Independent recount reproduced the ranking and all 120 preregistered factorial contrasts. [Development report](DEVELOPMENT_RESULTS.md) · [Checkpoint freeze](SELECTION.md)

On held-out 32-competing crossed queries, the selected ridge architecture *before* additional training answered 20, 15, 14 and 18 of 96 questions in panel/seed order above. Its fresh initialization answered 9, 9, 11 and 12. After additional training the counts were 33, 31, 39 and 42. This isolates the contribution of additional fitting within the selected architecture. Changing to the ridge architecture and changing fitted readout geometry are separate comparisons. The eight-arm factorial was evaluated on development. [Matched initialization, trained and historical comparisons](QUALIFICATION_RESULTS.md)

## Where native recall still fails

The joint 32-way reader recovered both targets immediately on 42, 44, 44 and 44 of 48 assignments across A201, A202, B201 and B202. Unrestricted generation recovered both on 7, 5, 9 and 10. Every unrestricted error in the immediate and 32-competing crossed cells went to a word outside the candidate set. One panel-A example illustrates the distinction. Token 54390 won all four native queries in a twin group even though the four candidate-restricted winners followed the correct swapped bindings. An independent audit reconstructed the target from the actual key in each question and inspected 13,440 archived crossed rows. These were observations on the sealed logits. They establish a failure to win against the full vocabulary, while leaving open how much each upstream transformation contributes. [Independent joint-answer audit](JOINT_SEAL.md) · [Development replication of the audit](JOINT_DEVELOPMENT.md)

All 56 selected condition/panel/seed combinations had positive lower paired accuracy bounds over swapped and zero. Of 48 delayed combinations, 43 met the relative retention criterion and zero reached the absolute floor. None of the 28 crossed combinations met the joint binding gate, despite positive lower confidence bounds on their logit interactions. On the immediate full-history reference subset, ordinary Qwen and byte-matched token replay each answered 7/8 single and 11/16 crossed queries in A, and 8/8 single and 9/16 crossed in B. The short histories fit entirely inside the replay buffer. Those smaller denominators limit the reference comparison. [Complete gate ledger](QUALIFICATION_GATES.md) · [Matched reference subsets](QUALIFICATION_RESULTS.md)

With 32 competing writes, the original additive writer’s mean product of subsequent cap scales was 0.416 on crossed queries. The selected ridge writer has no global cap. Its retrieved value averaged 0.970 cosine to the target anchor, versus 0.661 for v2.0. Its absolute distractor-key overlap was higher, 0.186 versus 0.113. Lower overlap alone cannot explain the gain. Training changed keys, values and the native readout together. These trace statistics describe the fitted systems. On the same four held-out crossed cells the lower paired bounds for the trained ridge/corrected combination over the v2.0 checkpoint were +18.75, +18.75, +25.00 and +30.21 percentage points. The immediate advantage over v2.0 had a strictly positive lower bound in only some cells. [Mechanism distributions](MECHANISMS.md) · [Paired contrasts](QUALIFICATION_RESULTS.md)

## Resources and review decision

Both CPU stages completed in a combined 3,956.859 wall seconds with a peak of 20.024 GiB. The four uncached selected-interface requests took 8.83–9.89 seconds end to end. Those four requests give a limited timing sample. Development used cached frozen features. The runtime costs include the local Q4 decoder and its temporary computation, which are separate from carried stream state. Only checkpoint digests and numerical evidence were published. [Costs and live timings](COSTS.md) · [Raw data, hashes and replay](PUBLIC_REPLAY.md)

The next human decision is whether to authorize a fresh readout-only study. One test would hold the selected banks and their writer fixed, then compare calibrated changes at the native read interface for targets that already outrank their in-set rivals, with the same bank swaps, intact-history and language controls. This campaign stops at the registered HOLD. It supplies no results for that proposed intervention.

## Claim boundaries

Qwen’s weights, routing parameters, output normalization and all vocabulary rows stayed frozen. Only the added interface trained. The selected method carries a 2,048 by 62 map and a 62 by 62 inverse covariance, totaling **523,280 bytes** in fp32. STORE uses known fact positions. READ starts from a new ordinary model context and receives only the current query and the carried tensor. No historical keys, cue table or enrolled reader are available to the native endpoint. The two one-token panels test transferable bindings under that grammar. Their absolute recall leaves reliable multi-fact language memory unresolved.

Both zero-state and carried-state language checks passed in all panel/seed combinations. The greatest upper 95% excess-NLL bound was 0.0360 nats per authored next-token prompt, below the registered 0.25 limit. There were 32 prompts per panel. Broader language preservation requires additional evidence. The higher-variation grammar and two-token tests were conditional on full qualification and received zero trials. [Language results and reference controls](QUALIFICATION_RESULTS.md) · [Extension receipt](results/seal/extension.json)
