# v2.5.0 · Ordered native recall and the limit of replacement

**PARTIAL.** The selected shared-address system passed every primary structural, sequence, binding, retention and language gate in both panels and both seeds. It reproduced all 9,216 requested sequences through the frozen vocabulary head after reset. When a known key was assigned a new value, it produced that replacement on only **11 of 32** attempts. This failed the conditional challenge in all four panel–seed comparisons.

[Preregistration](PREREGISTRATION.md) · [Selection and frozen hashes](SELECTION.md) · [Qualification ledger](QUALIFICATION.md) · [Raw primary predictions](results/seal/predictions.jsonl.gz) · [Raw challenges](results/seal/challenge.jsonl)

## What the experiment isolates

The [v2.4 review](../alignment-v2-4/RESULTS.md) established 4,032/4,032 native hits in its original fixed-position task. It also found 0/32 when selectors moved and 0/64 for color plus noun. Those templates used different groups. Here the same twin pair appears in every combination of key location, value location and wording. The deployed selector learns the field cues from current Qwen embedding features. The addresses use the extracted key, relation and ordinal. Each stored token contributes its observed, normalized effective output row and a signed end target. [Data and examples](DATA.md) · [Selector](SELECTOR.md) · [Mathematics](MATH.md)

The only fitted components were two small seed-specific role predictors. Qwen3.6-35B-A3B Q4, the graft, B_gate readout, normalization and vocabulary weights remained frozen. The zero-history reset checks recorded maximum native logit error zero for both prior histories in each stage. Each greedy step used only the reset query, its actual generated prefix, a numerical bank and a fresh local cursor. No gold prefixes, masks or role annotations entered deployed generation. Oracle indices were confined to development. [Cache-free stream](ordered25.py) · [Development reset](results/fit/reset.json) · [Qualification reset](results/seal/reset.json)

## Primary comparison

| Arm | Exact sequences | Complete target prefix | Both keys exact | Correct target tokens | Early / long |
|---|---:|---:|---:|---:|---:|
| Shared | 9,216/9,216 | 9,216/9,216 | 3,072/3,072 | 23,040/23,040 | 0 / 0 |
| Partitioned | 8,558/9,216 | 8,638/9,216 | 2,650/3,072 | 22,190/23,040 | 432 / 80 |
| Frozen v2.4 | 0/9,216 | 759/9,216 | 0/3,072 | 3,225/23,040 | 0 / 6,912 |

All predictions came from unrestricted greedy generation. An exact hit includes correct termination. The unchanged v2.4 and zero controls always emit four tokens, so shorter values cannot match exactly. Prefix agreement checks the same generated outputs through the target length and tolerates extra tokens. Swapped and empty controls for the selected arm each gave **0/9,216** exact and **0/9,216** prefix hits. The selected system matched every intended position with both the raw read and the final head, including 4,608 sequences with a shared initial token, 2,688 with repeated content and 2,304 with punctuation. These categories overlap. No unwanted echo occurred. The end score was positive on the last emitted step even at length four, where the cap would also stop generation.

![Exact ordered answers and joint binding across competing chunks](recall.png)

The two panels contain **24 twin groups** in total, with only three groups per length per panel. The 9,216 outcomes include repeated assignments, questions, variants, delays and seeds. For every panel–seed combination, all 64 individual cells, 32 joint cells, 48 relative retention comparisons and 32 length strata passed for shared addresses. The pointwise paired lower bounds over swapped and zero were positive in every cell. The selected system's gain intervals collapse to [1, 1] because every resampled twin agrees. That does not imply zero population error. [Paired estimates](results/primary.json) · [Factorial contrasts and ranks](DIAGNOSTICS.md)

### What the controls show

* **Selection.** Each seed parsed all 216 unique primary-panel questions and 831/832 unique STORE inputs. The single rejected panel B competitor was the same for both seeds. At delay 32, panel A committed 32 competitors and B committed 31. Delay counts presented chunks. All scored initial bindings were parsed. The [role audit](results/roles_seal.json) preserves the misses. In development, oracle roles with shared addresses gave 384/384 exact predictions across fits, learned roles gave 368/384 and fixed roles with the same shared core gave 96/384. Evaluation covers two known marker vocabularies and controlled field relocation.
* **Interference.** Both new arms were perfect through eight competing chunks. At 32, partitioned addresses gave 1,646/2,304 exact. For two facts the paired decline from immediate was 31.90 percentage points [23.96, 39.97]. The partition confines every single-token distractor to the first 16 channels. Its first-ordinal read and stop errors are consistent with overload. It activated on all 48 absent-key probes at that delay. Shared addresses activated on none of the 96 immediate and delayed absent probes. Declining injection leaves ordinary Qwen free to answer. This is a routing measure.
* **History controls.** On the same 40 questions per seed, shared gave 40 exact answers and 40 correct prefixes. Intact Qwen and equal-byte replay each gave 7 exact and 23 prefix matches. Each panel contributed four immediate groups and a single delayed group. Both history references had identical prefixes and shared the same native computation. The histories occupied only 56–952 bytes as uint32 IDs. These small matched controls establish no general superiority or compression. [Recount](results/controls.json)
* **Ordinary text.** All 128 carried language checks for the selected system bypassed memory. Excess target NLL was exactly zero, as was zero-state excess. This tests rejection on 32 prompts per panel across two fits. It leaves quality under active injection unmeasured. [Raw language receipts](results/seal/language.jsonl)

## The first unresolved operation is selective replacement

All 576 conditional trials ran on two fresh panels of eight twins each. Added prefix wording passed. The original targets remained correct under loads up to 32 associations. At that load the mean effective address rank was 22.17 across 35 written ordinals. Only the two original keys were queried. This is a load test, with no complete capacity estimate. Two relations on one key gave 64/64 correct. The absence task recorded 32/32 nonactivations. The wording change retains familiar delimiters and gives limited evidence about paraphrase.

The revision changes K₀ from A to B while preserving K₁ → B. The combined result was **43/64**, including 32/32 unchanged and 11/32 changed. On the changed key the system returned A 11 times and another sequence 10 times. All 32 changed-key generations had the intended length and active reads. Before blending, the retrieved vectors already missed 19 of 32 replacements. Restoring A in a third write gave 64/64 across both keys, but A then had a two-to-one majority as well as being latest. [Revision analysis, uncertainty and proof](REVISION.md)

Equal-weight ridge aggregates the same sufficient statistics for A then B as for B then A at an identical address. In exact arithmetic it cannot reliably answer which came last on both orders. The test did not counterbalance those orders. A future human-reviewed study should pair reversed orders at the same address, preserve unrelated keys and compare an explicitly replacement-aware update against this frozen baseline. No such update was fitted or run here.

The 515,964-byte bank includes the entire end row and packed inverse. A one-byte cursor is local to the query. Guarded development and qualification used 139.15 minutes and peaked at 21.252 GiB sampled working memory. [Costs](COSTS.md) · [Reproduction](REPLAY.md) · [Release checks](RELEASE_CHECKS.md) · [White paper](../../WHITEPAPER.md)
