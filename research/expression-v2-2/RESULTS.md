# v2.2.0 native expression and geometric alignment

**HOLD for human review.** With the writer and Qwen frozen, changing the readout improved unrestricted one-token recall on both held-out panels and with both training seeds. After 32 competing writes the trained readout gave 57–65 correct crossed answers out of 96. The frozen v2.1 reader scored 35–38/96 on exactly those same questions and banks. Each paired advantage had a positive lower 95% confidence bound. Reliable unrestricted recall still failed immediately after storage.

Across all 56 matched panel, seed and task conditions, D improved unrestricted recall over direct frozen v2.1. The smallest pointwise paired 95% lower bound was +6.25 percentage points. The contexts and task conditions overlap, so the 56 intervals describe conditional comparisons. [Paired qualification](QUALIFICATION.md)

## What Qwen actually answered

On each panel, 24 independent contexts supplied 48 assignments. Each crossed assignment asked about two keys. Each score below uses the original vocabulary head. “Joint” requires both answers under the same assignment. Values before and after the arrow compare frozen v2.1 with the trained v2.2 readout.

| Panel and training seed | Single, immediate (of 48) | Crossed, immediate (of 96) | Joint, immediate (of 48) | Crossed after 32 competing writes (of 96) | Delayed gain over v2.1, points [paired 95% interval] |
|---|---:|---:|---:|---:|---:|
| A · 201 | 18 → 28 | 38 → 56 | 3 → 14 | 35 → 58 | +23.96 [12.50, 35.42] |
| A · 202 | 18 → 29 | 36 → 63 | 6 → 19 | 37 → 63 | +27.08 [14.58, 39.58] |
| B · 201 | 23 → 32 | 39 → 64 | 6 → 20 | 38 → 65 | +28.12 [17.71, 39.58] |
| B · 202 | 18 → 29 | 36 → 59 | 4 → 17 | 35 → 57 | +22.92 [14.58, 32.29] |

The immediate crossed intervals for the trained-minus-v2.1 gain were +7.29 to +29.17 and +16.67 to +39.58 points in A, and +15.62 to +37.50 and +14.58 to +34.38 points in B. With the trained reader, swapping or zeroing the bank yielded zero unrestricted hits in every immediate and 32-competing crossed comparison. The 32-candidate diagnostic recovered 91, 88, 93 and 88 of 96 immediate targets in table order. In actual inference all 248,320 vocabulary rows competed. The two seeds reused each panel’s contexts. Intervals are pointwise paired bootstraps over those contexts. [Every condition, margin, reference and interval](QUALIFICATION.md) · [Sealed raw native observations](results/seal/qualification.jsonl.gz)

![Crossed-fact unrestricted and 32-candidate accuracy immediately and after competing writes](recall.png)

The dashed lines show the registered absolute accuracy floors. Bars show observed fractions and error bars give pointwise 95% intervals across twin contexts.

A descriptive paired replay counted which previously wrong answers became right, and which previously right answers regressed. Across the four immediate crossed comparisons, the trained reader corrected 100 errors and introduced 7. In 196 cases the original v2.1 target already ranked first among the 32 candidates but lost to a word outside the set. The new reader recovered 96 of those cases. All 142 remaining unrestricted errors in these immediate comparisons went to out-of-set tokens. These aggregate counts describe repeated predictions by two seeds on shared contexts. [Paired error transitions](results/error_transitions.json) · [Independent replay](transitions22.py)

The improvement was uneven by outcome. In A, seed 202 lost one immediate restricted single answer (45/48 to 44/48) and one restricted crossed answer (89/96 to 88/96), while gaining 11 and 27 unrestricted answers respectively. On the separate development language set, D for seed 202 increased carried-state NLL by 0.0833 nats [0.0235, 0.1477], inside the 0.25 tolerance. These regressions remain in the archive.

## What changed

Only the shared reader trained. D learns bounded coefficients on four existing displacement directions from the retrieved value and current query. It used 98,404 trainable parameters per seed. Both v2.1 writers retained their learned address and value maps. The map and inverse covariance evolved with each incoming write. Each readout received the same resulting state. Qwen retained its original normalization and vocabulary head. Each stream carried 523,280 bytes. Hashes bind both v2.1 source files and both selected v2.2 checkpoints to the published revision preceding qualification. All observed state diagnostics agreed across readouts on the same stream, and the inherited initialization reproduced the original v2.1 score receipts. This controlled comparison supports a causal readout contribution for the tested input format. [Reader and initialization](READERS.md) · [Selection](SELECTION.md) · [State and data provenance](results/fit_provenance.json)

The scalar geometry diagnostic found a strictly feasible nonnegative gain on 7/16 and 10/16 development monitoring queries. The four-direction target-informed solver produced native rank-one answers on 11/16 and 13/16. On those same queries, the trained D reader produced 7/16 and 8/16 without target information. Giving the original readout the true encoded value at matched norm produced the same correctness pattern as its ordinary retrieval. All 541 comparisons of the reordered frozen head preserved its observed native winner. Only four independent monitoring contexts supplied those geometry measurements for both seeds. The result localizes one source of error to expressing the retrieved value against vocabulary rivals. It leaves open whether broader directions or better inferred coefficients would resolve the remaining misses. [Numerical witnesses and limits](GEOMETRY_RESULTS.md) · [Derivation and solver certificates](MATH.md)

Training included 384 updates for each of three learned readouts per seed. All six reached the ceiling before the shared stabilization rule held. The four-direction readout was selected on a separate eight-context development set. C achieved lower mean NLL, while D had the strongest worst-case joint accuracy in the registered ranking. D had additional target-informed train-only supervision, different numbers of read parameters and a different parameterization from C. The experiment identifies the benefit of the selected readout package relative to frozen v2.1. It cannot assign the entire gain to distillation alone. [All development outcomes](DEVELOPMENT_RESULTS.md)

## Gates, resource use and controls

The readout passed all 56 bank-dependence comparisons and 46/48 relative retention checks. It passed 9/48 delayed absolute accuracy checks, 0/8 immediate accuracy checks and 0/28 crossed joint-binding gates. All four ordinary-language comparisons passed. Fresh zero memory reproduced ordinary Qwen, and the largest upper paired bound on excess NLL with carried memory was +0.1102 nats, below the registered +0.25 limit. These checks use 32 authored next-token prompts per panel.

Ordinary full-history Qwen and equal-byte token replay each scored 8/8 single and 11/16 crossed immediate reference answers in A, and 6/8 and 13/16 in B. Those references use the first four groups per panel. The entire short history fit into the byte-matched replay buffer. In a separate timing exercise with four uncached seed-201 requests, D and frozen v2.1 each answered 1/4, and ordinary Qwen and replay each answered 3/4. D took 7.89–8.53 seconds per request, v2.1 took 7.90–8.28 seconds. These observations do not establish a production speed difference.

The two supervised CPU stages took 4,023.5 wall seconds and peaked at 19.399 GiB sampled working memory. Both completed within the prospective ceilings. Independent replay verified 12,096 native trial rows, 120 ordinary-reference rows, 768 language rows, 4,032 matched storage lanes and the complete primary gate grid. Full-vocabulary argmax, rank and partition are original forward-time receipts. The public archive supports independent candidate re-ranking, matched-bank checks, joint counts and uncertainty estimates. [Costs](COSTS.md) · [Sealed recount](results/seal_recount.json) · [Evidence digests](evidence_sha256.json) · [Reproduction](REPLAY.md)

## Interpretation and review

The earliest failed requirement was immediate unrestricted recall of single and crossed facts. The tested input grammar fixes the key position and places a single-token value at the end of each statement. The results support a trainable improvement in expressing unseen synthetic assignments under these conditions. Broader grammar and free-running multi-token testing required a full pass. The extension receipt records the decision. [Extension](results/seal/extension.json)

For human review, a discriminating next experiment would keep the writer and four-direction basis fixed and compare the same trainable reader with and without distillation under matched updates and parameters. It could test whether coefficient prediction closes the measured oracle gap while preserving language behavior. This campaign stopped before collecting data for that comparison.
