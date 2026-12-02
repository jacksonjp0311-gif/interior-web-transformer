# Native memory development

All scores below use the independent development split. Final model selection reused this split. The two optimizer seeds share the scored stimuli. Held-out qualification has its own evidence.

**Development PASS.** The frozen ranking selected **additive-gated** for both seeds. Initial eligibility, including language preservation, was **True**. Full development eligibility was **False**.

## Optimizer and ablation coverage

Each fit used native full-vocabulary loss. The table counts actual updates by curriculum tier. Step timings sum the measured optimizer calls, including any frozen features or teacher targets filled during those calls. Initial prefetch and development scoring are separate.

| Architecture and seed | Steps | Single | Crossed | Retention | Update seconds |
| --- | --- | --- | --- | --- | --- |
| delta-linear.201 | 64 | 32 | 16 | 16 | 352.9 |
| delta-linear.202 | 64 | 32 | 16 | 16 | 321.6 |
| delta-gated.201 | 64 | 32 | 16 | 16 | 53.4 |
| delta-gated.202 | 64 | 32 | 16 | 16 | 52.9 |
| additive-gated.201 | 64 | 32 | 16 | 16 | 53.6 |
| additive-gated.202 | 64 | 32 | 16 | 16 | 53.4 |
| ungated-write.201 | 64 | 32 | 16 | 16 | 54.0 |
| ungated-write.202 | 64 | 32 | 16 | 16 | 52.7 |

## Immediate development measurements

Hits are unrestricted, then restricted to 32 candidates. CE is native target-token negative log likelihood in nats. D is the signed four-cell binding interaction. Intervals are pointwise, resampling independent contexts with reciprocal assignments and both queries kept together. Each single-fact pair has one queried key per assignment. The crossed pair has two. Step zero measures the initialized memory interface.

| Architecture and seed | Step | Facts | Correct hits, full / 32-way | CE | Crossed D [95% CI] | Initial/full criteria |
| --- | --- | --- | --- | --- | --- | --- |
| delta-linear.201 | 0 | 1 | 8/16, 14/16 | 2.908 | — | pass/fail |
| delta-linear.201 | 32 | 1 | 11/16, 15/16 | 2.056 | — | pass/fail |
| delta-linear.201 | 48 | 2 | 13/32, 30/32 | 2.833 | 8.836 [6.595, 10.697] | pass/fail |
| delta-linear.201 | 64 | 1 | 9/16, 15/16 | 2.436 | — | pass/fail |
| delta-linear.201 | 64 | 2 | 19/32, 30/32 | 2.485 | 8.944 [6.726, 10.719] | pass/fail |
| delta-linear.202 | 0 | 1 | 8/16, 14/16 | 2.908 | — | pass/fail |
| delta-linear.202 | 32 | 1 | 9/16, 15/16 | 2.620 | — | pass/fail |
| delta-linear.202 | 48 | 2 | 17/32, 27/32 | 2.649 | 8.678 [6.742, 10.478] | pass/fail |
| delta-linear.202 | 64 | 1 | 10/16, 15/16 | 2.363 | — | pass/fail |
| delta-linear.202 | 64 | 2 | 19/32, 28/32 | 2.511 | 8.631 [6.813, 10.381] | pass/fail |
| delta-gated.201 | 0 | 1 | 8/16, 14/16 | 3.402 | — | pass/fail |
| delta-gated.201 | 32 | 1 | 8/16, 14/16 | 2.841 | — | pass/fail |
| delta-gated.201 | 48 | 2 | 13/32, 28/32 | 3.341 | 8.503 [6.307, 10.302] | pass/fail |
| delta-gated.201 | 64 | 1 | 9/16, 14/16 | 2.462 | — | pass/fail |
| delta-gated.201 | 64 | 2 | 17/32, 29/32 | 2.568 | 8.850 [6.494, 10.751] | pass/fail |
| delta-gated.202 | 0 | 1 | 8/16, 14/16 | 3.402 | — | pass/fail |
| delta-gated.202 | 32 | 1 | 9/16, 15/16 | 2.564 | — | pass/fail |
| delta-gated.202 | 48 | 2 | 14/32, 28/32 | 2.967 | 8.121 [6.316, 9.915] | pass/fail |
| delta-gated.202 | 64 | 1 | 9/16, 15/16 | 2.593 | — | pass/fail |
| delta-gated.202 | 64 | 2 | 17/32, 29/32 | 2.741 | 9.091 [7.247, 10.791] | pass/fail |
| additive-gated.201 | 0 | 1 | 8/16, 14/16 | 3.402 | — | pass/fail |
| additive-gated.201 | 32 | 1 | 8/16, 14/16 | 2.841 | — | pass/fail |
| additive-gated.201 | 48 | 2 | 10/32, 29/32 | 3.243 | 8.040 [5.784, 9.872] | pass/fail |
| additive-gated.201 | 64 | 1 | 8/16, 14/16 | 2.630 | — | pass/fail |
| additive-gated.201 | 64 | 2 | 17/32, 28/32 | 2.708 | 9.116 [6.565, 11.192] | pass/fail |
| additive-gated.202 | 0 | 1 | 8/16, 14/16 | 3.402 | — | pass/fail |
| additive-gated.202 | 32 | 1 | 9/16, 15/16 | 2.564 | — | pass/fail |
| additive-gated.202 | 48 | 2 | 11/32, 28/32 | 3.250 | 7.586 [6.046, 9.208] | pass/fail |
| additive-gated.202 | 64 | 1 | 11/16, 15/16 | 2.383 | — | pass/fail |
| additive-gated.202 | 64 | 2 | 19/32, 29/32 | 2.579 | 8.671 [6.956, 10.350] | pass/fail |
| ungated-write.201 | 0 | 1 | 8/16, 14/16 | 2.960 | — | pass/fail |
| ungated-write.201 | 32 | 1 | 12/16, 15/16 | 2.218 | — | pass/fail |
| ungated-write.201 | 48 | 2 | 19/32, 30/32 | 2.564 | 8.743 [6.517, 10.550] | pass/fail |
| ungated-write.201 | 64 | 1 | 8/16, 15/16 | 2.363 | — | pass/fail |
| ungated-write.201 | 64 | 2 | 18/32, 30/32 | 2.366 | 9.761 [7.236, 11.843] | pass/fail |
| ungated-write.202 | 0 | 1 | 8/16, 14/16 | 2.960 | — | pass/fail |
| ungated-write.202 | 32 | 1 | 8/16, 15/16 | 3.040 | — | pass/fail |
| ungated-write.202 | 48 | 2 | 17/32, 28/32 | 2.718 | 8.151 [6.388, 9.834] | pass/fail |
| ungated-write.202 | 64 | 1 | 8/16, 15/16 | 2.780 | — | pass/fail |
| ungated-write.202 | 64 | 2 | 16/32, 29/32 | 2.894 | 9.157 [7.053, 11.097] | pass/fail |

Raw data cover 40 of 40 full candidate-by-step cells. An incomplete cell can supply descriptive counts when whole paired groups are available.

## Matched state interventions at the final step

Every intervention holds the recipient query, target and foil fixed. The donor supplies the other assignment’s state. Zero supplies a fresh matrix. Disabled scores ordinary reset Qwen. Margin gains are correct minus control in native target-minus-foil logits.

| Architecture and seed | Facts | Correct | Swapped | Zero | Disabled | Margin gain vs swapped [95% CI] | Margin gain vs zero [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| delta-linear.201 | 1 | 9/16, 15/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 17.534 [13.614, 20.627] | 8.767 [6.807, 10.313] |
| delta-linear.201 | 2 | 19/32, 30/32 | 0/32, 1/32 | 0/32, 2/32 | 0/32, 2/32 | 17.888 [13.451, 21.438] | 8.944 [6.726, 10.719] |
| delta-linear.202 | 1 | 10/16, 15/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 17.847 [13.637, 21.481] | 8.923 [6.818, 10.740] |
| delta-linear.202 | 2 | 19/32, 28/32 | 0/32, 1/32 | 0/32, 2/32 | 0/32, 2/32 | 17.262 [13.626, 20.762] | 8.631 [6.813, 10.381] |
| delta-gated.201 | 1 | 9/16, 14/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 17.594 [13.163, 21.297] | 8.797 [6.582, 10.648] |
| delta-gated.201 | 2 | 17/32, 29/32 | 0/32, 0/32 | 0/32, 2/32 | 0/32, 2/32 | 17.699 [12.989, 21.502] | 8.850 [6.494, 10.751] |
| delta-gated.202 | 1 | 9/16, 15/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 16.510 [12.926, 19.501] | 8.255 [6.463, 9.750] |
| delta-gated.202 | 2 | 17/32, 29/32 | 0/32, 1/32 | 0/32, 2/32 | 0/32, 2/32 | 18.181 [14.494, 21.581] | 9.091 [7.247, 10.791] |
| additive-gated.201 | 1 | 8/16, 14/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 17.688 [13.571, 20.998] | 8.844 [6.785, 10.499] |
| additive-gated.201 | 2 | 17/32, 28/32 | 0/32, 0/32 | 0/32, 2/32 | 0/32, 2/32 | 18.231 [13.131, 22.384] | 9.116 [6.565, 11.192] |
| additive-gated.202 | 1 | 11/16, 15/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 17.519 [13.635, 20.703] | 8.760 [6.817, 10.351] |
| additive-gated.202 | 2 | 19/32, 29/32 | 0/32, 1/32 | 0/32, 2/32 | 0/32, 2/32 | 17.341 [13.911, 20.701] | 8.671 [6.956, 10.350] |
| ungated-write.201 | 1 | 8/16, 15/16 | 0/16, 1/16 | 0/16, 2/16 | 0/16, 2/16 | 18.152 [13.845, 21.729] | 9.076 [6.923, 10.865] |
| ungated-write.201 | 2 | 18/32, 30/32 | 0/32, 1/32 | 0/32, 2/32 | 0/32, 2/32 | 19.522 [14.472, 23.686] | 9.761 [7.236, 11.843] |
| ungated-write.202 | 1 | 8/16, 15/16 | 0/16, 0/16 | 0/16, 2/16 | 0/16, 2/16 | 17.458 [13.279, 21.010] | 8.729 [6.639, 10.505] |
| ungated-write.202 | 2 | 16/32, 29/32 | 0/32, 1/32 | 0/32, 2/32 | 0/32, 2/32 | 18.314 [14.106, 22.194] | 9.157 [7.053, 11.097] |

## Native baselines on identical groups

Ordinary intact history, equal-byte token replay and the historical graft use the first four registered groups. For each completed reference cell the table includes the new correct-bank rows from exactly the same groups. The historical graft kept its previous training budget.

| Path | Facts | Groups | Hits, full / 32-way | CE, nats |
| --- | --- | --- | --- | --- |
| historical_correct | 1 | 4 | 0/8, 1/8 | 9.894 |
| historical_swapped | 1 | 4 | 0/8, 1/8 | 9.902 |
| historical_zero | 1 | 4 | 0/8, 1/8 | 9.854 |
| intact | 1 | 4 | 4/8, 8/8 | 1.583 |
| replay | 1 | 4 | 4/8, 8/8 | 1.583 |
| delta-linear.201 correct | 1 | 4 | 4/8, 7/8 | 2.555 |
| delta-linear.202 correct | 1 | 4 | 5/8, 7/8 | 2.397 |
| delta-gated.201 correct | 1 | 4 | 5/8, 6/8 | 2.427 |
| delta-gated.202 correct | 1 | 4 | 4/8, 7/8 | 2.827 |
| additive-gated.201 correct | 1 | 4 | 3/8, 6/8 | 2.735 |
| additive-gated.202 correct | 1 | 4 | 4/8, 7/8 | 2.701 |
| ungated-write.201 correct | 1 | 4 | 4/8, 7/8 | 2.257 |
| ungated-write.202 correct | 1 | 4 | 3/8, 7/8 | 2.799 |
| historical_correct | 2 | 4 | 0/16, 2/16 | 9.970 |
| historical_swapped | 2 | 4 | 0/16, 2/16 | 9.971 |
| historical_zero | 2 | 4 | 0/16, 2/16 | 9.883 |
| intact | 2 | 4 | 9/16, 10/16 | 1.215 |
| replay | 2 | 4 | 9/16, 10/16 | 1.215 |
| delta-linear.201 correct | 2 | 4 | 10/16, 14/16 | 2.473 |
| delta-linear.202 correct | 2 | 4 | 10/16, 13/16 | 2.570 |
| delta-gated.201 correct | 2 | 4 | 10/16, 13/16 | 2.430 |
| delta-gated.202 correct | 2 | 4 | 7/16, 14/16 | 2.884 |
| additive-gated.201 correct | 2 | 4 | 8/16, 12/16 | 2.678 |
| additive-gated.202 correct | 2 | 4 | 8/16, 14/16 | 2.829 |
| ungated-write.201 correct | 2 | 4 | 11/16, 14/16 | 2.133 |
| ungated-write.202 correct | 2 | 4 | 6/16, 14/16 | 2.887 |

## Ordinary-language preservation

Each paired excess NLL subtracts ordinary Qwen on the same target word and prompt. Positive values indicate degradation. Each bank’s upper 95% limit must be at most +0.25 nats. The eight final-token prompts characterize this intervention on a small authored sample.

| Architecture and seed | Zero excess, nats [95% CI] | Carried excess, nats [95% CI] | Both arms |
| --- | --- | --- | --- |
| delta-linear.201 | 0.000 [0.000, 0.000] | 0.175 [-0.072, 0.435] | fail |
| delta-linear.202 | 0.000 [0.000, 0.000] | 0.001 [-0.166, 0.238] | pass |
| delta-gated.201 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | pass |
| delta-gated.202 | 0.000 [0.000, 0.000] | -0.030 [-0.084, -0.000] | pass |
| additive-gated.201 | 0.000 [0.000, 0.000] | 0.001 [-0.000, 0.002] | pass |
| additive-gated.202 | 0.000 [0.000, 0.000] | -0.014 [-0.042, 0.000] | pass |
| ungated-write.201 | 0.000 [0.000, 0.000] | 0.055 [-0.004, 0.167] | pass |
| ungated-write.202 | 0.000 [0.000, 0.000] | -0.016 [-0.047, -0.000] | pass |

## Earliest remaining development bottleneck

The selected fits reached the initial accuracy and gain criteria. Full immediate single-fact recall remained unresolved (additive-gated.201 unrestricted <80%, additive-gated.202 unrestricted <80%).

Development measurements alone cannot establish a transferable repair. Delayed states appear in the training curriculum. The development scoreboard contains immediate tasks and language preservation. Delayed qualification requires the separate held-out evidence.

## Verification and resource scope

**The original training CE audit failed.** Of 512 optimizer updates, 206 exceeded the original agreement tolerance between the logged native loss and the reconstructed loss. The median absolute discrepancy was 0.00002319 nats across all updates and 0.00003378 nats among violations. The maximum was 0.00007272 nats. Each violating update had a lower logged loss. The supplementary enumeration retains every failed update. The remaining original assertions and 8,192 non-CE numerical comparisons completed at their original tolerances.

Training computed a float32 batched log-softmax, selected the target entries, and averaged them. Reconstruction subtracts each saved target logit from a separately reduced float32 log partition and averages in Python. A model-free calculation demonstrates numerical differences between those expressions. The archive omits most vocabulary logits, so it cannot establish the precise source of each historical discrepancy. The selection verifier uses the separately archived development predictions. Teacher KL, collateral, retention and language penalties enter the training audit as reported scalars.

The independent development verifier matched 40 recorded cell summaries and returned **PASS**. Candidate logits recover the restricted argmax. The target logit and archived full-vocabulary log partition recover native target CE. The global vocabulary winner is a runtime receipt. The omitted vocabulary columns prevent a full independent reranking.

Guard status **complete**. Fit-stage wall time was 1575.9 seconds and process-tree CPU time was 9551.0 seconds. Peak sampled resident memory was 18.124 GiB on 8 logical CPUs. The precommitted stage ceiling was 5400 wall seconds. The private campaign occupied 44,492,743 bytes immediately before its guard receipt.

| Native path | Calls | Lanes | Token positions | Instrumented seconds |
| --- | --- | --- | --- | --- |
| current_chunk_features | 12 | 53 | 437 | 151.05 |
| current_store_first_block | 20 | 173 | 865 | 6.78 |
| historical_query | 6 | 72 | 720 | 121.22 |
| historical_store | 3 | 24 | 120 | 45.86 |
| native_context | 30 | 194 | 4370 | 629.72 |
| native_head | 2161 | 13900 | 13900 | 324.51 |
| reset_disabled_query | 2 | 2 | 20 | 16.81 |
| reset_reference_native_full | 1 | 1 | 10 | 12.17 |

The shared frozen output matrix used 2,034,237,440 bytes; loading it took 0.84 seconds. Measured runtime sections may overlap, and their seconds must not be summed as campaign wall time.

| Development-evaluation path | Accumulated instrumented seconds |
| --- | --- |
| additive-gated.201 | 13.99 |
| additive-gated.202 | 13.60 |
| delta-gated.201 | 13.78 |
| delta-gated.202 | 13.82 |
| delta-linear.201 | 89.33 |
| delta-linear.202 | 13.93 |
| historical | 167.09 |
| intact+equal_byte_replay | 58.34 |
| ungated-write.201 | 13.84 |
| ungated-write.202 | 13.90 |

Candidate timings include storage and four bank controls, score extraction and geometry. Historical timings include three state controls. Intact and equal-byte replay timings cover both comparators together. Immutable current-chunk features can be shared in development. These operations and batches differ from single-query deployment latency.

| Numerical receipt | SHA-256 |
| --- | --- |
| training.jsonl | 8be41d53370a5201a8f550b5f8da060ec0773aa81daac771166a3b9c512f1306 |
| development.jsonl | 177cd317b9aba8a4dc64a8b1ca6e50e562d473dac859a259ac537b06d09e92f0 |
| fits.jsonl | b64b608499b77c8e67dd5e36c9012dfc2349661ac2a91537b83f8ae29642399d |
| selection.json | 38191c30865b9783b43c7e781f37ff2d3e1cdc702b7a990ef6b6d2900ddd23c6 |
| resource.json | 3befc305e2947b71390c13b66b694a148d79741da31c10f3e4094a670ef79ae8 |
| runtime_resource.json | d39001fe180bbcae0be525795c65e36c16fdcb5494d57930f17a8ae622a5cff0 |
