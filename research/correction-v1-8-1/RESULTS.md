# v1.8.1 · Correction to the v1.8 development results

**HOLD.** Recounting the frozen v1.8 development predictions produces the same causal-site decision. None of the five qualifying splice terminals restored the unrestricted donor answer in enough groups. The crossed-task accuracy, interpretation of the swapped bank and forward count require corrections. The archive contains eight development groups and zero sealed model predictions. [Corrected numerical record](corrected_summary.json) · [Historical results](../observability-v1-8/RESULTS.md)

## Crossed intact competence

The question indexes semantic key 0 or 1. The archived answer list follows the order in which the two facts were stated. Four of eight groups presented the second key first. For those groups the original scorer assigned the other key’s target to all four questions. The correction looks up the answer by queried key and verifies it against the value token in the corresponding stored statement. It rescored the same model decisions. [Development inputs](../observability-v1-8/panels/dev.json) · [Unmodified native predictions](../observability-v1-8/development/predictions.jsonl)

| Metric | Hits or mean | Group-bootstrap 95% interval |
|---|---:|---:|
| Historical unrestricted, with 16 mislabeled rows | 14/32 (43.75%) | 21.875% to 68.75% |
| Corrected unrestricted | 5/32 (15.625%) | 3.125% to 28.125% |
| Corrected 32-way | 8/32 (25%) | 9.375% to 40.625% |
| Crossed interaction $D$, logits | −0.820687 | −1.248150 to −0.436447 |

The registered 80% unrestricted competence criterion fails. The original calculation of $D$ already returned to a fixed first-value-minus-second-value contrast before applying the four signs. Recomputing it from the semantic answer/foil logits gives the same value. Each interval resamples all four related answers together within each of the eight groups. These estimates describe development performance under this grammar. [Original crossed summary](../observability-v1-8/development/crossed.json) · [Original decision rules](../observability-v1-8/PROTOCOL.md)

## Fixed-recipient packet test

All donor swaps now use the original question’s target and foil. The selected query, correct answer and scoring convention stay fixed as the bank changes. Each arm had **0/8 unrestricted and 0/8 restricted** hits. The mean recipient margins were −0.28330 logits for the correct bank, −0.27489 for the swapped bank and −0.14767 for the zero bank. Correct minus swapped was −0.00841 logits (95% interval −0.02950 to +0.01007). Correct minus zero was −0.13563 (−0.27165 to −0.01274). The latter contrast is an observed margin regression on eight groups. The accuracy difference was zero in every matched group. The historical positive swapped margin scored each donor’s own answer. [All packet arms](../observability-v1-8/development/packet.jsonl)

## Causal-site decision

Intact Qwen answered **16/16 single-fact prompts** across eight reciprocal pairs. The final-normalization wiring receipt passed in 8/8 groups. The numerical recount derives restoration $R$ from the donor, reset and patched candidate logits for 48 site/group combinations. It independently compares donor, random, zero and wrong-history winners and checks the same-history candidate columns. The full-vocabulary wiring comparison and maximum same-history logit difference can be traced only to the stored forward-time checks. [Original causal records](../observability-v1-8/development/causal.jsonl) · [Independent recount](verify_archive.py)

| Single-position patch | $R\geq0.5$ | Unrestricted donor matches | Registered site result |
|---|---:|---:|---|
| L7, L14, L21 and L28, each | 0/8 | 0/8 | FAIL |
| L34 | 4/8 | 1/8 | FAIL |
| L40 | 8/8 | 8/8 | Oracle only |

The earliest supported failure on the path to bridge qualification is insufficient donor-answer restoration at the tested splice positions. L34 changed margins in four groups and reproduced the donor answer once. This experiment leaves other positions, distributed representations and possible packet readout mechanisms unresolved. L40 directly precedes the final normalization and vocabulary head. Bridge training, replicated sealed recall, delay and language qualification remained unmeasured. All probe measurements remain historical development diagnostics. [Original probe summaries](../observability-v1-8/development/probes.json)

## Corrected resource count and evidence scope

The native trace counter covered 344 forwards and 4,352 prompt-token positions. The packet path separately executed two storage passes and three queries per group, totaling 40 forwards and 232 additional positions. The reconstructed development total is **384 model forwards and 4,584 prompt-token positions**. The worker recorded 2,901.594 wall seconds. A peak memory measurement is unavailable. This correction used only the original records and model-free tests. [Development decision and original counters](../observability-v1-8/development/decision.json) · [Replay and byte provenance](REPLAY.md)

All numerical inputs are preserved at their canonical Git hashes. The separate correction records the disposition of four historical files originally hashed with CRLF and four with LF. Global native winners and full-vocabulary comparisons are constrained by the archived receipts. The repeated development contexts, official site selection, and eight independent groups limit population inference. Further model work requires human review.
