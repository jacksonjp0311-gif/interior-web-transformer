# Causal interventions on the intact teacher

**HOLD**. The registered intervention decision was BLOCKED (teacher_budget_incomplete). No teacher interface was selected.

Untouched intact Qwen recovered 24/24 single-fact and 48/48 crossed targets across 12 development groups. Its 32-way counts were 24/24 and 48/48. The intervention replaces Qwen activations. A successful intervention establishes native access from that donor activation. Packet recall requires a separate test.

The sweep specifies 12 placements. Of those, 2 have all 360 signed intervention observations and 1 have at least one observation with incomplete coverage. The archive contains 1184 baseline and intervention score rows, including 208 recipient-correct restoration rows. Reciprocal wrong-donor scores and matched same/zero duplicates can refer to the same physical forward. [Raw rows](diagnostic/teacher_predictions.jsonl) · [Frozen specification](PROTOCOL.md)

## Baseline at matched positions

| Task | Input | Native unrestricted | 32-way |
| --- | --- | --- | --- |
| single | intact | 24/24 | 24/24 |
| single | reset | 0/24 | 1/24 |
| crossed | intact | 48/48 | 48/48 |
| crossed | reset | 0/48 | 2/48 |

## Raw coverage and adjudication

| Placement | Registered disposition | correct | wrong | same | random | zero |
| --- | --- | --- | --- | --- | --- | --- |
| L40.answer | Wiring passed | 72 | 72 | 72 | 72 | 72 |
| L34.all | Wiring passed | 72 | 72 | 72 | 72 | 72 |
| L7.answer | Descriptive only | 64 | 64 | 64 | 64 | 64 |
| L14.answer | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L21.answer | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L28.answer | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L34.answer | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L28.last2 | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L34.last2 | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L28+L34.answer | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L28+L34.last2 | Unmeasured | 0 | 0 | 0 | 0 | 0 |
| L34.prefix | Unmeasured | 0 | 0 | 0 | 0 | 0 |

## Native answers and binary-margin restoration

Native and 32-way counts use the fixed recipient answer. The R column counts paired restorations of at least half the original true-over-foil margin increase among eligible denominators greater than 0.5. Group successes require every reciprocal trial in the group to restore the correct donor word over the whole vocabulary and R ≥ 0.5. Incomplete placements contribute descriptive counts only.

| Placement | Task | Measured/trials | Native hits | 32-way hits | R ≥ 0.5 / eligible | Successful / fully measured groups |
| --- | --- | --- | --- | --- | --- | --- |
| L40.answer | single | 24/24 | 24/24 | 24/24 | 24/24 | 12/12 |
| L40.answer | crossed | 48/48 | 48/48 | 48/48 | 45/45 | 9/12 |
| L34.all | single | 24/24 | 24/24 | 24/24 | 24/24 | 12/12 |
| L34.all | crossed | 48/48 | 48/48 | 48/48 | 45/45 | 9/12 |
| L7.answer | single | 24/24 | 0/24 | 1/24 | 0/24 | 0/12 |
| L7.answer | crossed | 40/48 | 0/40 | 2/40 | 0/38 | 0/10 |

## Patches as paired logit interventions

Each value is mean correct patch minus position-matched reset in true-over-foil logits. Intervals resample complete groups within a task 10,000 times at the frozen seed. For partial placements these observed groups are a computationally ordered subset. Their intervals cannot qualify an interface.

| Placement | Task | Complete groups | Paired logit gain [95%] |
| --- | --- | --- | --- |
| L40.answer | single | 12 | +11.9253 [+11.1547, +12.7544] |
| L40.answer | crossed | 12 | +2.9873 [+2.4839, +3.5561] |
| L34.all | single | 12 | +11.9253 [+11.1547, +12.7544] |
| L34.all | crossed | 12 | +2.9873 [+2.4839, +3.5561] |
| L7.answer | single | 12 | +0.0277 [+0.0001, +0.0573] |
| L7.answer | crossed | 10 | +0.0033 [-0.0049, +0.0128] |

## Counterfactual controls

Wrong, random and zero columns count complete groups in which at least one recipient answer was produced under the named control. Self counts individual same-reset restorations with either a changed unrestricted winner or a maximum absolute vocabulary logit difference above 0.001.

| Placement | Task | Wrong / groups | Random / groups | Zero / groups | Self discrepancies / rows |
| --- | --- | --- | --- | --- | --- |
| L40.answer | single | 0/12 | 0/12 | 0/12 | 0/24 |
| L40.answer | crossed | 0/12 | 0/12 | 0/12 | 0/48 |
| L34.all | single | 0/12 | 0/12 | 0/12 | 0/24 |
| L34.all | crossed | 0/12 | 0/12 | 0/12 | 0/48 |
| L7.answer | single | 0/12 | 0/12 | 0/12 | 0/24 |
| L7.answer | crossed | 0/10 | 0/10 | 0/10 | 0/40 |

The required joint and constituent measurements did not yield a registered interaction estimate.

The diagnostic supervisor recorded 3576.953 wall seconds, 19683.641 CPU seconds, a peak working set of 14.472 GiB and 8 logical CPUs. Its worker status was complete. The worker counted 158 native forwards and 8 graft forwards across 27,260 token positions. [Supervisor receipt](diagnostic/resource.json)
