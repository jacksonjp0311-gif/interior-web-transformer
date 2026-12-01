# Native binding qualification, v1.7.0

The registered decision was **HOLD**. Development selected **projection_only** and licensed the **single** tier. The summary contains 112 native prediction rows. There were 7 passing gates, 8 failing gates and 82 blocked gates. [Preregistered criteria](PROTOCOL.md) · [Machine-readable estimates](summary.json)

In replication A, own, swapped and zero packet banks recovered 0 / 0 / 0 of 8 candidate answers and 0 / 0 / 0 of 8 unrestricted answers on the immediate one-key test. Untouched Qwen with the statement in context recovered 8/8 unrestricted.
In replication B, own, swapped and zero packet banks recovered 0 / 0 / 0 of 8 candidate answers and 0 / 0 / 0 of 8 unrestricted answers on the immediate one-key test. Untouched Qwen with the statement in context recovered 8/8 unrestricted.

Intact unrestricted two-fact recall was 10/16 in A and 4/16 in B. The curriculum stopped at one fact. The selected adapter therefore has no held-out estimate of crossed binding D, of loss over delay, or of interference from a competing final statement. The separately preregistered historical stage audit can address observability on these crossed streams.

The selected and historical native heads returned the same unrestricted winner on 16/16 matched correct-bank trials. Their maximum absolute candidate-logit differences by panel were A 0.000512, B 0.000345. The plain recurrent baseline had 1 correct-bank candidate hit(s). Its swapped, zero and seeded controls also returned the correct candidate on 1 of those trial(s).

The numerator counts paired score rows. One-key cells contain four contexts with two reciprocal assignments each. A complete crossed cell contains four contexts with two assignments and both queries, for 16 rows. Distinct configurations and controls see the same cases. The fixed word bank contains 32 candidates per split, including eight primary crossed targets. [Panels and exact denominators](PANELS.md)

## Development decisions and intact competence

Before qualification, the fit was restricted to training contexts and frozen using the development selection rule. Development selects the model with lowest own-bank full-vocabulary cross-entropy. For a two-key native binding claim the crossed tier must have been opened. A gated-off tier has no native evaluation result. Intact Qwen still receives both immediate benchmark tasks in each replication. An unrestricted claim requires at least 80% intact unrestricted recall in both development and that replication.

| Development tier | Decision | Chosen configuration | Progression basis or blocking reason |
|---|---|---|---|
| single | FAIL | projection_only | both |
| crossed | BLOCKED | — | previous_gate |
| delays | BLOCKED | — | previous_gate |


| Panel | Task | n | Intact 32-way hits | Intact unrestricted hits | Intact full % [CI] | Query-only 32 / full hits | 80% unrestricted competence |
|---|---|---|---|---|---|---|---|
| Dev | single | 8 | — | 8 | 100.00 [100.00, 100.00] | — | PASS |
| A | single | 8 | 8 | 8 | 100.00 [100.00, 100.00] | 0 / 0 of 8 | PASS |
| B | single | 8 | 8 | 8 | 100.00 [100.00, 100.00] | 0 / 0 of 8 | PASS |
| Dev | crossed | 16 | — | 2 | 12.50 [0.00, 37.50] | — | FAIL |
| A | crossed | 16 | 10 | 10 | 62.50 [50.00, 75.00] | 0 / 0 of 16 | FAIL |
| B | crossed | 16 | 4 | 4 | 25.00 [25.00, 25.00] | 0 / 0 of 16 | FAIL |

## Decisions by panel and endpoint

Candidate and unrestricted thresholds are 50% and 25%, respectively, with positive paired lower 95% limits for own minus both swapped and zero accuracy. The crossed interaction uses four signed vocabulary-logit differences. Positive evidence requires its lower endpoint above zero. In the one-fact design the corresponding statistic measures preference for the correct bank and cannot test key–value binding. Each CI uses all 256 ordered resamples of four whole context families. The two replications are evaluated separately.

A zero immediate accuracy makes the retained fraction undefined. For an otherwise eligible delayed cell the registered implementation then fails the retention gate. A blocked native gate has no eligible conclusion, which can occur when curriculum did not reach the endpoint, data are incomplete, the intact prerequisite failed, or a mediation contrast had the wrong sign.

| Rep. | Endpoint | Intact | 32-way | Unrestricted | Margin / D | Mediation | Retained 32 | Retained full | Interpretation |
|---|---|---|---|---|---|---|---|---|---|
| A | One fact | PASS | FAIL | FAIL | FAIL | BLOCKED | — | — | immediate or delayed endpoint measured |
| A | Crossed, immediate | FAIL | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | — | tier not licensed |
| A | Crossed, 2 unrelated | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| A | Crossed, 2 competing | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| A | Crossed, 8 unrelated | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| A | Crossed, 8 competing | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| A | Crossed, 32 unrelated | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| A | Crossed, 32 competing | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| B | One fact | PASS | FAIL | FAIL | FAIL | BLOCKED | — | — | immediate or delayed endpoint measured |
| B | Crossed, immediate | FAIL | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | — | tier not licensed |
| B | Crossed, 2 unrelated | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| B | Crossed, 2 competing | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| B | Crossed, 8 unrelated | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| B | Crossed, 8 competing | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| B | Crossed, 32 unrelated | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |
| B | Crossed, 32 competing | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — | BLOCKED | BLOCKED | tier not licensed |


| Rep. | Measured endpoint | 32 gain vs donor (pp) | 32 gain vs zero (pp) | Full gain vs donor (pp) | Full gain vs zero (pp) | Own cue margin or crossed D (logits) |
|---|---|---|---|---|---|---|
| A | One fact | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.002 [-0.028, 0.027] |
| B | One fact | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.0006 [-0.002, 0.00041] |

## All evaluated native interfaces

Each four-entry count is ordered own / swapped / literal-zero / reset-to-seeded-bank. Untouched Qwen sees either the full ordinary prompt or only the query, and is reported separately. Candidate losses use the 32-way normalization. Full-vocabulary losses use the archived log partition. All losses are in nats per answer. The native cue margin equals D in the crossed design and the signed bank preference in the one-key design.

### Replication A


| Endpoint | Configuration | n | Candidate hits | Unrestricted hits | Own margin [CI] | Own candidate loss [CI] | Own full loss [CI] |
|---|---|---|---|---|---|---|---|
| One fact | historical | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.002 [-0.028, 0.027] | 4.557 [3.751, 5.228] | 14.229 [13.370, 14.824] |
| One fact | novelty | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.003 [-0.023, 0.018] | 4.567 [3.805, 5.222] | 14.396 [13.524, 15.007] |
| One fact | plain | 8 | 1 / 1 / 1 / 1 | 0 / 0 / 0 / 0 | 0.011 [0.001, 0.022] | 4.184 [3.388, 4.658] | 15.994 [15.213, 16.590] |
| One fact | delta | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.017 [-0.002, 0.044] | 4.556 [3.820, 5.154] | 14.568 [13.764, 15.200] |
| One fact | projection_only | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.002 [-0.028, 0.027] | 4.557 [3.751, 5.228] | 14.229 [13.370, 14.824] |
| One fact | writer_only | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.019 [-0.043, 0.005] | 4.566 [3.841, 5.165] | 14.578 [13.814, 15.185] |
| One fact | combined | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.005 [-0.030, 0.045] | 4.559 [3.839, 5.149] | 14.569 [13.809, 15.182] |


### Replication B


| Endpoint | Configuration | n | Candidate hits | Unrestricted hits | Own margin [CI] | Own candidate loss [CI] | Own full loss [CI] |
|---|---|---|---|---|---|---|---|
| One fact | historical | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.0006 [-0.002, 0.00041] | 5.865 [4.544, 6.850] | 15.086 [14.430, 15.695] |
| One fact | novelty | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.001 [-0.064, 0.040] | 5.797 [4.444, 6.810] | 15.096 [14.455, 15.704] |
| One fact | plain | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.033 [-0.006, 0.072] | 4.222 [3.532, 4.990] | 16.433 [15.646, 17.220] |
| One fact | delta | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.002 [-0.004, -0.00019] | 5.767 [4.269, 7.077] | 15.334 [14.626, 16.043] |
| One fact | projection_only | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.0006 [-0.002, 0.00041] | 5.865 [4.544, 6.850] | 15.086 [14.430, 15.695] |
| One fact | writer_only | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.004 [-0.012, 0.00011] | 5.787 [4.304, 7.078] | 15.347 [14.644, 16.050] |
| One fact | combined | 8 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | -0.004 [-0.007, -0.002] | 5.775 [4.277, 7.077] | 15.341 [14.637, 16.045] |

## Ordinary-context and swapped-read controls

The replay baseline sees each complete stored passage with the ordinary context present. The untouched reset baseline sees only the key query. For complete licensed cells its denominator equals the native denominator. These comparisons use the actual measured prompts at each delay. The donor-restoration intervention keeps the donor’s other computations and substitutes the recipient’s final-position first-splice read output.

| Rep. | Licensed endpoint | Ordinary replay 32 / full | Untouched reset 32 / full |
|---|---|---|---|
| A | One fact | 8 / 8 of 8 | 0 / 0 of 8 |
| B | One fact | 8 / 8 of 8 | 0 / 0 of 8 |


| Rep. | Immediate task | Own − donor (logits) | Restored − donor [CI] | Restoration above half of own − donor [CI] | Mediation gate |
|---|---|---|---|---|---|
| A | single | -0.005 [-0.055, 0.055] | -4e-05 [-6.5e-05, -7.8e-06] | — | BLOCKED |
| B | single | -0.001 [-0.003, 0.00083] | 8.4e-06 [-4.5e-05, 6.1e-05] | — | BLOCKED |


## Retention over cue-free chunks

A delayed success requires at least 80% of immediate recall in the same answer space. The paired contrast is delayed accuracy minus 0.8 times immediate accuracy, in percentage points. A competing endpoint replaces only the final, length-matched chunk of its otherwise shared prefix.
No complete licensed native delay endpoint is available. The decay schedule has no measured native retention rate in this campaign.

## Target edits and collateral breakage

These measurements use two development contexts after candidate selection. A single edit replaces one value and leaves the other fact unchanged. Target preference shift is the post-edit minus pre-edit change in the replacement-minus-old value logit gap. A collateral break counts only when the unchanged answer was correct before the edit and then became wrong. The columns distinguish total collateral queries from that at-risk denominator. These are developmental diagnostics with no new held-out effect claim. [Edit protocol](edits17.py)

| Model | Scope | Edited n | Old cue correct | New cue correct | Target preference shift (logits) | Collateral n | At risk | Broke | Break rate |
|---|---|---|---|---|---|---|---|---|---|
| historical | restricted | 4 | 0 | 0 | 0.001 | 4 | 0 | 0 | unestimable |
| historical | unrestricted | 4 | 0 | 0 | 0.001 | 4 | 0 | 0 | unestimable |
| novelty | restricted | 4 | 0 | 0 | 0.046 | 4 | 0 | 0 | unestimable |
| novelty | unrestricted | 4 | 0 | 0 | 0.046 | 4 | 0 | 0 | unestimable |
| plain | restricted | 4 | 0 | 0 | -0.020 | 4 | 0 | 0 | unestimable |
| plain | unrestricted | 4 | 0 | 0 | -0.020 | 4 | 0 | 0 | unestimable |
| delta | restricted | 4 | 0 | 0 | -0.005 | 4 | 0 | 0 | unestimable |
| delta | unrestricted | 4 | 0 | 0 | -0.005 | 4 | 0 | 0 | unestimable |
| projection_only | restricted | 4 | 0 | 0 | 0.001 | 4 | 0 | 0 | unestimable |
| projection_only | unrestricted | 4 | 0 | 0 | 0.001 | 4 | 0 | 0 | unestimable |
| writer_only | restricted | 4 | 0 | 0 | -0.004 | 4 | 0 | 0 | unestimable |
| writer_only | unrestricted | 4 | 0 | 0 | -0.004 | 4 | 0 | 0 | unestimable |
| combined | restricted | 4 | 0 | 0 | -0.023 | 4 | 0 | 0 | unestimable |
| combined | unrestricted | 4 | 0 | 0 | -0.023 | 4 | 0 | 0 | unestimable |


## Ordinary-language preservation

One final token is scored for each of eight independently authored passages, under full and suffix-reset context. Excess loss is the selected or historical graft’s mean unrestricted negative log probability minus untouched Qwen’s mean, in nats. The paired 95% interval uses 20,000 fixed-seed passage resamples. The selected model passes each language gate at no more than +0.25 nats mean excess. This is a small preservation assay.

| Input | Model | n | Untouched hits | Model hits | Untouched loss | Model loss | Excess loss [CI] | Gate |
|---|---|---|---|---|---|---|---|---|
| intact | historical | 8 | 3 | 4 | 1.265 | 1.324 | 0.059 [0.029, 0.090] | comparator |
| intact | projection_only | 8 | 3 | 4 | 1.265 | 1.324 | 0.059 [0.029, 0.090] | PASS |
| reset | historical | 8 | 4 | 5 | 1.545 | 1.539 | -0.006 [-0.038, 0.018] | comparator |
| reset | projection_only | 8 | 4 | 5 | 1.545 | 1.539 | -0.006 [-0.038, 0.018] | PASS |


## Scope of the evidence

The unrestricted winning ID and vocabulary log partition are archived along with all 32 candidate logits. Candidate rankings and candidate/full probabilities of the actual answer can be replayed. Recomputing a vocabulary winner outside those 32 candidates requires the privately held checkpoint or full logits. A significant one-key bank contrast would not establish key-dependent retrieval, and a positive crossed D alone would not establish complete native recall. A finite-state bound or a bank geometry difference also cannot satisfy the prediction gates. The historical write-stage audit examines a separate fixed mechanism on the same panels. There was one shared training seed. The two independent qualification replications test new names, values and text families. [Native predictions](native/native.jsonl) · [Unconditional competence](native/competence.jsonl) · [Ordinary context](native/context.jsonl) · [Postselection edits](native/development_edits.jsonl) · [Language data](native/language.jsonl)
