# Native expression development protocol

The inputs are the two fitted v2.1 ridge checkpoints, the new training book and the new development book. The fitter checks the two historical file digests before it creates any readers. Both Qwen and the complete inherited v2.1 module stay frozen, including the old query address and read bridge. Every arm carries 523,280 bytes. Arm A is the unmodified reference. B learns a query-conditioned positive scalar on the existing read direction. C learns a low-rank direction with background correction. D predicts coefficients in a bounded memory-conditioned basis and receives an additional supervised loss from training-only oracle interventions. A has zero optimizer steps. B, C and D have identical optimizer schedules within each seed. Exact trainable, frozen and buffer counts are reported separately. [Reader](reader22.py) · [Fitter](fit22.py)

## Data use and oracle supervision

Train, development and the two qualification panels have different cue identities. Only training examples supply optimizer losses. The first four development context groups monitor convergence and support supervised diagnostic geometry. The remaining development groups select the architecture. Qualification uses a different pair of panels. The fitter cannot load a qualification book.

The offline teacher geometry uses the first eight training groups for immediate crossed facts, with two reciprocal assignments and two query positions in each group. Its separately labeled development diagnostics use the first four monitor groups. Each seed’s training bank of teacher targets contains only norm-compliant displacements that attained a strictly positive measured native margin. The fitter also checks the true target again using the cached current-query residual and actual head. An infeasible or unverified oracle case supplies no displacement target. Each optimization step rotates through up to four existing certified training cases per seed. All three trainable arms compute the same number of auxiliary read vectors. Only D differentiates their squared displacement errors. These auxiliary reads use zero extra native head calls. D is eligible for selection only if both seeds actually receive certified supervision.

## Native objective

Each update uses two synthetic context groups, both assignments and every queried key. A repeating 14-cell cycle covers one and two original facts, immediate retrieval and 2, 8 and 32 unrelated or competing writes. Examples are reshuffled across epochs within each seed. Training compares identical own/donor/current query inputs across arms. For a correct-bank native target margin (m_i), the strongest rival is the largest competing logit anywhere in the vocabulary. The word IDs in supervision select rows only in the objective and offline verification.

| Term | Weight | Computation |
|---|---:|---|
| Native cross-entropy | 1 | Mean negative target log probability at Qwen’s actual frozen normalized head. |
| Individual full-vocabulary hinge | 0.8 | Mean positive part of (1-m_i). This term already existed in v2.1. |
| Weakest crossed answer | 1 | Per assignment, positive part of (1-\min(m_0,m_1)), then mean over assignments. Single-fact batches contribute zero. |
| Actual donor contrast | 0.4 | Unit hinge on the difference in true-minus-foil logit gaps between the correct bank and its reciprocal donor on the same query. Gradients traverse both outputs. |
| Intact teacher | 0.15 | KL from frozen native full context with the original facts to the interface output. Later interferers are excluded from this training target. |
| Carried language | 0.5 | KL from ordinary native predictions plus any positive excess target NLL on unrelated next-token prompts paired with carried states. |
| Retention | 0.2 | Positive decline in the true-minus-foil logit gap relative to the current reader’s detached prediction on the immediate bank. |
| Intervention size | 0.01 | Mean squared displacement from the reset residual divided by squared residual norm, floored at (10^{-8}) in the denominator. |
| Oracle imitation, D | 0.5 | Squared vector error from the validated oracle displacement divided by squared query residual norm. |

The language and retrieval logits traverse the complete frozen vocabulary head. Each arm’s optimizer updates only its new reader, using AdamW at learning rate .0015, weight decay .0001 and gradient norm limit 1. A shared batched head call includes the same number of vectors for B, C and D within each seed. Different numbers of trainable parameters and auxiliary operations can produce different compute costs. The historical writer has no trainable weights in this campaign. The per-step log records targets, donor mapping, winners, global rivals, ranks, margins, native CE and the realized weighted terms.

## Feature verification

Training memoizes frozen current-chunk features and intact teacher distributions offline. Each newly inserted batch is recomputed directly in identical batch layout and compared elementwise with exact equality. Within every optimizer batch each shared pre-read is also compared against a direct forward of the historical frozen reader on the actual state. The zero-input read must reproduce the original query residual exactly for every arm. The public receipts record counts and digests. These checks specify equality for the same runtime and batch layout. They do not establish hardware-independent bitwise identity. Each measured deployment receives one current chunk, the current query, and its own numerical state. [Training implementation](fit22.py)

## Stopping and selection

The fit stage including the offline geometry and data preparation has a 12,600-second ceiling. Geometry receives at most 2,400 seconds. The last 2,400 seconds are reserved for matched selection and final writing. Each common optimizer checkpoint occurs at 0, 96, 192, 288 and 384 additional updates. The 384 ceiling is greater than three times the v2.1 112-step cap. Monitoring scores immediate single and crossed items and crossed 8-competing requests. An early stop requires at least 192 updates and two consecutive checkpoint intervals in which **every** model and seed changes by at most .04 absolute unrestricted accuracy and .025 nats mean NLL in each monitor condition. For each crossed condition the change in same-assignment joint accuracy must also be at most .04. On early budget exhaustion before the next common checkpoint, restore the latest completed nonzero common checkpoint. Any tier below 192 is labeled budget characterization. With no completed matched tier the qualification is blocked.

The final choice is common across seeds. The scoring program evaluates each arm on both immediate fact counts and on crossed recall after 8 and 32 unrelated or competing writes. It measures 32 authored development language prompts with carried and zero states. Each reciprocal pair shares identical cues, queries and histories across arms. A's frozen forward supplies the common inherited initialization of all three newly fitted readers, whose newly added intervention starts at zero. Step-zero monitor predictions check this equality on the real development panel. A is evaluated again on all selection contexts.

Choose by the following keys in order.

1. Eligible arms, including valid teacher coverage for D.
2. Both seeds pass carried and fresh ordinary language limits.
3. Both seeds meet the applicable 80% immediate, 65% delayed, positive paired bank-gain, positive interaction, 80% joint binding and relative retention criteria.
4. Highest minimum joint crossed accuracy over scored cells and seeds.
5. Highest minimum unrestricted accuracy over all scored cells and seeds.
6. Highest mean unrestricted accuracy, lowest mean native NLL, then A, B, C, D.

A failing development performance gate remains visible. A fully matched eligible tier can still be qualified once under the unchanged held-out gates. Freeze the chosen pair and both digests before either qualification panel opens. The logs preserve complete optimizer and validation inputs to the public independent numerical replay to the extent documented in the result package.
