# Matched native training and development selection

All eight combinations of four writers and two readouts continue from the published v2.0 additive-gated checkpoints for seeds 201 and 202. The fitter verifies the hash and seed of both sources, creates separate parameter copies, and updates only the shared associative interface. The original Qwen parameters, normalization, vocabulary head and historical checkpoints remain frozen. Width-62 arms inherit the same first 62 address coordinates. The correction starts at zero. Its first inference with a given writer matches that writer’s original readout. Only the writer’s numerical state passes from one chunk to the next during deployment. [Factory and transfer](memory21.py) · [Original freeze](../associative-v2/results/freeze.json)

| Writer | Base key width | Carried state at width 2,048 | Readouts |
| --- | ---: | ---: | --- |
| Additive with original global cap | 64 | 524,288 bytes | Original and corrected |
| Additive with original global cap | 62 | 507,904 bytes | Original and corrected |
| Selective replacement with local normalization | 62 | 507,904 bytes | Original and corrected |
| Recursive weighted ridge | 62 | 523,280 bytes | Original and corrected |

All writers are subject to the same 524,288-byte ceiling. The design measures their actual persistent bytes. Additive-62 controls for the address dimension of both repaired writers. The ridge covariance matrix uses an additional 15,376 bytes relative to the other width-62 arms. Padding those alternatives would spend bytes without storing information. Native evaluations report the actual wall cost because a covariance update and an additive outer product need different arithmetic.

## Optimizer and training examples

Every configuration receives the same scheduled updates, examples, native targets and loss coefficients within each seed. AdamW uses learning rate 0.0015, weight decay 0.0001 and gradient L2 clipping at 1. Two independently shuffled context groups per step each supply reciprocal assignments. When the task contains two facts, each of the two queries is asked under both assignments. The seed determines the training group permutation. Consecutive examples within an epoch visit each of the 32 training groups once. No optimizer receives development or qualification labels.

The task sequence repeats a fixed cycle of 14 cells. Visit delays 0, 2, 8 and 32 in that order. At zero delay train single then crossed. At each positive delay, train single then crossed with only unrelated chunks, then single and crossed with only competing chunks. Every training input begins with ordinary tokens. The teacher receives the correct facts followed by the question. This clean intact-context teacher supplies the training distribution, including for student rows containing additional distractors. The teacher’s logits, targets, candidates and rival IDs are unavailable at deployment.

The native loss uses full-vocabulary logits. For recipient target $y$, let $h=z_y-\max_{j\ne y}z_j$. For its fixed foil $f$, let $u=z_y-z_f$. The own and donor forwards consume separately computed states from opposite assignments. Their deterministic query token sequence is identical. The program reuses each actual counterpart’s native forward when evaluating its logits at the recipient’s target and foil. Tests check the donor row index, reciprocal targets and native gradients. Immutable current-chunk encodings and intact training distributions can be shared between arms offline. Two arms at a time share the same frozen native-head matrix multiplication. The sum of their independent losses gives each optimizer its own gradient without dividing it by the number of arms.

| Minimized loss term | Weight | Definition |
| --- | ---: | --- |
| Native target CE | 1 | Negative log probability of the true token from the full native vocabulary. |
| Native full margin | 0.8 | Mean positive part of $1-h$, with the strongest non-target token from the entire vocabulary. |
| Actual donor contrast | 0.4 | Mean positive part of $1-u_{own}+u_{donor}$ on the same recipient question. |
| Teacher KL | 0.15 | KL from the clean intact native teacher to own-bank native output. |
| Language | 0.5 | Untouched-to-carried KL plus positive excess target NLL on two ordinary training prompts. |
| Crossed binding | 0.25 | Mean positive part of one minus the four-cell interaction on each two-fact group. |
| Key overlap | 0.05 | Mean squared address cosine between the distinct original fact writes. |
| Collateral interference | 0.10 | Mean coordinate-wise squared change of earlier fact reads under each later write. |
| Retention | 0.2 | Mean positive decrease in the target-over-foil margin from the detached immediate prediction on that query to the delayed own-bank prediction. |

Every optimizer receipt carries the actual per-observation target log-softmax used to form CE, target/foil logits for own and actual donor, rank, unrestricted winner, strongest rival and full margin. A separate scalar log partition permits checking alternate floating-point CE reconstruction. For additive writers, each receipt records the mean across batch lanes of each original fact’s subsequent cap-factor product in presentation order, and its write weight multiplied by the commit and subsequent cap factors. It records mean absolute subsequent distractor–fact address overlaps, cap frequency and local scale. Post-fit analysis can compare read margin and storage effects. Each decomposition describes these measured writes and learned interfaces. [Training implementation](fit21.py)

## Fixed monitoring and stop

The first four development groups exclusively monitor progress at extra steps 0, 32, 64, 80, 96 and 112. Monitor immediate single, immediate crossed and crossed after eight competing writes. Step zero measures each transferred configuration before any new optimizer update. At or after step 80, stop early only if **every configuration and both seeds** changed by at most 0.04 absolute unrestricted accuracy and 0.025 nats of mean native CE in **each** of these three cells over **both** previous checkpoint intervals. The hard ceiling is 112 extra steps. Reaching it without stabilizing leaves convergence unestablished.

Development has a 9,000-second ceiling. The fitter reserves its final 1,800 seconds for matched validation and comparison. It records a common checkpoint for all 16 fits at every registered positive step. If training reaches the reserve partway through a block, report those additional attempted updates and restore all arms to the latest complete common checkpoint. A comparison below 80 added steps is budget-limited characterization. If no positive common checkpoint or no completed final validation and required comparator measurements exist by the deadline, training is recorded as blocked. The numerical receipts preserve completed work.

## Validation and choice

The remaining eight development groups determine selection. They are disjoint from convergence monitoring. All 16 checkpoint fits receive identical immediate single and crossed tasks and crossed recall at delays 8 and 32 with both unrelated and competing writes. All 32 development English prompts receive zero and carried states. This validation has a smaller task set and different context groups from the sealed qualification. Its statistics cannot establish the held-out endpoint.

Rank the eight configurations once, applying the following criteria in order across both seeds.

1. Both seeds meet the 0.25-nat upper 95% language noninferiority limit in each language arm.
2. Both seeds meet all tested native criteria. Immediate unrestricted accuracy is at least 80%, delayed accuracy at least 65%, and each correct-minus-swapped and correct-minus-zero unrestricted difference has positive lower 95% bound. For crossed tasks the signed interaction has positive lower bound and at least 80% of the paired queries have both answers correct within an assignment. For each delay, the lower bound of paired delayed unrestricted accuracy minus 0.8 times immediate crossed accuracy is at least zero with a numerical tolerance of $10^{-12}$.
3. Maximize the minimum unrestricted accuracy across both seeds and the six cells, then maximize their mean unrestricted accuracy. Next minimize their mean full-vocabulary CE. Remaining ties follow the writer and readout order in the table, original readout first.

The chosen pair receives an immutable choice receipt before its comparators run. On the same validation contexts/conditions, measure the original v2.0 initializer, frozen v2.0 trained interface, chosen architecture instantiated from the fresh v2.0 initializer, and chosen architecture transferred from the trained v2.0 checkpoint with zero additional updates. The final learned arm’s measurements already exist for every identical condition. These controls distinguish extra training from architecture and inherited weights. The comparison cannot change the choice. The complete selection receipt freezes both chosen checkpoint hashes for sealed evaluation.

Each seed has a paired factorial table reporting corrected minus original readout within each writer and each alternative writer minus additive-62 within each readout. Every contrast pairs identical groups and reports unrestricted accuracy, NLL, and full-vocabulary margin with pointwise group-bootstrap intervals. Multiple contrasts share examples. The table supports conditional contrasts on these contexts. It cannot establish superiority on independent held-out identities. [Native evaluation and uncertainty](qualification21.py) · [Model-free tests](test_fit21.py)
