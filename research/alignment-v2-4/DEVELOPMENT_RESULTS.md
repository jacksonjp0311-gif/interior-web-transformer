# v2.4 development results

**B_gate** was selected across both seeds. Development gates **PASS**. These are post-selection results on synthetic label recall. They cannot establish performance on the sealed panels. [All candidates and frozen hashes](SELECTION.md)

## Scope

The two-scalar B and C gates used 64 training twin groups. A kept v2.2 D unchanged. Direct blends used no trainable parameters. Of 32 independent development groups, 16 were monitored at steps 0 and 112 and 16 were used once for selection. Each selection cell has 32 one-fact or 64 crossed predictions per seed and arm, from 16 paired groups. Joint accuracy counts both keys correct per assignment. Each seed and arm also used the same 32 separate development language prompts under zero and carried state.

Across all arms the [independent replay](results/fit_recount.json) covers 448 gate updates, 2,688 training decisions, 6,720 development recall rows and 640 language rows. Repeated conditions and seeds reuse groups. All intervals below are pointwise paired 95% bootstrap intervals, with 10,000 resamples of groups or prompts. They omit selection uncertainty. [Panels](panels/sha256.json) · [Predictions](results/fit/development.jsonl.gz)

## Optimization

Means below weight updates equally. First and last cover 14 updates each, one full schedule each, on changing training examples. The four raw term means cover all 112 updates. Total = CE + weakest crossed hinge + 0.4 × donor hinge + 0.5 × preservation. The last column shows mean unrestricted accuracy over three monitoring conditions at steps 0 and 112.

| Gate | First total | Last total | CE | Joint | Donor | Preservation | Monitor |
|---|---|---|---|---|---|---|---|
| B_gate.201 | 3.4116 | 0.0007 | 0.0000 | 0.0000 | 0.0000 | 1.1201 | 100.00% → 100.00% |
| B_gate.202 | 5.3030 | 0.0082 | 0.0000 | 0.0000 | 0.0000 | 1.7761 | 100.00% → 100.00% |
| C_gate.201 | 3.3744 | 0.0012 | 0.0000 | 0.0000 | 0.0000 | 1.0168 | 100.00% → 100.00% |
| C_gate.202 | 4.3206 | 0.0114 | 0.0000 | 0.0000 | 0.0000 | 1.4973 | 100.00% → 100.00% |

[Training receipts](results/fit/training.jsonl.gz) · [Monitor](results/fit/milestones.jsonl) · [Optimizer](results/fit/optimizer_protocol.json) · [Loss definition](DEVELOPMENT.md)

## Development gates

Counts show passing conditions. Binding includes both joint accuracy and crossed interaction. Dependence requires positive lower bounds against both swapped and zero state. Retention compares delayed recall with 80% of its paired immediate value. Language shows upper 95% limits on excess NLL in nats versus disabled Qwen. Both must be at most 0.25. [Exact thresholds](PREREGISTRATION.md)

| Arm.seed | Accuracy /6 | Binding /5 | Dependence /6 | Retention /4 | Memory | Zero upper | Carried upper | Language |
|---|---|---|---|---|---|---|---|---|
| A.201 | 0 | 0 | 6 | 4 | FAIL | 0.0000 | 0.0256 | PASS |
| A.202 | 0 | 0 | 6 | 3 | FAIL | 0.0000 | 0.0671 | PASS |
| B_direct.201 | 6 | 5 | 6 | 4 | PASS | 0.0000 | 13.2303 | FAIL |
| B_direct.202 | 6 | 5 | 6 | 4 | PASS | 0.0000 | 26.3752 | FAIL |
| B_gate.201 | 6 | 5 | 6 | 4 | PASS | 0.0000 | 0.0001 | PASS |
| B_gate.202 | 6 | 5 | 6 | 4 | PASS | 0.0000 | -0.0003 | PASS |
| C_direct.201 | 6 | 5 | 6 | 4 | PASS | 0.0000 | 11.3589 | FAIL |
| C_direct.202 | 6 | 5 | 6 | 4 | PASS | 0.0000 | 23.5648 | FAIL |
| C_gate.201 | 6 | 5 | 6 | 4 | PASS | 0.0000 | 0.0002 | PASS |
| C_gate.202 | 6 | 5 | 6 | 4 | PASS | 0.0000 | -0.0001 | PASS |

## Nominated arm · B_gate

Cells give fact count, number of intervening updates and noise type. Native uses the full vocabulary. The 32-way choice uses the candidate set only for scoring. The two state comparisons, D and retention show lower 95% bounds. The final column lists every failed memory criterion.

| Cell | Seed | Native | 32-way | NLL | Joint | vs swap | vs zero | D | Retention | Failures |
|---|---|---|---|---|---|---|---|---|---|---|
| 1/0/immediate | 201 | 100.00% | 100.00% | 0.000 | — | +1.000 | +1.000 | — | — | PASS |
| 1/0/immediate | 202 | 100.00% | 100.00% | 0.000 | — | +1.000 | +1.000 | — | — | PASS |
| 2/0/immediate | 201 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +68.736 | — | PASS |
| 2/0/immediate | 202 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +61.307 | — | PASS |
| 2/8/competing | 201 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +67.243 | +0.200 | PASS |
| 2/8/competing | 202 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +64.432 | +0.200 | PASS |
| 2/8/unrelated | 201 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +66.989 | +0.200 | PASS |
| 2/8/unrelated | 202 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +64.596 | +0.200 | PASS |
| 2/32/competing | 201 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +65.849 | +0.200 | PASS |
| 2/32/competing | 202 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +63.596 | +0.200 | PASS |
| 2/32/unrelated | 201 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +65.804 | +0.200 | PASS |
| 2/32/unrelated | 202 | 100.00% | 100.00% | 0.000 | 100.00% | +1.000 | +1.000 | +63.875 | +0.200 | PASS |

## Paired comparisons

Descriptive contrasts average the six conditions within each of the 16 groups before resampling. Each seed is separate. Positive accuracy and margin favor the left arm. Negative NLL favors it. These comparisons were not selection filters. A comparisons change both value construction and expression. Within B or C the two blends share stored values.

| Contrast | Seed | Accuracy, pp | Native margin, logits | NLL, nats |
|---|---|---|---|---|
| B_direct − A | 201 | +57.292 [+40.625, +73.958] | +24.857 [+21.318, +28.303] | -3.898 [-4.640, -3.110] |
| B_direct − A | 202 | +64.323 [+46.615, +80.990] | +25.438 [+21.740, +29.041] | -3.919 [-4.724, -3.079] |
| B_gate − A | 201 | +57.292 [+40.625, +73.958] | +22.133 [+19.097, +25.119] | -3.898 [-4.640, -3.110] |
| B_gate − A | 202 | +64.323 [+46.615, +80.990] | +20.215 [+17.486, +22.893] | -3.919 [-4.724, -3.079] |
| C_direct − A | 201 | +57.292 [+40.625, +73.958] | +36.427 [+33.587, +39.263] | -3.898 [-4.640, -3.110] |
| C_direct − A | 202 | +64.323 [+46.615, +80.990] | +37.042 [+34.032, +40.082] | -3.919 [-4.724, -3.079] |
| C_gate − A | 201 | +57.292 [+40.625, +73.958] | +32.827 [+30.323, +35.338] | -3.898 [-4.640, -3.110] |
| C_gate − A | 202 | +64.323 [+46.615, +80.990] | +29.244 [+26.943, +31.555] | -3.919 [-4.724, -3.079] |
| B_gate − B_direct | 201 | +0.000 [+0.000, +0.000] | -2.724 [-3.401, -2.095] | +0.000 [-0.000, +0.000] |
| B_gate − B_direct | 202 | +0.000 [+0.000, +0.000] | -5.223 [-6.276, -4.152] | +0.000 [+0.000, +0.000] |
| C_gate − C_direct | 201 | +0.000 [+0.000, +0.000] | -3.600 [-4.141, -3.127] | +0.000 [+0.000, +0.000] |
| C_gate − C_direct | 202 | +0.000 [+0.000, +0.000] | -7.798 [-8.658, -7.010] | +0.000 [+0.000, +0.000] |
| C_direct − B_direct | 201 | +0.000 [+0.000, +0.000] | +11.570 [+9.995, +12.962] | -0.000 [-0.000, +0.000] |
| C_direct − B_direct | 202 | +0.000 [+0.000, +0.000] | +11.604 [+10.104, +12.911] | -0.000 [-0.000, +0.000] |

## Fit resources and evidence

The guarded fit used 1,508.5 of 10,800 wall seconds, 7,630.2 CPU seconds, 8 logical CPUs and 21.136 GiB peak working set. Campaign output before the closing receipt was 41.24 MiB. The shared geometry used 4,070,461,440 bytes, 0.81 seconds of setup and 489.04 seconds of encoding within that run. The persistent ridge state stayed at 523,280 bytes per stream. Offline caches and shared head memory are separate from that state.

The inherited reset test passed. The fit recount reconstructs losses, updates from recorded gradients, paired cells and the decision. It relies on the archived native forward quantities, ordinary KL and gradients. It does not rerun Qwen. [Guard](results/fit/resource.json) · [Runtime](results/fit/runtime_resource.json) · [STORE](results/fit/store_resource.json) · [Environment](results/fit/environment.json) · [Reset](results/fit/reset.json) · [Replay code](verify_fit24.py)
