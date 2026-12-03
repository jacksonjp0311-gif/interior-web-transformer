# v2.4 candidate freeze

**B_gate** was nominated for both seeds at the fixed step. Development memory **PASS**, language **PASS**. A completed selection permits one sealed comparison under the [registration](PREREGISTRATION.md). These observations do not decide qualification.

## Registered selection

The table follows the fixed simplicity order. The final column shows the first filter that removed each arm. The rule assigns no total performance ranking to eliminated arms. Memory and language require both seeds. Joint is the lowest crossed-assignment success rate. Minimum and mean accuracy use unrestricted individual predictions across all six cells and both seeds. NLL is in nats.

| Arm | Language | Memory | Worst joint | Min accuracy | Mean accuracy | Mean NLL | Decision |
|---|---|---|---|---|---|---|---|
| A | PASS | FAIL | 18.75% | 31.25% | 39.19% | 3.9082 | Memory |
| B_direct | FAIL | PASS | 100.00% | 100.00% | 100.00% | 0.0000 | Language |
| B_gate | PASS | PASS | 100.00% | 100.00% | 100.00% | 0.0000 | Nominated |
| C_direct | FAIL | PASS | 100.00% | 100.00% | 100.00% | 0.0000 | Language |
| C_gate | PASS | PASS | 100.00% | 100.00% | 100.00% | 0.0000 | Simplicity |

At each step retain the best available language status, then memory status. Among survivors keep arms within 1/32 of the best worst joint, then within 1/48 of the best mean accuracy. Choose the first remaining arm in the order above. This is a common choice for seeds 201 and 202. NLL does not break ties. [Full rule](DEVELOPMENT.md) · [Measurements](DEVELOPMENT_RESULTS.md) · [Validation](results/fit/validation.json)

## Checkpoint identities

Fit protocol commit `0593aa7a391bc4830c967b1071ad97f629bce3d6`. [Frozen receipt](results/freeze.json) · [Selection](results/fit/selection.json) · [Independent fit recount](results/fit_recount.json) · [Inherited D](../expression-v2-2/results/freeze.json)

| Arm and seed | Nominated | Local checkpoint SHA-256 |
|---|---|---|
| A.201 | no | `78d6053e2be06b17bed43f1e05a18a444a4cc1fb67025c9dfdc289a2365e34bc` |
| A.202 | no | `0ffcbcf8a6af6a0446bdd01173e4e3e02d1f074eb454524d50479fc2d8ed653b` |
| B_direct.201 | no | `9a1b79c9d4c49736dd32a7a8a129262ca30b61dd2529fa44e390967b06471965` |
| B_direct.202 | no | `0bd27a88883f3bc7117bdf8e645a9cf98e81308360712df49808c8aeb7887edd` |
| B_gate.201 | yes | `efc1599c0ad6e023547aebbfc2d8653c8a80d46ca90f20777fbfd047a543ef8c` |
| B_gate.202 | yes | `cfba068f9bbfea4199edb3f026578de843542eb7ab08ce0e44b5bb9b4f0b32bc` |
| C_direct.201 | no | `d2d34fb1e9a46564a6e7ae10b69013ddf0e4bca3ef8a0e6b31e8f2cd4f570cb6` |
| C_direct.202 | no | `2942efb1fa0d22d98c5f55ce2a8f09e12e93e3dc36001d21ad5bf56fcef55d3c` |
| C_gate.201 | no | `ed4a2b5fe2491b30175568a15d630bed996d4ca1b81a18ec898ca8bdfe3db531` |
| C_gate.202 | no | `c102edafbd1730201605ad487d64c0175727d53bb534b19c2cdfd8fc0d45ccff` |

The table records identities of local tensors. The public evidence contains numeric receipts and hashes only. The freeze binds the selection and reset receipts. Sealed scoring must load these exact checkpoints without further updates.
