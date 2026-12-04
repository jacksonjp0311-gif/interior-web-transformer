# v3.3.0 · Representation alignment and preservation

**HOLD at Stage 1.** The fitted reader moved the reset representation closer to a successful intact reference. That improvement cost 880 exact sequences against the raw direction at matched intervention magnitude. Forced interference decreased against raw, yet still failed in every panel and seed. No reader met the joint objective.

[Public freeze](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/e6ca0c715634d21a5b65001ca98ab57f1d37e1c3) · [Protocol](PREREGISTRATION.md) · [Derivation](MATH.md) · [Gate ledger](QUALIFICATION.md) · [Raw records](results/seal/) · [Replay](REPLAY.md)

## Historical controls

[Independent archive recount](results/historical.json) recovered 1,629/1,632 on the original v2.6 system and zero disagreements in the 1,824 v3.1 historical replay traces including missing targets. On the v3.2 books the common-stack B_gate, v3.0 and contrast scored 1,632, 1,050 and 1,477 exact out of 1,632. These are archived observations. Fresh native development forwards reproduced every historical answer and abstention for all three readers on 48 questions per seed. The new primary panels use the common stack and a [wider lexical pool](DATA.md). Only comparisons on identical questions isolate a reader change.

## Development references

Each format uses the same 48 marked reversal questions per split. Frozen Qwen saw all three chronological records without the bank. Eligibility required the complete greedy answer prefix. Only the canonical format guaranteed an extra emission for the delimiter. One set of intact outputs serves both seeds.

| Split and rendering | First token | Full prefix | Groups represented | Prefix then newline |
|---|---:|---:|---:|---:|
| Train, literal | 16 | 12 | 9 | 0 |
| Train, canonical | 31 | 21 | 11 | 21 |
| Development, literal | 18 | 13 | 8 | 0 |
| Development, canonical | 37 | 27 | 12 | 27 |

The canonical training subset qualified. Only those 21 first-position residuals supplied fit targets. A three-parameter ridge fit predicted the unit intact residual from reset, numerical bank and preconditioned bank directions. The shuffled control rotated intact references across contexts. No reference, target or historical context entered reset generation. [Training receipts](results/seal/intact.train.canonical.json) and [development continuations](results/seal/intact.dev.canonical.json) include failures.

### Held-out squared error

Equal weight per eligible context. Columns identify format and frozen seed. The prediction is unconstrained in length. Actual head inputs and references are normalized for directional comparison. A fitted prediction can reduce squared error simply by shortening its vector.

| Representation | Canonical 201 | Canonical 202 | Literal 201 | Literal 202 |
|---|---:|---:|---:|---:|
| Reset | .70445 | .70445 | .62613 | .62613 |
| Bank | 1.70630 | 1.70703 | 1.71772 | 1.71625 |
| Preconditioned bank | 1.70484 | 1.70611 | 1.68082 | 1.67867 |
| Linear prediction | .55901 | .55895 | .50946 | .50911 |
| Shuffled prediction | .56554 | .56529 | .51646 | .51613 |
| B_gate head input | 1.13748 | .98219 | 1.10669 | .93222 |
| v3.0 head input | .68148 | .68156 | .60632 | .60618 |
| Contrast head input | .69366 | .69389 | .61711 | .61710 |
| Matched raw head input | .68230 | .68248 | .60646 | .60627 |
| Tangent head input | .67637 | .67648 | .60247 | .60221 |
| Shuffled tangent head input | .67624 | .67630 | .60431 | .60408 |

On canonical development examples the fitted prediction beat the shuffle by 0.00653 [0.00325, 0.00962] and 0.00634 [0.00308, 0.00947]. For realized head inputs the tangent-minus-shuffled error intervals spanned zero on canonical prompts. The tangent-minus-raw errors were −0.00593 [−0.00692, −0.00506] and −0.00599 [−0.00708, −0.00502]. These paired 95% intervals condition on the intact model succeeding. They do not describe inference on the failed reference cases.

The empirical [conditional decomposition](MATH.md) instead weights rows equally. In canonical development, the reset hash had 20 cells for 27 eligible rows, seven repeated. Of 0.68931 reset error, 0.01594 was within cells and 0.67336 was squared distance to sample means. Adding numerical features made all 27 cells unique. The corresponding within-cell estimate is then zero for any map. It gives no population estimate of irreducible uncertainty. Literal references had nine reset cells and 13 distinct combined cells. See [geometry, coefficients and intervals](results/seal/primary.json) and sufficient statistics for [201](results/seal/development.201.json) and [202](results/seal/development.202.json).

### Reader selection

The [selection record](results/seal/selection.json) uses all 48 development answers and 16 prose prompts per seed. Tangent recovered 45/48 on each seed. The difference direction recovered 0/48 on each. Both failed development preservation. Shuffled tangent recovered 4 and 3, raw 48 and 48, B_gate 48 and 48, v3.0 39 and 39, and contrast 47 and 47. The registered rule selected tangent before either fresh panel. The shuffled difference control also produced zero exact sequences despite low prose loss. No control could replace the selected policy.

## Fresh reset generation

Each count pools repeated measurements for description. There are **24 independent primary contexts**, 12 per panel. Each appears under reciprocal assignments, multiple tasks and both seeds. Both seeds share examples. All tokens are unrestricted greedy choices from the 248,320-way frozen head. The reset probe showed zero maximum logit discrepancy after different histories.

| Reader | Exact /1,632 | Latest /672 | Unchanged /960 | 32 competitors /192 | Ordered /328 | Forced mean range, nats |
|---|---:|---:|---:|---:|---:|---:|
| B_gate | 1,632 | 672 | 960 | 192 | 322 | 66.113–76.455 |
| v3.0 | 1,030 | 374 | 656 | 71 | 115 | 0.819–3.016 |
| v3.2 contrast | 1,560 | 629 | 931 | 179 | 298 | 3.325–5.183 |
| Matched raw | 1,630 | 670 | 960 | 192 | 317 | 1.563–4.210 |
| Shuffled tangent | 140 | 29 | 111 | 14 | 15 | 0.307–1.560 |
| Selected tangent | 750 | 266 | 484 | 90 | 161 | 0.894–3.101 |

All six arms had zero primary swapped, empty, disabled or reset hits. The selected arm was inactive on all 192 absent/deleted requests. All 48 invalid replacements were rejected. Ambiguous, irrelevant and wrong-relation probes each had 48/48 inactive. Correct recall after repair was 21/48 and unrelated recall 26/48. Revision, capacity, ordered accuracy, repair and forced preservation failed in all four strata. Delay32 also failed the absolute floor in every stratum. The paired retention lower bound failed on both seed-202 strata. No pooled count overrides [task and stratum gates](QUALIFICATION.md).

### Matched consequences of changing direction

| Stratum | Tangent /408 | Tangent − raw exact fraction [95%] | Tangent forced nats [95%] | Tangent − raw forced nats [95%] |
|---|---:|---:|---:|---:|
| A/201 | 202 | −.505 [−.627, −.385] | 3.101 [1.296, 5.129] | −1.109 [−1.569, −.645] |
| A/202 | 191 | −.532 [−.650, −.407] | 2.988 [1.227, 4.981] | −1.115 [−1.576, −.647] |
| B/201 | 184 | −.547 [−.696, −.385] | .933 [.374, 1.568] | −.676 [−1.135, −.251] |
| B/202 | 173 | −.574 [−.706, −.434] | .894 [.369, 1.480] | −.668 [−1.124, −.244] |

Recall intervals resample 12 context averages per stratum. Prose intervals resample 32 prompts conditional on the donor schedule. Both use 10,000 paired draws, pointwise without familywise correction. The tangent reader improved recall relative to its shuffle but caused more forced loss. It reduced forced loss relative to raw and contrast at the expense of recall. The [joint improvement criterion](results/contrasts.json) failed against all five controls.

**Earliest observed failure.** At the first wrong token of each of 882 failed primary sequences, the read was active and the raw bank alone ranked the target first. With the same correctly generated prefix and equal displacement norm, the raw-direction intervention produced the target on all 882 occasions. The first errors numbered 236, 412, 173 and 61 at positions one through four. No first error reached the 0.30 cap. Raw recovered 880 whole sequences and missed two later. This [post hoc trace](contrast33.py) compared 3,182 shared correct prefixes and stopped comparing each pair at the first mistake. It isolates an effect of the direction policy at native expression. It cannot distinguish which geometric feature of that policy caused the loss or establish universal bank reliability.

Exact tangent counts fell from 387 to 193, 94 and 76 out of 408 at lengths one through four. On nested singleton loads of 1, 2, 4, 8, 16, 32, 48 and 61 slots they were 8/8, 16/16, 27/32, 56/64, 111/128, 207/256, 309/384 and 385/488. At full singleton occupancy the bank argmax itself missed one target. Ordered loads at 8, 32 and 61 slots recovered 12/24, 48/104 and 101/200. All 328 lengths were right, including all 200 at full occupancy. The inherited signed channel disagreed with structural stopping on ten full singleton and six full ordered observations. The hard four-token cap limits what perfect lengths demonstrate. Nested loads share one pool per panel.

### Ordinary language and decision

All readers showed exact fresh and carried next-token loss parity, with zero automatic routes. These are 64 distinct prose prompts repeated across seeds. Each arm had 128 genuine forced applications. The selected reader transplanted the actual recall displacement, changing the unassisted winner 91 times. The 0.25-nat criterion applies to the upper confidence limit for mean excess loss. It failed even in the least affected stratum. These empirical observations do not test the stronger all-token guarantee of the [v3.2 mixture reference](../influence-v3-2/FRONTIER.md).

**Stop for human review.** The preservation problem remains even for the high-recall raw control. A future approved study could test whether a direction objective grounded in native vocabulary margins and unrelated-prompt distortion predicts the tradeoff better than first-position Euclidean alignment. It would need independent development and new sealed examples, with forced exposure unchanged. No additional tuning, sentence testing, practical qualification or second-backbone run followed this failure.
