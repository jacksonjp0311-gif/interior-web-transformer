# Development geometry and native validation

The supervised geometry pass recorded **complete** in 318.7 seconds. It measured 32 development queries on the monitoring groups and produced 52 validated displacement teachers from 64 separate training queries. Both seeds shared each split’s contexts. The per-question oracle sees the desired answer. Its success measures attainable native outputs within the tested family of residual interventions.

## Native rank-one witnesses on monitoring contexts

Each fraction counts targets with a strict native winner. A gain witness must also pass the independent full-head projection check. The signed-ray column includes the original nonnegative ray. The two-dimensional span adds a negative query-background direction, and the four-dimensional span adds the two fixed learned v2.1 read directions. The two upstream controls substitute the known true encoded value and source feature into the inherited read at the actual retrieved norm.

| Seed | Inherited native | Nonnegative gain | Signed gain | Gain plus background | Four directions | True encoded value | True source anchor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 201 | 4/16 | 7/16 | 7/16 | 8/16 | 11/16 | 4/16 | 6/16 |
| 202 | 8/16 | 10/16 | 10/16 | 10/16 | 13/16 | 8/16 | 7/16 |

Different interventions can favor different open-vocabulary rivals. Geometry-optimal coefficients are target-specific. The following counts require both answers in the *same* assignment. The same numerical bank was used for its two queries; the two oracle solutions may use different privileged coefficients.

| Seed | Inherited joint | Gain joint | Background-span joint | Full-span joint |
|---|---:|---:|---:|---:|
| 201 | 0/8 | 1/8 | 2/8 | 3/8 |
| 202 | 1/8 | 2/8 | 2/8 | 5/8 |

## Failure localization

| Seed | Inherited misses | Gain rescues among misses | Signed ray fails, background succeeds | Background fails, four directions succeed | Full span with a nonpositive numerical upper bound below −1e−5 | Full span unresolved |
|---|---:|---:|---:|---:|---:|---:|
| 201 | 12 | 3 | 1 | 3 | 0 | 5 |
| 202 | 8 | 2 | 0 | 3 | 0 | 3 |

A failed finite-budget witness and a certified infeasible intersection have different evidentiary force. A near-zero upper bound can correspond to numerical cancellation to an almost-zero residual. Every strictly feasible ray in fixed fp64 coordinates and every actual fp32 witness is retained independently. The conditional differences in this table describe only these monitoring contexts.

## Numerical checks

| Quantity | Result |
|---|---:|
| Complete projected vocabulary examples independently rescanned | 2 |
| Sparse numerical primal/dual records verified | 221 |
| Effective head reordered, exact winner agreement | 541/541 |
| Largest native/effective logit error | 1.549721e-05 |
| Maximum winner regret in either head ordering | 0 |
| Largest cached vs ordinary native reset logit error | 1.335144e-05 |
| memory_background maximum-margin bracket gap, median [min,max] | 4.3663e-07 [1.3993e-12, 1.8978e-05] |
| memory_background positive-case buffered minimum relative norm, median [min,max] | 0.56987 [0.19911, 0.98752] |
| memory_background buffered minimum norm bracket gap, median [min,max] | 1.0583e-05 [2.6695e-06, 1.9804e-05] |
| four_directions maximum-margin bracket gap, median [min,max] | 2.5579e-07 [2.1814e-12, 9.9365e-06] |
| four_directions positive-case buffered minimum relative norm, median [min,max] | 0.54365 [0.17485, 0.90329] |
| four_directions buffered minimum norm bracket gap, median [min,max] | 9.9093e-06 [1.852e-06, 1.9952e-05] |
| read_to_source_cosine, median [min,max] | 0.98033 [0.94376, 0.99558] |
| read_to_encoded_cosine, median [min,max] | 0.99851 [0.99234, 0.99996] |
| Seed 201 feasible positive ray gain infimum, median [min,max] | 0.68616 [0.21889, 1.1508] |
| Seed 201 feasible positive ray interval width, median [min,max] | 3.2878 [0.32251, 4.0078] |
| Seed 202 feasible positive ray gain infimum, median [min,max] | 0.70028 [0.25416, 3.0251] |
| Seed 202 feasible positive ray interval width, median [min,max] | 1.4749 [0.31822, 4.0573] |

### Fixed-coordinate and normalized margins

In the memory_background span for seed 201, group 3, assignment 1 and query 1, the best fixed-origin margin was 3.69228e-08, below the registered positive buffer of 1e−5. The normalized native head gave the target a margin of 1.70823e-05 logits. A nearly cancelling query background makes the normalization scale important here. The native winner is counted separately from a robust strict witness in the fixed geometric coordinates.

On the monitoring questions, 17/32 two-direction and 24/32 four-direction max-margin witnesses cleared the fixed-coordinate positive buffer. The raw labels separately record proofs of buffered infeasibility and brackets crossing the numerical boundary. Strict positive and negative ray constraints were intersected against every vocabulary competitor before native verification.

## Matched upstream substitutions

Holding the inherited read interface and retrieved norm fixed, the true fact’s encoded value or original lexical source replaces the actual read. A gained/lost pair compares the two native rank-one decisions on each actual question. A substitution can leave the hit count unchanged while changing its margins.

| Seed | Encoded value gained/lost vs inherited | Lexical source gained/lost vs inherited |
|---|---:|---:|
| 201 | 0/0 | 2/0 |
| 202 | 0/0 | 1/2 |

Among the 8 monitoring queries with no validated four-direction native witness, 8 have a numerical dual upper bound below the fixed-origin buffer of 1e−5. The largest upper bound was 1.34845e-08. This excludes a margin of that size in the tested numerical coordinates. Near zero, strict feasibility and the native fp32 outcome can be sensitive to rounding.

## Paired descriptive uncertainty

Each group contains four predictions. These pointwise percentile intervals resample whole monitoring groups within seed. For four groups the table enumerates all 256 ordered bootstrap samples. Group balance and pairing are preserved. The small number of groups and target-informed per-question oracle limit inference.

| Seed | Contrast | Paired accuracy difference, percentage points [95%] |
|---:|---|---:|
| 201 | Gain minus inherited | +18.75 [+6.25, +25.00] |
| 201 | Background span minus signed gain | +6.25 [+0.00, +18.75] |
| 201 | Four directions minus background span | +18.75 [+6.25, +25.00] |
| 201 | Four directions minus inherited | +43.75 [+25.00, +62.50] |
| 202 | Gain minus inherited | +12.50 [+0.00, +25.00] |
| 202 | Background span minus signed gain | +0.00 [+0.00, +0.00] |
| 202 | Four directions minus background span | +18.75 [+0.00, +37.50] |
| 202 | Four directions minus inherited | +31.25 [+12.50, +50.00] |

## Frozen geometry versus the trained reader

At the final common checkpoint these label-free predictions were made on the exact registered monitoring questions used by the development geometry pass. Monitoring groups influenced the shared stopping decision. They do not qualify transfer. The oracle column counts witnesses found using the target label.

| Seed | Inherited A | Calibrated B | Directional C | Distilled D | Four-direction oracle |
|---|---:|---:|---:|---:|---:|
| 201 | 4/16 | 5/16 | 7/16 | 7/16 | 11/16 |
| 202 | 8/16 | 7/16 | 8/16 | 8/16 | 13/16 |

The affine head is positively normalized at every nonzero and zero residual. A tiny perturbation near a cancelling residual can change the normalized projected margin. Promoting projected rows to fp64 does not remove rounding in the frozen native runtime. The raw rows retain discrepancies, weakly separated cases, full winner/rival IDs and every failed probe. Stronger causal conclusions about encoding require further controls.

[Native geometric receipts](results/fit/oracle_rows.jsonl) · [Runtime and solver budget](results/fit/oracle_summary.json) · [Derivation](MATH.md) · [Recount code](oracle22.py)
