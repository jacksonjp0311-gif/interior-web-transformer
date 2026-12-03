# v2.4 write-time geometry

Each observation is the first measured STORE of a distinct incoming token sequence within a split. Repeated uses of the same chunk share offline instrumentation. The same value may occur under several keys. These are descriptive counts on observed chunks. Deployment computes the direction when a chunk arrives. The solver never sees the associated question or answer label at READ.

## Direction measurements

B normalizes the observed effective output row. C searches over the unit ball against all normalized row differences. The All rows include observed distractor chunks. Primary restricts the same ledger to first and second fact positions in the unextended books. Native win means a strictly positive full-vocabulary logit lead for the isolated direction. The radius summaries include only certified rows. Logit-lead summaries include ties and losses. Triples show minimum, median and maximum.

| Split | Subset | Encoder | Chunks | Distinct values | Native wins | Certified | Radius | Logit lead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | All | B | 316 | 140 | 316 | 316 | 0.157659 / 0.283067 / 0.456731 | 9.36134 / 18.7659 / 56.8949 |
| train | All | C | 316 | 140 | 316 | 316 | 0.47647 / 0.52623 / 0.600647 | 24.806 / 34.836 / 68.5531 |
| train | Primary | B | 252 | 128 | 252 | 252 | 0.17482 / 0.289603 / 0.456731 | 9.36134 / 20.9981 / 56.8949 |
| train | Primary | C | 252 | 128 | 252 | 252 | 0.47647 / 0.528646 / 0.600647 | 24.806 / 35.6588 / 68.5531 |
| dev | All | B | 192 | 76 | 192 | 192 | 0.163596 / 0.285132 / 0.438211 | 9.56842 / 22.0718 / 52.2605 |
| dev | All | C | 192 | 76 | 192 | 192 | 0.463103 / 0.527175 / 0.589804 | 25.2563 / 35.8143 / 63.5345 |
| dev | Primary | B | 128 | 64 | 128 | 128 | 0.163596 / 0.301282 / 0.438211 | 9.56842 / 22.2956 / 52.2605 |
| dev | Primary | C | 128 | 64 | 128 | 128 | 0.463103 / 0.521121 / 0.589804 | 25.2563 / 36.038 / 63.5345 |
| A | All | B | 160 | 60 | 160 | 160 | 0.155282 / 0.277544 / 0.404886 | 11.6154 / 18.7383 / 39.7727 |
| A | All | C | 160 | 60 | 160 | 160 | 0.461466 / 0.526185 / 0.587043 | 22.1298 / 34.2841 / 54.7038 |
| A | Primary | B | 96 | 48 | 96 | 96 | 0.155282 / 0.282498 / 0.404886 | 11.6154 / 18.7021 / 39.7727 |
| A | Primary | C | 96 | 48 | 96 | 96 | 0.461466 / 0.527571 / 0.587043 | 22.1298 / 33.9997 / 54.7038 |
| B | All | B | 160 | 60 | 160 | 160 | 0.165034 / 0.245664 / 0.410898 | 11.0128 / 17.1204 / 36.6946 |
| B | All | C | 160 | 60 | 160 | 160 | 0.469918 / 0.520045 / 0.600235 | 24.0921 / 32.3118 / 52.4014 |
| B | Primary | B | 96 | 48 | 96 | 96 | 0.185192 / 0.260355 / 0.410898 | 11.0128 / 17.5459 / 35.5608 |
| B | Primary | C | 96 | 48 | 96 | 96 | 0.469918 / 0.519362 / 0.600235 | 24.0921 / 32.3458 / 52.4014 |

## Matched primary directions

The radius change uses C minus B on the same primary chunks with two positive, verified radii. Counts beyond ±0.0001 use the solver gap tolerance as a descriptive scale. The final columns preserve changes in certification status separately.

| Split | Chunks | Both certified | Larger by >0.0001 | Smaller by >0.0001 | Δ radius, min / median / max | C only | B only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 252 | 252 | 252 | 0 | 0.143916 / 0.233873 / 0.333546 | 0 | 0 |
| dev | 128 | 128 | 128 | 0 | 0.12355 / 0.221775 / 0.322152 | 0 | 0 |
| A | 96 | 96 | 96 | 0 | 0.161584 / 0.248407 / 0.315242 | 0 | 0 |
| B | 96 | 96 | 96 | 0 | 0.149966 / 0.258695 / 0.32742 | 0 | 0 |

## Search completeness and numerical checks

C reports convergence when the independently checked squared-norm construction gives an upper bound within 0.0001 of a positive certified lower bound. Wider gaps can still carry a positive lower bound. The reported gaps cover all rows, including a trivial upper bound of one for rows where the solver had no tighter bound. Identical output rows preclude a strict winner. Other inconclusive searches remain unresolved. The tie count reports chunks where another token shared the target score, even if a third token won. Maximum discrepancy spans both B and C across the full native vocabulary.

| Split | Converged | Lower bound only | Duplicate | Unresolved | C gap, min / median / max | Ties B / C | Maximum logit discrepancy | Deterministic termination counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 314 | 2 | 0 | 0 | 8.11483e-10 / 5.77134e-08 / 0.000183077 | 0 / 0 | 4.83093e-05 | round_limit 2, small_gap 314 |
| dev | 192 | 0 | 0 | 0 | 8.47354e-10 / 5.77677e-08 / 9.29555e-05 | 0 / 0 | 4.83533e-05 | small_gap 192 |
| A | 160 | 0 | 0 | 0 | 1.16955e-09 / 6.06404e-08 / 7.28163e-05 | 0 / 0 | 4.24585e-05 | small_gap 160 |
| B | 160 | 0 | 0 | 0 | 8.00559e-10 / 5.77677e-08 / 9.2347e-05 | 0 / 0 | 5.76871e-05 | small_gap 160 |

## Measured STORE overhead

The B column times the lookup of the observed rows and their normalization. The solver column measures the additional C distance and cutting-plane work. Checks include both native and projected verification for B and C. Joint time sums those three contributions, apportioned evenly within each batch. The enclosing encoding call adds bookkeeping. These costs exclude the shared frozen prefix forward and ridge update.

| Split | Chunks | Batches | B s | Solver s | Checks s | Joint s | Enclosing encoding s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 316 | 135 | 0.05788 | 269.33772 | 83.93356 | 353.32917 | 353.71400 |
| dev | 192 | 33 | 0.01897 | 101.62078 | 34.06967 | 135.70942 | 135.79700 |
| A | 160 | 30 | 0.01745 | 72.32663 | 26.47707 | 98.82115 | 98.87600 |
| B | 160 | 33 | 0.01767 | 70.94276 | 26.31678 | 97.27721 | 97.44400 |

The one-time setup creates the shared immutable effective head and row norms. Working memory here is additional to the resident backbone. The last two timing columns aggregate the joint B/C calls and offline A-direction checks separately. The 332 sealed inputs comprise 320 offline inputs and 12 live C writes. B_gate used only the observed row in the extensions and made no geometry solver calls.

| Stage | Setup s | Shared bytes | Calls | Input values | Joint encoding s | A diagnostic s |
| --- | --- | --- | --- | --- | --- | --- |
| fit | 0.80665 | 4,070,461,440 | 168 | 508 | 489.03859 | 0.00000 |
| seal | 0.75676 | 4,070,461,440 | 75 | 332 | 224.36816 | 25.69775 |

## Self-contained STORE comparison

| Facts | Blend | Paired requests | B median s | C median s | C − B s, min / median / max |
| --- | --- | --- | --- | --- | --- |
| 1 | direct | 2 | 0.16902 | 3.16326 | 2.16852 / 2.99424 / 3.81996 |
| 1 | gate | 2 | 0.16412 | 2.21744 | 1.96278 / 2.05332 / 2.14385 |
| 2 | direct | 2 | 0.33717 | 4.99580 | 4.46201 / 4.65863 / 4.85525 |
| 2 | gate | 2 | 0.35159 | 4.82818 | 4.28486 / 4.47659 / 4.66833 |

Separate single-stream requests use resident weights and include the current-chunk feature extraction, value construction and state update. C includes verification of both B and C. These request times exclude setup of the resident fp64 head. The direct and gated controls repeat each panel and fact count. Two matched requests per row give a timing illustration with limited precision. [Uncached requests](results/seal/live_costs.json)

The portable recount uses measured vocabulary block extrema and the active-rival Gram matrix. Native reruns require the pinned local Qwen assets. Directional reachability alone cannot establish correct storage, retrieval or generation. [Derivation](MATH.md) · [Independent replay](verify_geometry24.py)

[fit geometry](results/fit/geometry.jsonl.gz) · [fit resource totals](results/fit/store_resource.json) · [seal geometry](results/seal/geometry.jsonl.gz) · [seal resource totals](results/seal/store_resource.json)
