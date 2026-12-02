# Post-normalization oracle on four development cases

The target-labeled minimum-norm diagnostic certified 4/4 cases at the fixed one-logit margin over the full vocabulary. On these same four cases the ordinary intact forward placed the correct token first 4/4 times, the genuine query reset 0/4 and the ordinary historical packet path 0/4. The four cases are two groups with two reciprocal values each. These measurements characterize the output geometry on selected development inputs. [Mathematical derivation](MATH.md) · [Observed predictions](diagnostic/oracle_observations.jsonl)

## Optimality bounds and native ranks

The interval encloses the minimum Euclidean displacement at the final normalized residual, in head-input units, for each certified case. Rank is one-based over Qwen’s vocabulary. A positive lead means the target outranked its strongest competitor. The oracle supplied the true target and ran the exact native affine head after normalization.

| Group / assignment | Token | Solver | Minimum norm [lower, upper] | Reset rank / lead | Intact rank / lead | Packet rank / lead | Oracle rank / lead |
|---|---|---|---|---|---|---|---|
| 0 / 0 | 26576 | CERTIFIED | [8.794002011, 8.794003173] | 5,376 / -6.9541 | 1 / +2.0885 | 5,039 / -7.0516 | 1 / +1.0000 |
| 0 / 1 | 10069 | CERTIFIED | [8.940953977, 8.940955044] | 9,026 / -7.7048 | 1 / +0.9751 | 6,174 / -7.3267 | 1 / +1.0000 |
| 1 / 0 | 73574 | CERTIFIED | [8.828312366, 8.828313788] | 1,883 / -5.9133 | 1 / +4.1317 | 2,079 / -5.9356 | 1 / +1.0000 |
| 1 / 1 | 2153 | CERTIFIED | [6.165468625, 6.165469704] | 978 / -5.1736 | 1 / +4.2193 | 2,182 / -5.9852 | 1 / +1.0000 |

## Natural and packet movement

Both displacements start from the same untouched Qwen reset vector. The packet displacement therefore includes the graft’s ordinary contribution as well as the effect of carrying this bank. Isolating the stored fact would require a matched graft-forward donor or zero-bank contrast. Cosine is computed against the target-specific oracle displacement. Signed projection has the same units as the norm.

| Group / assignment | Displacement | Norm | Norm / oracle norm | Cosine with oracle | Signed projection | Projection / necessary threshold |
|---|---|---|---|---|---|---|
| 0 / 0 | intact | 81.40114 | 9.25644 | 0.20655 | 16.81352 | 1.91193 |
| 0 / 0 | packet | 19.12869 | 2.17520 | 0.01800 | 0.34428 | 0.03915 |
| 0 / 1 | intact | 78.61044 | 8.79217 | 0.18107 | 14.23419 | 1.59202 |
| 0 / 1 | packet | 19.10330 | 2.13661 | 0.04118 | 0.78662 | 0.08798 |
| 1 / 0 | intact | 84.12714 | 9.52924 | 0.21777 | 18.32046 | 2.07519 |
| 1 / 0 | packet | 18.63695 | 2.11104 | 0.00772 | 0.14394 | 0.01630 |
| 1 / 1 | intact | 69.79906 | 11.32096 | 0.19085 | 13.32120 | 2.16061 |
| 1 / 1 | packet | 18.64896 | 3.02474 | -0.03309 | -0.61706 | -0.10008 |

For any displacement $w$ achieving the registered one-logit lead, every cut satisfies $a_j^Tw\ge d_j$. Multiplying by the nonnegative witness and summing gives a necessary signed projection $w^Tv/\|v\|\ge \alpha^Td/\|v\|$, where $v=A^T\alpha$. The final column compares the measured projection with that threshold. A fraction above one satisfies this weighted constraint alone. Individual rival constraints may still fail.

## Certificate replay and costs

An independent NumPy calculation used each published nonnegative dual vector, active Gram matrix and original constraint offsets to recover the primal objective, dual lower bound and norm interval. The all-vocabulary maximum violation and full ranks are receipts from the frozen-head scans. The public candidate scores independently check the foil margin and a lower bound on full rank. Full-rank and feasibility reconstruction against unlisted rivals requires the pinned head and the original reset vector. [Sparse witnesses](diagnostic/oracle.json)

| Group / assignment | Positive dual entries | Cuts | Cutting rounds | Objective gap | Largest constraint violation | Largest capture/head difference |
|---|---|---|---|---|---|---|
| 0 / 0 | 13 | 15 | 2 | 1.022e-05 | -9.94e-07 | 1.14e-05 |
| 0 / 1 | 13 | 16 | 2 | 9.539e-06 | -9.89e-07 | 1.14e-05 |
| 1 / 0 | 12 | 15 | 2 | 1.256e-05 | -9.94e-07 | 1.14e-05 |
| 1 / 1 | 12 | 12 | 2 | 6.655e-06 | -9.97e-07 | 1.24e-05 |

All four cases shared 5 full-vocabulary head scans for 28 vector evaluations. The fp32 head cache used 2,034,237,440 bytes and took 0.562 seconds to fill. The oracle batch took another 1.797 seconds. Shared expenses are counted once. The numerical receipt has SHA-256 `b2d8021acad09b9e96285b8d6ba317162423ba5259f881da024566d6fe1ca096`. Every oracle intervention remained outside the native packet evaluation.
