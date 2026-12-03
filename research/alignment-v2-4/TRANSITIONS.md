# Matched native transitions

This supplementary analysis follows the registered interventions. It pools the same 48 twin groups across fitted seeds for description. The [decision](QUALIFICATION.md) still uses separate panel and seed gates.

A is the inherited system. Its direct expression is a counterfactual. B and C use the simple row and the robust direction. Their inherited control applies the old controller to the new bank. Each column counts the same questions. STORE counts strict wins on isolated normalized target directions. Raw counts top-1 on the addressed vector alone. Direct, gate and inherited count native top-1 with the corresponding readout. The last column shows the selected system's diagnostic candidate score.

A raw miss following a strict STORE win occurs before query blending. Direct misses after raw wins isolate competition introduced by the blend. Gate versus direct changes both gain and background. Gate versus gain alone changes only attenuation while holding the effective read coefficient fixed. Counts in either direction concern specific paired interventions. They cannot prove that all information was erased or that a gate is optimal.

The intervals below are supplementary, pointwise 95% percentile intervals in percentage points. They use 10,000 twin-cluster resamples stratified by panel with seed 210901, keeping both trained seeds and repeated trials together. They condition on these fits and use question weighting. For delays with two facts, each twin contributes twice as many questions as for one fact. These pooled summaries do not replace any registration threshold.

## Immediate · 576 questions per arm

| Encoder | STORE | Raw | Inherited | Direct | Gate | Selected 32-way |
|---|---:|---:|---:|---:|---:|---:|
| A | 295 | 288 | 312 | 347 | — | — |
| B | 576 | 576 | 576 | 576 | 576 | 576 |
| C | 576 | 576 | 576 | 576 | 576 | — |

| Transition | Gains | Losses | Net pp [95% interval] |
|---|---:|---:|---:|
| A_stored → A_raw | 0 | 7 | -1.22 [-2.26, -0.35] |
| B_stored → B_raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_stored → C_raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| A_raw → A_direct | 76 | 17 | +10.24 [+3.99, +16.84] |
| B_raw → B_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_raw → C_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| A → A_direct | 43 | 8 | +6.08 [+2.26, +10.42] |
| A → B_inherited | 264 | 0 | +45.83 [+37.67, +53.99] |
| A → C_inherited | 264 | 0 | +45.83 [+37.67, +53.99] |
| A_direct → B_direct | 229 | 0 | +39.76 [+31.42, +48.09] |
| B_direct → C_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_gate → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_direct → B_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_gate_gain → B_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_direct → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_gate_gain → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| A → B_gate | 264 | 0 | +45.83 [+37.67, +53.99] |

Medians use the original compatible value scale for c and error, unit directions for gamma, and native logits for margins. Bound columns count sufficient inequalities. A's blend bound concerns A_direct.

| Encoder | γ | c | ‖e‖ | cosine | STORE margin | Raw rank | Raw margin | Raw bound | Direct bound | Gate bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.001218 | 34.803 | 0.63911 | 0.99983 | 0.10163 | 1.5 | 0.0090175 | 133 | 0 | — |
| B | 0.27474 | 34.81 | 0.641 | 0.99983 | 18.611 | 1 | 18.582 | 573 | 137 | 0 |
| C | 0.52264 | 34.799 | 0.63748 | 0.99983 | 33.359 | 1 | 33.344 | 576 | 576 | 83 |

## All delays · 3,456 questions per arm

| Encoder | STORE | Raw | Inherited | Direct | Gate | Selected 32-way |
|---|---:|---:|---:|---:|---:|---:|
| A | 1770 | 1752 | 1899 | 2096 | — | — |
| B | 3456 | 3456 | 3456 | 3456 | 3456 | 3456 |
| C | 3456 | 3456 | 3456 | 3456 | 3456 | — |

| Transition | Gains | Losses | Net pp [95% interval] |
|---|---:|---:|---:|
| A_stored → A_raw | 70 | 88 | -0.52 [-2.55, +1.53] |
| B_stored → B_raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_stored → C_raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| A_raw → A_direct | 473 | 129 | +9.95 [+3.70, +16.49] |
| B_raw → B_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_raw → C_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| A → A_direct | 256 | 59 | +5.70 [+2.37, +9.40] |
| A → B_inherited | 1557 | 0 | +45.05 [+37.27, +52.78] |
| A → C_inherited | 1557 | 0 | +45.05 [+37.27, +52.78] |
| A_direct → B_direct | 1360 | 0 | +39.35 [+31.51, +47.14] |
| B_direct → C_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_gate → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_direct → B_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_gate_gain → B_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_direct → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_gate_gain → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| A → B_gate | 1557 | 0 | +45.05 [+37.27, +52.78] |

Medians use the original compatible value scale for c and error, unit directions for gamma, and native logits for margins. Bound columns count sufficient inequalities. A's blend bound concerns A_direct.

| Encoder | γ | c | ‖e‖ | cosine | STORE margin | Raw rank | Raw margin | Raw bound | Direct bound | Gate bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.001218 | 34.566 | 3.8075 | 0.99386 | 0.10163 | 1 | 0.037859 | 31 | 0 | — |
| B | 0.27474 | 34.73 | 3.8018 | 0.99399 | 18.611 | 1 | 18.516 | 3360 | 568 | 0 |
| C | 0.52264 | 34.614 | 3.8301 | 0.99391 | 33.359 | 1 | 32.827 | 3456 | 3456 | 161 |

## 32 competing writes · 576 questions per arm

| Encoder | STORE | Raw | Inherited | Direct | Gate | Selected 32-way |
|---|---:|---:|---:|---:|---:|---:|
| A | 295 | 298 | 312 | 347 | — | — |
| B | 576 | 576 | 576 | 576 | 576 | 576 |
| C | 576 | 576 | 576 | 576 | 576 | — |

| Transition | Gains | Losses | Net pp [95% interval] |
|---|---:|---:|---:|
| A_stored → A_raw | 11 | 8 | +0.52 [-0.87, +2.08] |
| B_stored → B_raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_stored → C_raw | 0 | 0 | +0.00 [+0.00, +0.00] |
| A_raw → A_direct | 74 | 25 | +8.51 [+2.26, +15.10] |
| B_raw → B_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_raw → C_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| A → A_direct | 48 | 13 | +6.08 [+1.74, +10.59] |
| A → B_inherited | 264 | 0 | +45.83 [+38.19, +53.12] |
| A → C_inherited | 264 | 0 | +45.83 [+38.19, +53.12] |
| A_direct → B_direct | 229 | 0 | +39.76 [+32.12, +47.40] |
| B_direct → C_direct | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_gate → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_direct → B_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| B_gate_gain → B_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_direct → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| C_gate_gain → C_gate | 0 | 0 | +0.00 [+0.00, +0.00] |
| A → B_gate | 264 | 0 | +45.83 [+38.19, +53.12] |

Medians use the original compatible value scale for c and error, unit directions for gamma, and native logits for margins. Bound columns count sufficient inequalities. A's blend bound concerns A_direct.

| Encoder | γ | c | ‖e‖ | cosine | STORE margin | Raw rank | Raw margin | Raw bound | Direct bound | Gate bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.001218 | 34.21 | 4.0587 | 0.99286 | 0.10163 | 1 | 0.079473 | 2 | 0 | — |
| B | 0.27474 | 34.426 | 3.9967 | 0.99324 | 18.611 | 1 | 18.516 | 568 | 93 | 0 |
| C | 0.52264 | 34.2 | 4.0397 | 0.99295 | 33.359 | 1 | 33.126 | 576 | 576 | 9 |

[Full per-cell counts and quantiles](results/alignment_recount.json) · [Raw native evidence](results/seal/qualification.jsonl.gz) · [Replay](REPLAY.md)
