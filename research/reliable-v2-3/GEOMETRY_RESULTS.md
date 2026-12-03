# Native normalized-margin geometry

The solver recorded **complete**. The archive contains 512 width-specific observations, 200 native-validated training regions and 8 archived full-vocabulary example checks.

Each count below uses the matched immediate crossed monitoring queries. Two assignments share each context, and each assignment asks about both keys. Both seeds share the monitoring contexts. Widths share queries. A witness must beat every native rival by at least one logit within the registered trust and dose constraints.

| Seed | Width | Queries | Frozen D top one | Frozen D margin ≥1 | Witnesses ≥1 | Both witnessed / complete pairs | Unresolved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 201 | 4 | 32 | 18 | 10 | 19 | 7/16 | 13 |
| 201 | 8 | 32 | 18 | 10 | 23 | 8/16 | 9 |
| 201 | 16 | 32 | 18 | 10 | 29 | 13/16 | 3 |
| 201 | 32 | 32 | 18 | 10 | 32 | 16/16 | 0 |
| 202 | 4 | 32 | 16 | 12 | 20 | 6/16 | 12 |
| 202 | 8 | 32 | 16 | 12 | 22 | 6/16 | 10 |
| 202 | 16 | 32 | 16 | 12 | 28 | 12/16 | 4 |
| 202 | 32 | 32 | 16 | 12 | 32 | 16/16 | 0 |

## Matched controller outcomes

The last complete common monitor was step 640. The difference column subtracts the controller's one-logit rate from the validated witness rate, in percentage points. The pointwise 95% percentile interval resamples whole contexts with replacement (10,000 replicates, seed 230071). The final two columns retain errors in each direction.

| Seed | Width | Objective | Queries | Native top one | Joint top one / pairs | Native margin ≥1 | Witness − controller, pp [95%] | Witness only ≥1 | Controller only ≥1 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 201 | 4 | plain | 32 | 12 | 2/16 | 8 | +34.38 [+12.50, +59.38] | 11 | 0 |
| 201 | 4 | region | 32 | 16 | 5/16 | 9 | +31.25 [+12.50, +50.00] | 10 | 0 |
| 201 | 8 | plain | 32 | 17 | 7/16 | 11 | +37.50 [+21.88, +53.12] | 12 | 0 |
| 201 | 8 | region | 32 | 13 | 3/16 | 11 | +37.50 [+25.00, +46.88] | 12 | 0 |
| 201 | 16 | plain | 32 | 16 | 5/16 | 9 | +62.50 [+46.88, +81.25] | 20 | 0 |
| 201 | 16 | region | 32 | 14 | 3/16 | 11 | +56.25 [+43.75, +71.88] | 18 | 0 |
| 201 | 32 | plain | 32 | 19 | 7/16 | 12 | +62.50 [+37.50, +84.38] | 20 | 0 |
| 201 | 32 | region | 32 | 11 | 2/16 | 10 | +68.75 [+43.75, +93.75] | 22 | 0 |
| 202 | 4 | plain | 32 | 16 | 4/16 | 10 | +31.25 [+15.62, +43.75] | 10 | 0 |
| 202 | 4 | region | 32 | 15 | 2/16 | 7 | +40.62 [+18.75, +62.50] | 13 | 0 |
| 202 | 8 | plain | 32 | 15 | 3/16 | 14 | +25.00 [+6.25, +43.75] | 8 | 0 |
| 202 | 8 | region | 32 | 17 | 4/16 | 11 | +34.38 [+21.88, +46.88] | 11 | 0 |
| 202 | 16 | plain | 32 | 18 | 5/16 | 10 | +56.25 [+43.75, +71.88] | 18 | 0 |
| 202 | 16 | region | 32 | 18 | 4/16 | 9 | +59.38 [+43.75, +78.12] | 19 | 0 |
| 202 | 32 | plain | 32 | 19 | 5/16 | 11 | +65.62 [+53.12, +81.25] | 21 | 0 |
| 202 | 32 | region | 32 | 18 | 6/16 | 14 | +56.25 [+37.50, +75.00] | 18 | 0 |

A witness-only case establishes that a target-informed choice in this span reached the margin missed by the deployed controller on that question. Unresolved searches leave reachability open. Controllers operate over the full physically capped box and may succeed outside the oracle's extra trust halfspace. These overlapping development groups informed the stopping rule. Sealed qualification estimates transfer separately.

[Derivation](MATH.md) · [Geometry observations](results/fit/cone_rows.jsonl) · [Original native development predictions](results/fit/development.jsonl.gz)
