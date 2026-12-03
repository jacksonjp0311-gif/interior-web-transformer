# When an association changes

This supplementary recount separates the replaced key from the other key in the registered challenge. The original pair is K₀ → A and K₁ → B. A new write assigns K₀ → B. Both keys now have the same target. Each twin is measured under two fitted seeds. There are 16 independent extra groups, eight per panel.

| Query | N | Correct | Returned A | Other answer | Raw correct | Wrong length | Any inactive read |
|---|---:|---:|---:|---:|---:|---:|---:|
| Changed key | 32 | 11 | 11 | 10 | 13 | 0 | 0 |
| Unchanged key | 32 | 32 | 0 | 0 | 32 | 0 | 0 |

On the changed key the full native rate was **0.344 [0.125, 0.562]**. The raw head applied to the retrieved vectors along the actual generation path gave 0.406 [0.188, 0.625]. The paired difference, final minus raw, was -0.062 [-0.188, 0.062]. These descriptive pointwise 95% intervals resample twins independently within each panel with 10,000 PCG64 draws, seed 210901. Neither the raw head nor this post-run breakdown determined eligibility.

## Why equal-weight ridge cannot encode recency

Let U contain the written unit addresses and V the corresponding targets, including the end coordinate. In exact arithmetic, equal-confidence ridge with the registered regularizer gives

$$S=VU^T(0.25 I+UU^T)^{-1}.$$

Two writes at the same address u add the same terms in either order. Their contribution to the numerator is $(v_A+v_B)u^T$, and to the Gram matrix it is $2uu^T$. Consequently even a perfect reader of this state cannot satisfy last-write-wins on both orders of the same conflicting history. This is a property of the ideal recurrence. Roundoff and other simultaneous associations can affect individual outputs. The trials measured one replacement order, without a matched reverse-order intervention.

The restoration control then writes A again at K₀. The original now has two votes against one and is also the latest value. Success on this control cannot distinguish majority evidence from recency. The observed raw misses precede the residual blend. This does not attribute every final error to a single stage.

## Association load

One row per bank contributes geometry, regardless of query count. Effective rank uses the participation ratio. Collisions count pairs of ordinal addresses with absolute cosine at least 0.9. The largest load tests only the original two answers amid 30 additional writes. It does not query all 32 associations.

| Task | Banks | Mean ordinal writes | Mean rank | Mean effective rank | Collisions | Near-identical pairs |
|---|---:|---:|---:|---:|---:|---:|
| capacity1 | 32 | 2.500 | 2.500 | 2.439 | 0 | 0 |
| capacity2 | 32 | 5.000 | 5.000 | 4.621 | 0 | 0 |
| capacity4 | 32 | 7.000 | 7.000 | 6.284 | 0 | 0 |
| capacity8 | 32 | 11.000 | 11.000 | 9.360 | 0 | 0 |
| capacity16 | 32 | 19.000 | 19.000 | 14.620 | 0 | 0 |
| capacity32 | 32 | 35.000 | 35.000 | 22.169 | 0 | 0 |
| relations | 32 | 7.500 | 7.500 | 6.623 | 0 | 0 |
| revision | 32 | 7.500 | 5.000 | 4.208 | 80 | 80 |
| contradiction | 32 | 10.000 | 5.000 | 3.781 | 240 | 240 |

[Raw extension rows](results/seal/challenge.jsonl) · [Separate panel decisions](QUALIFICATION.md) · [Proof and packed state](MATH.md)
