# What crosses a reset

The frozen Qwen text stack receives the current request and only its own emitted prefix. The bank is a side channel to the final residual. The original layers, vocabulary rows and expert routing remain frozen.

```mermaid
flowchart TD
    W["Current STORE or DELETE"] --> P["Unique complete role parse"]
    P --> K["Key, relation and ordinal address"]
    P --> V["Observed output direction and signed end"]
    K --> T["Validate whole transaction"]
    V --> T
    T -->|accepted| B[("Active numerical bank<br/>61 ordinal slots")]
    T -->|rejected| X["Suppress stale bindings<br/>retain ridge payload"]
    X --> B
    B --> S["Checked stream state<br/>515,684 bytes"]
    S --> C["Checksum, membership and quarantine"]
    Q["Current query"] --> C
    C -->|eligible| R["Cholesky ridge read"]
    C -->|ineligible| N["No memory answer"]
    Q --> H["Frozen Qwen<br/>current prefix only"]
    H --> G["Relevance and bounded strength"]
    R --> G
    G -->|open| A["Add scaled read to residual"]
    G -->|closed| N
    H --> A
    A --> L["Frozen final RMSNorm<br/>and full vocabulary head"]
    L --> E["Greedy emission and signed end"]
    E -->|continue through token four| H
```

[Current-chunk parser and transactional semantics](INTERFACE.md) · [Underlying proof](../mutable-v2-6/MATH.md) · [Deployment](native30.py) · [Calibration](controller30.py)

## Numerical boundaries

Write columns retain the v2.6 address and output-row encodings. For active addresses U, augmented values V and query address q, solve the positive definite system $(U^T U+0.25I)w=U^Tq$ by transient Cholesky. The first 2,048 components of $Vw$ give r and the last is the signed stop. Replacement deletes stale suffixes. Rejection can change read eligibility while preserving every ridge byte. The checksum detects accidental modification. It supplies no authenticity guarantee.

The controller projects the normalized current residual onto the normalized difference of training means for positive and negative residual directions. It centers the score halfway between projected class means, divides by their half-distance with a 0.01 floor, and clips to ±3. Call this scalar s. With $c=\|r\|/\sqrt{2048}$ clipped to [0,2], relevance uses a sigmoid on the features $(1,2m-1,s,c-0.8)$, where m requires validated membership and positive coverage. Strength uses a second sigmoid on $(1,s,1_{p>0},c-0.8)$. Scale that sigmoid by the smaller of 16 and $4\|h\|/\max(\sqrt{2048},\|r\|)$. The effective relevance g is zero on invalid reads or below 0.5. Otherwise it is the fitted relevance. The displacement obeys

$$
h'=h+g\alpha r,\qquad \|h'-h\|\le4\|h\|.
$$

This norm bound does not bound the change in a particular logit by the language tolerance. For a frozen bias-free head W, final RMS multiplier D and a scalar gain b, the calibration path uses

$$
\ell(h+br)=\frac{WDh+bWDr}{\sqrt{\operatorname{mean}((h+br)^2)+\epsilon}}.
$$

The worker caches both numerators only during calibration. Maximum absolute calibration error against the direct head was below 0.000031 logits. Scored generation always calls the original full head. For target y versus rival j, a positive common denominator leaves the sign of $(w_y-w_j)^TD(h+br)$ unchanged. Even if the read alone favors y, the base term can favor j by more. This accounts for how the measured disagreement is possible. No target or rival ID determines the deployed gain.

## Selection and controls

The [selection receipt](results/freeze.json) retains every registered checkpoint comparison. Both seeds selected step 32 with 28/30 development token wins and zero positive relevance calls on the 40 negatives. Step 0 had 30/30 wins with much larger forced KL. Steps 48 and 64 reduced forced KL further but had only 24/30 token wins. These are supervised calibration positions, not free-running qualification.

Only the serialized bank and header persist per stream. Controller, marker grammar and address projections are shared. The evaluation harness separately holds question labels, a diagnostic dictionary, alternative banks, baseline scratch and output receipts. The [independent verifier](independent30.py) reconstructs question roles and latest values from the input stream before comparing predictions. It checks donor strength, step winners, gates, no-answer status, end decisions and paired estimates. Top-two receipts cannot prove all historical tensor operations or recompute a 248,320-way softmax.
