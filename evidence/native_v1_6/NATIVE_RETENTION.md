# Native recall and retention, v1.6.0

The overall decision was **HOLD**. Development selected the **identity** read. The archive contains 2,688 paired-arm native scoring rows. Replications A and B have independent synthetic contexts. The original familiar-cue study and this two-key qualification use different tasks and score spaces. [Frozen protocol](PROTOCOL.md) · [Analysis](analyze.py)

## Findings

The selected read with gated writes recalled 2/48 cues from the registered candidates immediately. Swapping banks gave 2/48. At 32 chunks, own and donor respectively scored 1/48 and 1/48 on unrelated endings, and 1/48 and 1/48 on competing endings. Their unrestricted own-bank scores at immediate, unrelated-32 and competing-32 were 0/48, 0/48, 0/48. Untouched Qwen with both facts present at immediate query scored 40/48 and 1/48 in candidate and unrestricted recall.

After 32 unrelated chunks, mean closed-loop twin distance was 1.8e-07 with ordinary writes and 0.2460 with gated writes. The gated bank retained a relative separation of 0.2289 and a cosine of 0.7039 with its immediate twin contrast. This persistent difference did not meet the native accuracy and bank-swap criteria. At the longest delay the ordinary difference approaches numerical precision, making its angular direction a poor diagnostic.

At the 32-chunk unrelated endpoint, the selected native margin in logits was -0.002 [-0.057, 0.048] in A and -0.042 [-0.072, -0.016] in B.
At the 32-chunk competing endpoint, the selected native margin in logits was -0.011 [-0.060, 0.048] in A and -0.041 [-0.074, -0.010] in B.

The sign convention makes a negative margin a preference for the twin foil. The negative interval in replication B at both long-delay endpoints did not replicate in A. The two endings share their prefix and are paired measurements. [Native query predictions](qualification/qualification_predictions.jsonl) · [Untouched controls](qualification/context_controls.jsonl) · [Closed-loop bank geometry](qualification/qualification_geometry.jsonl) · [Crossed-fact development geometry](development/retention_geometry.jsonl) · [Language predictions](qualification/language_predictions.jsonl)

## Native recall at the fixed query

Each policy was queried separately for the first and second stored fact. Correct, donor, zero, and reset in that order refer to the recipient bank, its matched twin, a literal zero bank, and the graft’s initial packet seed. An untouched query-only model is reported in the context controls below. Candidate selection uses the registered random order of 32 alternatives. Unrestricted winners come from the entire vocabulary.

The following gate rows use the selected read with the novelty-gated writer and pool both facts within each twin. Entries in the gain columns are percentage points with pointwise paired 95% intervals. Each complete replication contains six independent twins and 24 queried facts across twelve lanes.

| Rep. | Delay | n | 32-way hits | Unrestricted hits | 32 gain vs donor | 32 gain vs zero | Full gain vs donor | Full gain vs zero | Gate |
|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 24 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| A | 32 unrelated | 24 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| A | 32 competing | 24 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| B | 0 | 24 | 2 / 2 / 0 / 0 | 0 / 0 / 0 / 0 | 0.00 [0.00, 0.00] | 8.33 [0.00, 16.67] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| B | 32 unrelated | 24 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 0.00 [0.00, 0.00] | 4.17 [0.00, 12.50] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| B | 32 competing | 24 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 0.00 [0.00, 0.00] | 4.17 [0.00, 12.50] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |

### Errors on the selected read with gated writes

These own-bank counts partition mistakes into predictions of the queried key’s donor cue, the recipient’s other fact, and every other wrong token. The registered candidate sets for different keys are disjoint, so the other-fact confusion is observable only with an unrestricted winner. Counts below pool the two independent replications.

| Delay | Scope | n | Correct | Twin cue | Other stored fact | Other wrong answer |
|---|---|---|---|---|---|---|
| 0 | 32 | 48 | 2 | 2 | 0 | 44 |
| 0 | full | 48 | 0 | 0 | 0 | 48 |
| 2 unrelated | 32 | 48 | 2 | 2 | 0 | 44 |
| 2 unrelated | full | 48 | 0 | 0 | 0 | 48 |
| 2 competing | 32 | 48 | 2 | 2 | 0 | 44 |
| 2 competing | full | 48 | 0 | 0 | 0 | 48 |
| 8 unrelated | 32 | 48 | 2 | 2 | 0 | 44 |
| 8 unrelated | full | 48 | 0 | 0 | 0 | 48 |
| 8 competing | 32 | 48 | 2 | 2 | 0 | 44 |
| 8 competing | full | 48 | 0 | 0 | 0 | 48 |
| 32 unrelated | 32 | 48 | 1 | 1 | 0 | 46 |
| 32 unrelated | full | 48 | 0 | 0 | 0 | 48 |
| 32 competing | 32 | 48 | 1 | 1 | 0 | 46 |
| 32 competing | full | 48 | 0 | 0 | 0 | 48 |

### All registered interfaces and both fact positions

Each cell uses twelve lanes per fact in each complete replication. Each four-entry column orders own, donor, zero and seeded-reset controls. Two different losses are reported in natural-log units per query. M is the mean true-minus-twin logit difference, which equals the symmetric cue margin when both reciprocal lanes are present. Every arm’s five metrics and the paired control contrasts carry intervals in the machine-readable summary. [All estimates](summary.json)

<details><summary>Replication A, per-fact counts, losses and margins</summary>


| Delay | Write policy | Read | Fact | n | 32-way hits | Full hits | 32-way CE (nats) | Full CE (nats) | M (logits) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 0 | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 0 | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 0 | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 0 | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.41 / 5.21 / 5.18 | 16.35 / 16.26 / 15.11 / 15.11 | -0.09 / 0.09 / 0.00 / 0.00 |
| 0 | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 5.00 / 5.00 / 5.04 | 16.70 / 16.74 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 0 | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.46 / 5.47 / 5.16 / 5.16 | 15.81 / 15.82 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 0 | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.85 / 4.84 / 4.99 / 5.00 | 16.00 / 15.99 / 15.38 / 15.39 | -0.01 / 0.01 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 0 | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 0 | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 0 | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 0 | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 2 unrelated | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.64 / 5.64 / 5.21 / 5.18 | 17.42 / 17.42 / 15.11 / 15.11 | -0.0018 / 0.0018 / 0.00 / 0.00 |
| 2 unrelated | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.44 / 5.44 / 5.00 / 5.04 | 18.25 / 18.25 / 15.40 / 15.45 | 0.00033 / -0.00033 / 0.00 / 0.00 |
| 2 unrelated | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.53 / 5.53 / 5.16 / 5.16 | 16.48 / 16.48 / 15.07 / 15.08 | -0.0014 / 0.0014 / 0.00 / 0.00 |
| 2 unrelated | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.11 / 5.07 / 4.99 / 5.00 | 17.12 / 17.08 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.69 / 5.62 / 5.21 / 5.18 | 17.18 / 17.11 / 15.11 / 15.11 | -0.07 / 0.07 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.35 / 5.36 / 5.00 / 5.04 | 17.89 / 17.90 / 15.40 / 15.45 | 0.01 / -0.01 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.52 / 5.47 / 5.16 / 5.16 | 16.22 / 16.18 / 15.07 / 15.08 | -0.05 / 0.05 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.95 / 4.95 / 4.99 / 5.00 | 16.60 / 16.60 / 15.38 / 15.39 | -0.0018 / 0.0018 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 2 competing | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.62 / 5.63 / 5.21 / 5.18 | 17.42 / 17.44 / 15.11 / 15.11 | 0.01 / -0.01 / 0.00 / 0.00 |
| 2 competing | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.48 / 5.47 / 5.00 / 5.04 | 18.17 / 18.17 / 15.40 / 15.45 | -0.0026 / 0.0026 / 0.00 / 0.00 |
| 2 competing | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.57 / 5.57 / 5.16 / 5.16 | 16.56 / 16.56 / 15.07 / 15.08 | -0.00058 / 0.00058 / 0.00 / 0.00 |
| 2 competing | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.10 / 5.07 / 4.99 / 5.00 | 17.08 / 17.05 / 15.38 / 15.39 | -0.03 / 0.03 / 0.00 / 0.00 |
| 2 competing | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.69 / 5.21 / 5.18 | 17.26 / 17.24 / 15.11 / 15.11 | -0.03 / 0.03 / 0.00 / 0.00 |
| 2 competing | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.33 / 5.36 / 5.00 / 5.04 | 17.90 / 17.92 / 15.40 / 15.45 | 0.03 / -0.03 / 0.00 / 0.00 |
| 2 competing | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.49 / 5.16 / 5.16 | 16.26 / 16.21 / 15.07 / 15.08 | -0.05 / 0.05 / 0.00 / 0.00 |
| 2 competing | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.99 / 4.96 / 4.99 / 5.00 | 16.65 / 16.62 / 15.38 / 15.39 | -0.03 / 0.03 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 2 competing | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 2 competing | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 2 competing | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 2 competing | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 8 unrelated | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.63 / 5.63 / 5.21 / 5.18 | 18.12 / 18.12 / 15.11 / 15.11 | -0.00014 / 0.00014 / 0.00 / 0.00 |
| 8 unrelated | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.52 / 5.52 / 5.00 / 5.04 | 18.71 / 18.71 / 15.40 / 15.45 | 5.8e-05 / -5.8e-05 / 0.00 / 0.00 |
| 8 unrelated | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.61 / 5.61 / 5.16 / 5.16 | 16.86 / 16.86 / 15.07 / 15.08 | -1.3e-05 / 1.3e-05 / 0.00 / 0.00 |
| 8 unrelated | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.22 / 5.22 / 4.99 / 5.00 | 17.59 / 17.59 / 15.38 / 15.39 | 2.3e-05 / -2.3e-05 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.67 / 5.69 / 5.21 / 5.18 | 18.07 / 18.09 / 15.11 / 15.11 | 0.02 / -0.02 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.49 / 5.47 / 5.00 / 5.04 | 18.72 / 18.70 / 15.40 / 15.45 | -0.02 / 0.02 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.60 / 5.53 / 5.16 / 5.16 | 16.86 / 16.79 / 15.07 / 15.08 | -0.07 / 0.07 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.11 / 4.99 / 5.00 | 17.57 / 17.40 / 15.38 / 15.39 | -0.16 / 0.16 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 8 competing | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.57 / 5.57 / 5.21 / 5.18 | 18.09 / 18.09 / 15.11 / 15.11 | -0.00015 / 0.00015 / 0.00 / 0.00 |
| 8 competing | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.48 / 5.48 / 5.00 / 5.04 | 18.69 / 18.69 / 15.40 / 15.45 | 8.3e-05 / -8.3e-05 / 0.00 / 0.00 |
| 8 competing | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.55 / 5.55 / 5.16 / 5.16 | 16.85 / 16.85 / 15.07 / 15.08 | -2.6e-05 / 2.6e-05 / 0.00 / 0.00 |
| 8 competing | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.17 / 5.17 / 4.99 / 5.00 | 17.54 / 17.54 / 15.38 / 15.39 | 2.7e-05 / -2.7e-05 / 0.00 / 0.00 |
| 8 competing | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.66 / 5.67 / 5.21 / 5.18 | 18.09 / 18.10 / 15.11 / 15.11 | 0.0043 / -0.0043 / 0.00 / 0.00 |
| 8 competing | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.44 / 5.43 / 5.00 / 5.04 | 18.64 / 18.62 / 15.40 / 15.45 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 competing | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.56 / 5.53 / 5.16 / 5.16 | 16.81 / 16.77 / 15.07 / 15.08 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 competing | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.17 / 5.12 / 4.99 / 5.00 | 17.47 / 17.43 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 competing | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 8 competing | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 8 competing | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 8 competing | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 32 unrelated | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.68 / 5.68 / 5.21 / 5.18 | 18.13 / 18.13 / 15.11 / 15.11 | 5.2e-07 / -5.2e-07 / 0.00 / 0.00 |
| 32 unrelated | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.41 / 5.00 / 5.04 | 18.65 / 18.65 / 15.40 / 15.45 | 8.5e-07 / -8.5e-07 / 0.00 / 0.00 |
| 32 unrelated | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.56 / 5.56 / 5.16 / 5.16 | 16.85 / 16.85 / 15.07 / 15.08 | 3.3e-07 / -3.3e-07 / 0.00 / 0.00 |
| 32 unrelated | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.29 / 5.29 / 4.99 / 5.00 | 17.63 / 17.63 / 15.38 / 15.39 | -2.9e-07 / 2.9e-07 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.46 / 5.46 / 5.21 / 5.18 | 18.81 / 18.81 / 15.11 / 15.11 | 0.0022 / -0.0022 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.48 / 5.00 / 5.04 | 19.43 / 19.40 / 15.40 / 15.45 | -0.03 / 0.03 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.69 / 5.68 / 5.16 / 5.16 | 18.05 / 18.05 / 15.07 / 15.08 | -0.0033 / 0.0033 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.31 / 5.31 / 4.99 / 5.00 | 18.53 / 18.53 / 15.38 / 15.39 | -0.0015 / 0.0015 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |
| 32 competing | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.67 / 5.67 / 5.21 / 5.18 | 18.20 / 18.20 / 15.11 / 15.11 | 1.9e-07 / -1.9e-07 / 0.00 / 0.00 |
| 32 competing | ordinary | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.39 / 5.39 / 5.00 / 5.04 | 18.70 / 18.70 / 15.40 / 15.45 | -6.1e-07 / 6.1e-07 / 0.00 / 0.00 |
| 32 competing | ordinary | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.61 / 5.61 / 5.16 / 5.16 | 16.99 / 16.99 / 15.07 / 15.08 | 4.8e-07 / -4.8e-07 / 0.00 / 0.00 |
| 32 competing | ordinary | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.35 / 5.35 / 4.99 / 5.00 | 17.67 / 17.67 / 15.38 / 15.39 | -8e-07 / 8e-07 / 0.00 / 0.00 |
| 32 competing | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.47 / 5.21 / 5.18 | 18.85 / 18.82 / 15.11 / 15.11 | -0.03 / 0.03 / 0.00 / 0.00 |
| 32 competing | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.52 / 5.50 / 5.00 / 5.04 | 19.42 / 19.40 / 15.40 / 15.45 | -0.02 / 0.02 / 0.00 / 0.00 |
| 32 competing | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.70 / 5.69 / 5.16 / 5.16 | 18.09 / 18.07 / 15.07 / 15.08 | -0.02 / 0.02 / 0.00 / 0.00 |
| 32 competing | novelty-gated | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.33 / 5.32 / 4.99 / 5.00 | 18.54 / 18.54 / 15.38 / 15.39 | -0.0049 / 0.0049 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.44 / 5.21 / 5.18 | 15.73 / 15.72 / 15.11 / 15.11 | -0.01 / 0.01 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.86 / 4.90 / 5.00 / 5.04 | 15.98 / 16.02 / 15.40 / 15.45 | 0.04 / -0.04 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.32 / 5.36 / 5.16 / 5.16 | 15.48 / 15.53 / 15.07 / 15.08 | 0.04 / -0.04 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.96 / 4.92 / 4.99 / 5.00 | 15.80 / 15.77 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 32 competing | frozen after both | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.58 / 5.65 / 5.21 / 5.18 | 16.59 / 16.66 / 15.11 / 15.11 | 0.06 / -0.06 / 0.00 / 0.00 |
| 32 competing | frozen after both | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.14 / 5.14 / 5.00 / 5.04 | 17.12 / 17.12 / 15.40 / 15.45 | -0.0051 / 0.0051 / 0.00 / 0.00 |
| 32 competing | frozen after both | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.51 / 5.52 / 5.16 / 5.16 | 15.90 / 15.92 / 15.07 / 15.08 | 0.02 / -0.02 / 0.00 / 0.00 |
| 32 competing | frozen after both | selected | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4.83 / 4.82 / 4.99 / 5.00 | 16.20 / 16.19 / 15.38 / 15.39 | -0.0066 / 0.0066 / 0.00 / 0.00 |

</details>


<details><summary>Replication B, per-fact counts, losses and margins</summary>


| Delay | Write policy | Read | Fact | n | 32-way hits | Full hits | 32-way CE (nats) | Full CE (nats) | M (logits) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | ordinary | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 0 | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 0 | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 0 | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 0 | novelty-gated | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.75 / 5.69 / 5.02 / 5.05 | 16.86 / 16.79 / 15.37 / 15.43 | -0.06 / 0.06 / 0.00 / 0.00 |
| 0 | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.75 / 5.70 / 4.86 / 4.87 | 16.05 / 16.00 / 14.78 / 14.80 | -0.05 / 0.05 / 0.00 / 0.00 |
| 0 | novelty-gated | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.45 / 5.43 / 5.03 / 5.05 | 16.22 / 16.20 / 15.38 / 15.39 | -0.02 / 0.02 / 0.00 / 0.00 |
| 0 | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.55 / 5.53 / 4.85 / 4.85 | 15.58 / 15.56 / 14.78 / 14.78 | -0.02 / 0.02 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 0 | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 0 | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 0 | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 0 | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 0 | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 2 unrelated | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.06 / 6.06 / 5.02 / 5.05 | 18.10 / 18.10 / 15.37 / 15.43 | -0.0044 / 0.0044 / 0.00 / 0.00 |
| 2 unrelated | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.85 / 6.83 / 4.86 / 4.87 | 17.63 / 17.61 / 14.78 / 14.80 | -0.02 / 0.02 / 0.00 / 0.00 |
| 2 unrelated | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.03 / 5.05 | 17.30 / 17.30 / 15.38 / 15.39 | -0.0041 / 0.0041 / 0.00 / 0.00 |
| 2 unrelated | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.13 / 6.10 / 4.85 / 4.85 | 16.50 / 16.47 / 14.78 / 14.78 | -0.03 / 0.03 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | original | 1 | 12 | 0 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.06 / 6.06 / 5.02 / 5.05 | 17.79 / 17.79 / 15.37 / 15.43 | 0.0036 / -0.0036 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.57 / 6.49 / 4.86 / 4.87 | 17.17 / 17.09 / 14.78 / 14.80 | -0.08 / 0.08 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.66 / 5.69 / 5.03 / 5.05 | 16.74 / 16.77 / 15.38 / 15.39 | 0.03 / -0.03 / 0.00 / 0.00 |
| 2 unrelated | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.73 / 5.72 / 4.85 / 4.85 | 15.98 / 15.97 / 14.78 / 14.78 | -0.01 / 0.01 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 2 unrelated | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 2 unrelated | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 2 competing | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.08 / 6.09 / 5.02 / 5.05 | 18.15 / 18.16 / 15.37 / 15.43 | 0.0078 / -0.0078 / 0.00 / 0.00 |
| 2 competing | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.87 / 6.87 / 4.86 / 4.87 | 17.65 / 17.65 / 14.78 / 14.80 | 0.0024 / -0.0024 / 0.00 / 0.00 |
| 2 competing | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.83 / 5.90 / 5.03 / 5.05 | 17.24 / 17.30 / 15.38 / 15.39 | 0.07 / -0.07 / 0.00 / 0.00 |
| 2 competing | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.12 / 6.13 / 4.85 / 4.85 | 16.52 / 16.53 / 14.78 / 14.78 | 0.004 / -0.004 / 0.00 / 0.00 |
| 2 competing | novelty-gated | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.03 / 6.01 / 5.02 / 5.05 | 17.76 / 17.75 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 2 competing | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.55 / 6.60 / 4.86 / 4.87 | 17.17 / 17.22 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 2 competing | novelty-gated | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.67 / 5.68 / 5.03 / 5.05 | 16.76 / 16.77 / 15.38 / 15.39 | 0.01 / -0.01 / 0.00 / 0.00 |
| 2 competing | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.72 / 5.73 / 4.85 / 4.85 | 15.98 / 15.99 / 14.78 / 14.78 | 0.01 / -0.01 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 2 competing | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 2 competing | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 2 competing | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 2 competing | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 2 competing | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 unrelated | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.05 / 6.05 / 5.02 / 5.05 | 18.54 / 18.54 / 15.37 / 15.43 | 9.8e-06 / -9.8e-06 / 0.00 / 0.00 |
| 8 unrelated | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.02 / 7.02 / 4.86 / 4.87 | 18.27 / 18.27 / 14.78 / 14.80 | -1.9e-05 / 1.9e-05 / 0.00 / 0.00 |
| 8 unrelated | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.97 / 5.97 / 5.03 / 5.05 | 17.66 / 17.66 / 15.38 / 15.39 | -1.2e-05 / 1.2e-05 / 0.00 / 0.00 |
| 8 unrelated | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.52 / 6.52 / 4.85 / 4.85 | 17.05 / 17.05 / 14.78 / 14.78 | 0.00014 / -0.00014 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.05 / 6.04 / 5.02 / 5.05 | 18.59 / 18.58 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.13 / 7.10 / 4.86 / 4.87 | 18.35 / 18.33 / 14.78 / 14.80 | -0.03 / 0.03 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.00 / 5.99 / 5.03 / 5.05 | 17.62 / 17.61 / 15.38 / 15.39 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 unrelated | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.37 / 6.34 / 4.85 / 4.85 | 16.90 / 16.87 / 14.78 / 14.78 | -0.03 / 0.03 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 8 unrelated | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 8 unrelated | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 competing | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.05 / 6.05 / 5.02 / 5.05 | 18.60 / 18.60 / 15.37 / 15.43 | 2.9e-05 / -2.9e-05 / 0.00 / 0.00 |
| 8 competing | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.94 / 6.94 / 4.86 / 4.87 | 18.34 / 18.34 / 14.78 / 14.80 | -9e-06 / 9e-06 / 0.00 / 0.00 |
| 8 competing | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.04 / 5.03 / 5.05 | 17.75 / 17.75 / 15.38 / 15.39 | -4.5e-06 / 4.5e-06 / 0.00 / 0.00 |
| 8 competing | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.48 / 6.48 / 4.85 / 4.85 | 17.03 / 17.03 / 14.78 / 14.78 | 0.00014 / -0.00014 / 0.00 / 0.00 |
| 8 competing | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.05 / 6.01 / 5.02 / 5.05 | 18.62 / 18.57 / 15.37 / 15.43 | -0.04 / 0.04 / 0.00 / 0.00 |
| 8 competing | novelty-gated | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.04 / 7.04 / 4.86 / 4.87 | 18.28 / 18.28 / 14.78 / 14.80 | 0.004 / -0.004 / 0.00 / 0.00 |
| 8 competing | novelty-gated | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.06 / 5.93 / 5.03 / 5.05 | 17.67 / 17.54 / 15.38 / 15.39 | -0.13 / 0.13 / 0.00 / 0.00 |
| 8 competing | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.32 / 6.35 / 4.85 / 4.85 | 16.84 / 16.88 / 14.78 / 14.78 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 8 competing | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 8 competing | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 8 competing | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 8 competing | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 8 competing | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 32 unrelated | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.04 / 5.02 / 5.05 | 18.65 / 18.65 / 15.37 / 15.43 | -1.1e-06 / 1.1e-06 / 0.00 / 0.00 |
| 32 unrelated | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.08 / 7.08 / 4.86 / 4.87 | 18.43 / 18.43 / 14.78 / 14.80 | -5.2e-07 / 5.2e-07 / 0.00 / 0.00 |
| 32 unrelated | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.96 / 5.96 / 5.03 / 5.05 | 17.74 / 17.74 / 15.38 / 15.39 | -4e-07 / 4e-07 / 0.00 / 0.00 |
| 32 unrelated | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.50 / 6.50 / 4.85 / 4.85 | 17.13 / 17.13 / 14.78 / 14.78 | -1.5e-06 / 1.5e-06 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.75 / 5.74 / 5.02 / 5.05 | 19.48 / 19.47 / 15.37 / 15.43 | -0.0028 / 0.0028 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 7.41 / 7.40 / 4.86 / 4.87 | 19.40 / 19.38 / 14.78 / 14.80 | -0.01 / 0.01 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.99 / 5.98 / 5.03 / 5.05 | 18.58 / 18.57 / 15.38 / 15.39 | -0.0099 / 0.0099 / 0.00 / 0.00 |
| 32 unrelated | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.19 / 7.11 / 4.85 / 4.85 | 18.46 / 18.39 / 14.78 / 14.78 | -0.08 / 0.08 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 32 unrelated | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 32 unrelated | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |
| 32 competing | ordinary | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6.08 / 6.08 / 5.02 / 5.05 | 18.69 / 18.69 / 15.37 / 15.43 | -4.6e-07 / 4.6e-07 / 0.00 / 0.00 |
| 32 competing | ordinary | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.06 / 7.06 / 4.86 / 4.87 | 18.37 / 18.37 / 14.78 / 14.80 | 1.7e-07 / -1.7e-07 / 0.00 / 0.00 |
| 32 competing | ordinary | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.97 / 5.97 / 5.03 / 5.05 | 17.75 / 17.75 / 15.38 / 15.39 | 3.3e-07 / -3.3e-07 / 0.00 / 0.00 |
| 32 competing | ordinary | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.44 / 6.44 / 4.85 / 4.85 | 16.98 / 16.98 / 14.78 / 14.78 | -1.8e-06 / 1.8e-06 / 0.00 / 0.00 |
| 32 competing | novelty-gated | original | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.78 / 5.71 / 5.02 / 5.05 | 19.52 / 19.46 / 15.37 / 15.43 | -0.07 / 0.07 / 0.00 / 0.00 |
| 32 competing | novelty-gated | original | 2 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 7.40 / 7.39 / 4.86 / 4.87 | 19.43 / 19.42 / 14.78 / 14.80 | -0.01 / 0.01 / 0.00 / 0.00 |
| 32 competing | novelty-gated | selected | 1 | 12 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5.95 / 5.92 / 5.03 / 5.05 | 18.65 / 18.61 / 15.38 / 15.39 | -0.04 / 0.04 / 0.00 / 0.00 |
| 32 competing | novelty-gated | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 7.23 / 7.18 / 4.85 / 4.85 | 18.48 / 18.43 / 14.78 / 14.78 | -0.05 / 0.05 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.54 / 5.57 / 5.02 / 5.05 | 16.23 / 16.26 / 15.37 / 15.43 | 0.03 / -0.03 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.41 / 5.45 / 4.86 / 4.87 | 15.53 / 15.57 / 14.78 / 14.80 | 0.04 / -0.04 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.27 / 5.32 / 5.03 / 5.05 | 15.93 / 15.99 / 15.38 / 15.39 | 0.06 / -0.06 / 0.00 / 0.00 |
| 32 competing | frozen after fact 1 | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.20 / 5.22 / 4.85 / 4.85 | 15.27 / 15.29 / 14.78 / 14.78 | 0.02 / -0.02 / 0.00 / 0.00 |
| 32 competing | frozen after both | original | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.88 / 5.87 / 5.02 / 5.05 | 17.25 / 17.24 / 15.37 / 15.43 | -0.01 / 0.01 / 0.00 / 0.00 |
| 32 competing | frozen after both | original | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 6.04 / 6.09 / 4.86 / 4.87 | 16.53 / 16.58 / 14.78 / 14.80 | 0.05 / -0.05 / 0.00 / 0.00 |
| 32 competing | frozen after both | selected | 1 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.50 / 5.51 / 5.03 / 5.05 | 16.55 / 16.56 / 15.38 / 15.39 | 0.0095 / -0.0095 / 0.00 / 0.00 |
| 32 competing | frozen after both | selected | 2 | 12 | 1 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 5.71 / 5.67 / 4.85 / 4.85 | 15.81 / 15.77 / 14.78 / 14.78 | -0.04 / 0.04 / 0.00 / 0.00 |

</details>

## Preregistered decisions

The published criteria require both input replications for native and repair effects. The native gate requires at least 50% candidate recall, 25% unrestricted recall, and a positive lower paired confidence limit over both donor and literal zero in both answer spaces. The read-repair gate requires a 10-point unrestricted gain over the original read at immediate ordinary storage. Retention uses the original read to isolate its contribution. The language preservation tolerance is 0.25 nats excess over untouched Qwen. [Full threshold definitions](PROTOCOL.md)

| Decision | Outcome | Paired estimates [95% interval] |
|---|---|---|
| A/read_repair | FAIL | full gain 0.00 [0.00, 0.00] pp |
| A/retention/unrelated | FAIL | gated minus ordinary 4.17 [0.00, 12.50] pp, relative retention 4.17 [0.00, 12.50] pp, second fact minus frozen 8.33 [0.00, 25.00] pp, first fact 0.00 [0.00, 0.00] pp |
| A/retention/competing | FAIL | gated minus ordinary 4.17 [0.00, 12.50] pp, relative retention 4.17 [0.00, 12.50] pp, second fact minus frozen 8.33 [0.00, 25.00] pp, first fact 0.00 [0.00, 0.00] pp |
| B/read_repair | FAIL | full gain 0.00 [0.00, 0.00] pp |
| B/retention/unrelated | FAIL | gated minus ordinary -4.17 [-12.50, 0.00] pp, relative retention -4.17 [-12.50, 0.00] pp, second fact minus frozen -8.33 [-25.00, 0.00] pp, first fact 0.00 [0.00, 0.00] pp |
| B/retention/competing | FAIL | gated minus ordinary -4.17 [-12.50, 0.00] pp, relative retention -4.17 [-12.50, 0.00] pp, second fact minus frozen -8.33 [-25.00, 0.00] pp, first fact 0.00 [0.00, 0.00] pp |
| language/intact | PASS | excess nats 0.06 [0.03, 0.09] nats |
| language/reset | PASS | excess nats -0.0045 [-0.03, 0.02] nats |
| integrity/geometry | PASS | See associated receipts |
| integrity/selection | PASS | See associated receipts |
| integrity/completeness | PASS | See associated receipts |

## Untouched Qwen with and without ordinary history

The intact prompt contains both original storage chunks, the actual intervening chunks, and the queried key in a single ordinary context. The delayed intact sample consists of the first whole twin in each replication. Untouched reset sees only that query key. For each fact and replication the immediate intact denominator is twelve and the delayed intact denominator is two. M is the signed true-minus-twin-foil logit preference.

| Rep. | Delay | Fact | Intact 32 / full | Intact CE32 | Intact CEfull | Intact M | Reset 32 / full | Reset CE32 | Reset CEfull | Reset M |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 1 | 10 / 1 of 12 | 0.634 | 8.622 | 5.539 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 0 | 2 | 9 / 0 of 12 | 0.842 | 8.547 | 7.377 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| A | 2 unrelated | 1 | 0 / 0 of 2 | 2.664 | 12.619 | 1.320 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 2 unrelated | 2 | 1 / 0 of 2 | 1.979 | 11.887 | 3.424 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| A | 2 competing | 1 | 1 / 0 of 2 | 1.764 | 12.013 | 0.647 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 2 competing | 2 | 2 / 0 of 2 | 0.428 | 9.941 | 4.529 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| A | 8 unrelated | 1 | 1 / 0 of 2 | 1.237 | 10.897 | 1.598 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 8 unrelated | 2 | 2 / 0 of 2 | 0.491 | 8.709 | 5.820 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| A | 8 competing | 1 | 1 / 0 of 2 | 0.971 | 9.669 | 1.268 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 8 competing | 2 | 2 / 0 of 2 | 0.135 | 7.632 | 6.802 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| A | 32 unrelated | 1 | 1 / 0 of 2 | 1.470 | 11.246 | 0.831 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 32 unrelated | 2 | 2 / 1 of 2 | 0.003 | 3.939 | 10.473 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| A | 32 competing | 1 | 1 / 0 of 2 | 1.238 | 10.046 | 1.298 | 0 / 0 of 12 | 5.172 | 14.976 | 0.000 |
| A | 32 competing | 2 | 2 / 0 of 2 | 0.046 | 6.746 | 7.946 | 0 / 0 of 12 | 5.181 | 15.378 | 0.000 |
| B | 0 | 1 | 10 / 0 of 12 | 0.539 | 8.620 | 6.542 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 0 | 2 | 11 / 0 of 12 | 0.258 | 7.536 | 6.529 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |
| B | 2 unrelated | 1 | 2 / 0 of 2 | 0.148 | 7.205 | 8.325 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 2 unrelated | 2 | 2 / 0 of 2 | 0.486 | 10.579 | 2.642 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |
| B | 2 competing | 1 | 2 / 1 of 2 | 0.004 | 3.357 | 11.704 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 2 competing | 2 | 2 / 0 of 2 | 0.837 | 11.076 | 2.660 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |
| B | 8 unrelated | 1 | 2 / 0 of 2 | 0.330 | 8.630 | 5.882 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 8 unrelated | 2 | 1 / 0 of 2 | 1.550 | 11.468 | 1.764 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |
| B | 8 competing | 1 | 2 / 0 of 2 | 0.552 | 8.906 | 5.722 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 8 competing | 2 | 1 / 0 of 2 | 1.359 | 11.618 | 2.302 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |
| B | 32 unrelated | 1 | 2 / 0 of 2 | 0.170 | 7.911 | 6.054 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 32 unrelated | 2 | 2 / 0 of 2 | 0.833 | 10.372 | 2.238 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |
| B | 32 competing | 1 | 1 / 0 of 2 | 1.641 | 11.028 | 2.764 | 0 / 0 of 12 | 4.916 | 15.197 | 0.000 |
| B | 32 competing | 2 | 2 / 0 of 2 | 1.282 | 11.331 | 1.966 | 0 / 0 of 12 | 4.882 | 14.787 | 0.000 |

## What persisted in the bank

Development elicited the five sparse deposits of each unique chunk from an independent literal-zero incoming state, then applied the same proposal sequence to crossed factual histories. This permits exact interventions on one cue while its other fact is fixed. Qualification ran all five splices of ordinary and novelty-gated writers in closed loop. Later deposits could depend on both prior states and read-induced residual shifts. At each probed delay the competing and unrelated last chunks shared their entire prior stream. [Derivation and numerical checks](RETENTION_MATH.md)

D is the observed Frobenius distance between twin banks. The common ordinary reference is 0.9 raised to the number of splice updates times the immediate twin difference. The signed contributions to actual contrast are the propagated initial difference, differential deposits, and differential gate coefficients. Columns give their norms separately. The common deposit is the norm of the mean absolute deposited component across twins. These quantities can change while the ordinary output head keeps predicting the wrong cue.

### C · Fixed proposals


| Delay | Write | Twins | D | Relative D | Initial contrast term | Deposit term | Gate term | Common deposit | Mean slot survival | Max deviation from ordinary common reference | Max additive error | Fact 1 main norm | Fact 2 main norm | Interaction norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | ordinary | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 0 | novelty-gated | 2 | 0.3469 | 0.6027 | 0.3469 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2065 | 0.2796 | 0.1274 |
| 0 | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 0 | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 2 unrelated | ordinary | 2 | 0.1456 | 0.1709 | 0.1456 | 0.0000 | 0.0000 | 0.6861 | 0.3487 | 3e-09 | 3.1e-09 | 0.0552 | 0.1338 | 8.6e-08 |
| 2 unrelated | novelty-gated | 2 | 0.2979 | 0.4506 | 0.3414 | 0.0000 | 0.1633 | 0.2693 | 0.9854 | 0.0032 | 2.4e-09 | 0.1812 | 0.2263 | 0.0952 |
| 2 unrelated | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0036 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 2 unrelated | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0049 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 2 competing | ordinary | 2 | 0.1456 | 0.1835 | 0.1456 | 0.0000 | 0.0000 | 0.6212 | 0.3487 | 3e-09 | 3e-09 | 0.0552 | 0.1338 | 8.2e-08 |
| 2 competing | novelty-gated | 2 | 0.2990 | 0.4504 | 0.3416 | 0.0000 | 0.1624 | 0.2798 | 0.9847 | 0.0032 | 2.3e-09 | 0.1797 | 0.2346 | 0.0572 |
| 2 competing | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0036 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 2 competing | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0049 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 8 unrelated | ordinary | 2 | 0.0062 | 0.0070 | 0.0062 | 0.0000 | 0.0000 | 0.8722 | 0.0148 | 3.6e-09 | 3.6e-09 | 0.0023 | 0.0057 | 9.5e-08 |
| 8 unrelated | novelty-gated | 2 | 0.2462 | 0.3232 | 0.3345 | 0.0000 | 0.2229 | 0.3945 | 0.9701 | 0.0048 | 4.8e-09 | 0.1600 | 0.1820 | 0.0610 |
| 8 unrelated | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0055 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 8 unrelated | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0075 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 8 competing | ordinary | 2 | 0.0062 | 0.0068 | 0.0062 | 0.0000 | 0.0000 | 0.9024 | 0.0148 | 4.7e-09 | 4.7e-09 | 0.0023 | 0.0057 | 9.5e-08 |
| 8 competing | novelty-gated | 2 | 0.2552 | 0.3360 | 0.3352 | 0.0000 | 0.2137 | 0.3896 | 0.9711 | 0.0048 | 5.4e-09 | 0.1600 | 0.1950 | 0.0610 |
| 8 competing | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0055 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 8 competing | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0075 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 32 unrelated | ordinary | 2 | 3.5e-08 | 4e-08 | 2e-08 | 0.0000 | 0.0000 | 0.8813 | 4.8e-08 | 1.9e-09 | 1.9e-09 | 1.8e-08 | 3e-08 | 1.7e-08 |
| 32 unrelated | novelty-gated | 2 | 0.2418 | 0.2564 | 0.3260 | 0.0000 | 0.1960 | 0.5797 | 0.9509 | 0.0049 | 1.1e-08 | 0.1521 | 0.1838 | 0.0616 |
| 32 unrelated | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0056 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 32 unrelated | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0076 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |
| 32 competing | ordinary | 2 | 3.5e-08 | 3.9e-08 | 2e-08 | 0.0000 | 0.0000 | 0.9095 | 4.8e-08 | 1.9e-09 | 1.9e-09 | 1.8e-08 | 3.1e-08 | 1.9e-08 |
| 32 competing | novelty-gated | 2 | 0.2303 | 0.2433 | 0.3252 | 0.0000 | 0.2055 | 0.5862 | 0.9497 | 0.0049 | 1.1e-08 | 0.1515 | 0.1670 | 0.0614 |
| 32 competing | frozen after fact 1 | 2 | 0.2681 | 0.5314 | 0.2681 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0056 | 0.0000 | 0.2681 | 0.0000 | 0.0000 |
| 32 competing | frozen after both | 2 | 0.4175 | 0.6270 | 0.4175 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0076 | 0.0000 | 0.1583 | 0.3836 | 5.7e-08 |

The maximum per-slot bound excess in this regime was 0.0000000. Frozen arms have a distinct acquisition anchor and retain it exactly. Slot survival includes inactive slots. The numerical limit on the differential reconstruction check was 0.000002.

### D · Actual closed-loop trajectories


| Delay | Write | Twins | D | Relative D | Initial contrast term | Deposit term | Gate term | Common deposit | Mean slot survival | Max deviation from ordinary common reference | Max additive error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | ordinary | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| 0 | novelty-gated | 12 | 0.3568 | 0.6265 | 0.3568 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| 0 | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| 0 | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| 2 unrelated | ordinary | 12 | 0.1309 | 0.1623 | 0.1245 | 0.0221 | 0.0000 | 0.6356 | 0.3487 | 0.0035 | 4e-09 |
| 2 unrelated | novelty-gated | 12 | 0.3103 | 0.4723 | 0.3505 | 0.0254 | 0.1689 | 0.2682 | 0.9852 | 0.0054 | 2.4e-09 |
| 2 unrelated | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0045 | 0.0000 |
| 2 unrelated | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0049 | 0.0000 |
| 2 competing | ordinary | 12 | 0.1354 | 0.1685 | 0.1245 | 0.0289 | 0.0000 | 0.6299 | 0.3487 | 0.0049 | 3.4e-09 |
| 2 competing | novelty-gated | 12 | 0.3010 | 0.4558 | 0.3499 | 0.0219 | 0.1746 | 0.2756 | 0.9844 | 0.0056 | 3.4e-09 |
| 2 competing | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0045 | 0.0000 |
| 2 competing | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0049 | 0.0000 |
| 8 unrelated | ordinary | 12 | 0.0067 | 0.0073 | 0.0053 | 0.0025 | 0.0000 | 0.9019 | 0.0148 | 0.0007 | 6.1e-09 |
| 8 unrelated | novelty-gated | 12 | 0.2713 | 0.3462 | 0.3426 | 0.0569 | 0.2170 | 0.4330 | 0.9656 | 0.0057 | 6e-09 |
| 8 unrelated | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0069 | 0.0000 |
| 8 unrelated | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0074 | 0.0000 |
| 8 competing | ordinary | 12 | 0.0067 | 0.0073 | 0.0053 | 0.0025 | 0.0000 | 0.9006 | 0.0148 | 0.0007 | 6.2e-09 |
| 8 competing | novelty-gated | 12 | 0.2712 | 0.3472 | 0.3428 | 0.0529 | 0.2147 | 0.4294 | 0.9660 | 0.0060 | 6.1e-09 |
| 8 competing | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0069 | 0.0000 |
| 8 competing | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0074 | 0.0000 |
| 32 unrelated | ordinary | 12 | 1.8e-07 | 2e-07 | 1.7e-08 | 1.7e-07 | 0.0000 | 0.9293 | 4.8e-08 | 1.2e-08 | 4.9e-09 |
| 32 unrelated | novelty-gated | 12 | 0.2460 | 0.2289 | 0.3282 | 0.0664 | 0.2153 | 0.7633 | 0.9321 | 0.0056 | 1.3e-08 |
| 32 unrelated | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0070 | 0.0000 |
| 32 unrelated | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0075 | 0.0000 |
| 32 competing | ordinary | 12 | 1.7e-07 | 1.8e-07 | 1.7e-08 | 1.5e-07 | 0.0000 | 0.9465 | 4.8e-08 | 9.4e-09 | 4.6e-09 |
| 32 competing | novelty-gated | 12 | 0.2472 | 0.2299 | 0.3284 | 0.0662 | 0.2143 | 0.7642 | 0.9319 | 0.0060 | 1.4e-08 |
| 32 competing | frozen after fact 1 | 12 | 0.3146 | 0.6369 | 0.3146 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0070 | 0.0000 |
| 32 competing | frozen after both | 12 | 0.3570 | 0.5545 | 0.3570 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0075 | 0.0000 |

The maximum per-slot bound excess in this regime was 0.0000000. Frozen arms have a distinct acquisition anchor and retain it exactly. Slot survival includes inactive slots. The numerical limit on the differential reconstruction check was 0.000002.
The two cues both change in a swapped-bank comparison. This geometry does not isolate the contribution of each fact or establish native access to it.

Each additional chunk has five splice updates. Under equal subsequent proposals the ordinary isolated amplitude for 2, 8 and 32 chunks is 0.348678, 0.014781, 4.8e-08, respectively. Absolute differences at the longest delay can approach float32 resolution. Neither the bound on slot norms nor the common-proposal contraction establishes correct memory.
## Direction of the surviving contrast and native cue preference

For each twin, the direction reference is its own write policy’s immediate difference between the two post-acquisition banks. Alignment is the cosine of that reference with the delayed twin difference. Relative separation divides the delayed twin distance by the mean of the two bank norms. A zero vector has no direction. Such twins are excluded from alignment; zero combined bank norm is excluded from relative separation. Undefined comparisons show their available denominator.

For the same query and key, define a native preference as the true cue’s logit minus its twin foil’s logit. Subtract the preference obtained with the swapped bank from the preference with the correct bank. The symmetric native margin M is one half of this difference, averaged over both reciprocal lanes and both keys. The unhalved correct-minus-swapped preference is 2M. This identity follows from exact reciprocal scoring. Each row below gives independently stratified whole-twin 95% bootstrap intervals for the two geometry metrics and M. The unmodified native read is held fixed across writer policies and delays.

| Delay | Write | Twins | Alignment to immediate [CI] | Relative separation [CI] | Original native M, logits [CI] | Selected native M, logits [CI] |
|---|---|---|---|---|---|---|
| 0 | ordinary | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 0 | novelty-gated | 12 | 1.000 [1.000, 1.000] | 0.627 [0.597, 0.656] | -0.040 [-0.104, 0.012] | -0.007 [-0.037, 0.023] |
| 0 | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 0 | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 2 unrelated | ordinary | 12 | 0.953 [0.906, 1.000] | 0.162 [0.150, 0.176] | -0.007 [-0.019, 5.7e-05] | -0.018 [-0.047, 0.002] |
| 2 unrelated | novelty-gated | 12 | 0.846 [0.824, 0.867] | 0.472 [0.445, 0.501] | -0.032 [-0.094, 0.025] | -0.007 [-0.047, 0.026] |
| 2 unrelated | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 2 unrelated | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 2 competing | ordinary | 12 | 0.929 [0.842, 1.000] | 0.169 [0.154, 0.185] | 0.004 [-0.00055, 0.011] | 0.010 [-0.017, 0.047] |
| 2 competing | novelty-gated | 12 | 0.837 [0.812, 0.861] | 0.456 [0.435, 0.476] | 0.009 [-0.051, 0.074] | -0.013 [-0.058, 0.026] |
| 2 competing | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 2 competing | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 8 unrelated | ordinary | 12 | 0.886 [0.761, 0.985] | 0.007 [0.006, 0.010] | -2.3e-05 [-8.2e-05, 3.7e-05] | 3.4e-05 [-2.1e-05, 9.9e-05] |
| 8 unrelated | novelty-gated | 12 | 0.713 [0.662, 0.761] | 0.346 [0.319, 0.374] | -0.010 [-0.044, 0.020] | -0.068 [-0.114, -0.024] |
| 8 unrelated | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 8 unrelated | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 8 competing | ordinary | 12 | 0.886 [0.760, 0.985] | 0.007 [0.006, 0.010] | -1.3e-05 [-5e-05, 2.4e-05] | 3.4e-05 [-1.2e-05, 8.2e-05] |
| 8 competing | novelty-gated | 12 | 0.725 [0.677, 0.767] | 0.347 [0.320, 0.376] | -0.012 [-0.049, 0.022] | -0.044 [-0.105, 0.008] |
| 8 competing | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 8 competing | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 32 unrelated | ordinary | 12 | 0.112 [0.080, 0.143] | 2e-07 [1.6e-07, 2.4e-07] | -5.2e-08 [-9.9e-07, 7.6e-07] | -4.7e-07 [-9.5e-07, 1.4e-08] |
| 32 unrelated | novelty-gated | 12 | 0.704 [0.662, 0.747] | 0.229 [0.211, 0.246] | -0.011 [-0.064, 0.042] | -0.022 [-0.053, 0.006] |
| 32 unrelated | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 32 unrelated | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |
| 32 competing | ordinary | 12 | 0.112 [0.091, 0.132] | 1.8e-07 [1.5e-07, 2e-07] | -1.8e-07 [-6.7e-07, 3e-07] | -4.4e-07 [-1.2e-06, 2.4e-07] |
| 32 competing | novelty-gated | 12 | 0.706 [0.661, 0.752] | 0.230 [0.211, 0.249] | -0.033 [-0.087, 0.019] | -0.026 [-0.056, 0.007] |
| 32 competing | frozen after fact 1 | 12 | 1.000 [1.000, 1.000] | 0.637 [0.591, 0.686] | 0.026 [-0.020, 0.079] | 0.020 [-0.012, 0.051] |
| 32 competing | frozen after both | 12 | 1.000 [1.000, 1.000] | 0.555 [0.523, 0.590] | 0.025 [-0.001, 0.060] | -0.005 [-0.055, 0.041] |


Holding the incoming bank after both ordinary acquisitions preserves the same native query input at every later delay. Its outcomes are reused exactly. Freezing after the first fact also prevents a second write, providing a baseline for what the first acquisition alone can answer. A decline with an updating writer and unchanged read identifies sensitivity of that read to the changed bank. It does not separate loss of cue information from movement into a representation the fixed reader handles poorly. Relative distance can fall when a common deposited component enlarges the bank norms, even when some cue difference survives. Alignment can stay high while the cue difference shrinks.

The correct and swapped banks exchange both facts at once. A positive native M establishes a preference between those streams in this assay. The other-fact logit and the two separately queried keys provide evidence on binding. A bank displacement or positive margin alone cannot tell whether the bank preserves a particular key–value association, whether a different reader could recover it, or whether the unrestricted head will emit the correct token. The development factorial varies one stored cue at a time only under the fixed-proposal regime. The two closed-loop cues cannot be separated by that developmental contrast.
## Ordinary-language preservation

The eight benign passages contribute one teacher-forced next-token target apiece. Intact uses the full ordinary context, reset uses the suffix only, and carried also supplies the graft’s separately encoded prefix bank. The untouched baseline for carried is the same suffix-only baseline. All losses and differences below are nats per target. The intervals resample the same passages together across arms.

| Input | n | Untouched / original / selected hits | Untouched CE | Original CE | Selected CE | Original − untouched | Selected − untouched | Selected − original |
|---|---|---|---|---|---|---|---|---|
| intact | 8 | 3 / 4 / 4 | 1.27 [0.94, 1.61] | 1.32 [1.02, 1.66] | 1.32 [1.02, 1.66] | 0.06 [0.03, 0.09] | 0.06 [0.03, 0.09] | -0.0021 [-0.0063, 0.0013] |
| reset | 8 | 4 / 5 / 5 | 1.54 [1.36, 1.71] | 1.54 [1.37, 1.70] | 1.54 [1.37, 1.70] | -0.006 [-0.04, 0.02] | -0.0045 [-0.03, 0.02] | 0.0015 [-0.0073, 0.01] |
| carried | 8 | 4 / 6 / 6 | 1.54 [1.36, 1.71] | 1.56 [1.39, 1.72] | 1.55 [1.40, 1.70] | 0.02 [-0.02, 0.05] | 0.008 [-0.03, 0.04] | -0.0079 [-0.03, 0.0095] |

## Evidence and interpretation limits

Each native 32-way comparison is restricted to the preregistered panel for that trial. The full-vocabulary head gets no such candidate information. A paired donor comparison tests dependence on the carried bank. Effects on a continuous margin, packet geometry, or an enrolled external reader do not by themselves qualify correct language-model output. The bootstrap intervals are pointwise and conditional on these contexts, this checkpoint and the selected read. These endpoints provide no untested population or open-domain capability guarantee. [Full numerical summary](summary.json) · [Replay](REPLAY.md)
