# v2.0 bounded associative memory and native training

Each stream carries a single float32 matrix $S$ of shape 2,048 × 64, or **524,288 bytes**. A query starts with a fresh ordinary Qwen computation. The model receives current chunk tokens and $S$. No past tokens, KV state, recurrent state, external reader, list of possible answers, teacher activation or output-row lookup enters the memory read. Training and scoring may memoize identical frozen current-chunk forwards offline. Replacing this memoization with fresh current-chunk computation gives the same inference inputs. [Memory implementation](memory20.py) · [Frozen runtime](RUNTIME.md)

## Writing a fact

For the current chunk let $e_i$ be its frozen input embedding and $h_i^{(1)}$ its first native block output. The runtime constructs a contextualized lexical feature by adding $0.125h_i^{(1)}$ after matching its RMS magnitude to that of $e_i$. The key feature is always taken at position 1 of a registered chunk, and the value feature at its final position. These positions are fixed by the authored grammar, which supplies no target metadata to the module. The same operation applies to unrelated and competing chunks. The writer requires at least two tokens so its fixed key position exists. All registered store and interference chunks meet this condition. This positional policy limits claims about extraction from free-form text. [Panel generator](panels20.py)

The write key and query key are separately learned. Each combines a shared, seeded, fixed Gaussian projection into 64 dimensions with a distinct rank-16 trainable map, followed by L2 normalization. A full-width value identity path carries the final contextualized lexical feature. A rank-16 learned residual map sees that feature and the contextualized key feature. The value is normalized to Euclidean length at most $\sqrt{2048}$. Both key and value are functions of the current chunk. These transforms are shared across all identities. Their trainable residual corrections start at zero. The keep/write rate is the sigmoid of a learned affine function of the normalized terminal contextualized feature. Its initial bias is 2.2.

For a unit address $k$, the uncapped delta update is $T=S+\beta(v-Sk)k^\top$. Multiplying by $k$ gives $v-Tk=(1-\beta)(v-Sk)$. An arbitrary unit address $j$ changes by $\beta(k^\top j)(v-Sk)$. In the additive ablation the update is $T=S+\beta vk^\top$. Every configuration applies $S'=T\min(1,4\sqrt{2048}/\|T\|_F)$ with a numerical floor for division, so $\|S'\|_F\le4\sqrt{2048}$ for all writes. Capping can rescale reads at orthogonal keys, and the unit-key identities apply before this rescaling. The unit tests cover exact orthogonal retrieval, overlapping and identical keys and finite cap enforcement. [Tensor fixtures](test_memory20.py)

## Reading into the native head

The read vector is $r=Su$, where $u$ is the unit query address. A shared linear map with a rank-16 correction transforms $r$ around an identity path. Divide by $\sqrt{2048}$ and cap the resulting vector’s length at one. The global gain is $2\,\mathrm{sigmoid}(g)$. In the gated read, multiply by a query-conditioned sigmoid computed from the normalized native query residual and $4(\|r\|/\sqrt{2048}-0.5)$. Scale the final vector by the norm of the ordinary query’s final residual $z$ and add it immediately before Qwen's own final RMS normalization and frozen full-vocabulary output head. The maximum intervention norm is $2\|z\|$. A zero bank yields exactly the ordinary residual. This decomposition keeps norm, learned direction and query selectivity separately measurable. The simpler linear bridge retains the common radial safety cap.

| Configuration | Proposal | Write rate | Query-conditioned read |
|---|---|---|---|
| delta-linear | Delta | Learned | Off |
| delta-gated | Delta | Learned | On |
| additive-gated | Additive | Learned | On |
| ungated-write | Delta | Fixed at one | On |

All four variants use the same persistent matrix size and two seeds, 201 and 202. The frozen historical web is an inference comparator on identical streams with the same 524,288 state bytes. It receives zero new optimization steps. Its historical fitting budget differs from the four new alternatives. Intact, reset, zero, reciprocal-donor and same-byte history-replay comparisons use the native head. [Evaluation implementation](qualify20.py)

## Bounded development

Each seed/configuration receives exactly 64 AdamW steps if the shared worker ceiling permits, with learning rate 0.003, weight decay 0.0001 and gradient L2 clip 1. Each step uses two deterministically shuffled training groups, both reciprocal assignments, and every selected stored key. Raw update rows preserve target IDs, both actual candidate score vectors, unrestricted winners, group, assignment, and the correct-bank log partition. The candidate output columns are used only for reporting. The scalar objective is minimized as an additive sum of nonnegative losses, with weights below. [Training and receipts](fit20.py)

| Loss | Weight | Computation |
|---|---:|---|
| Native next-token CE | 1 | Own-bank full-vocabulary negative log probability of the ordinary next-token label. |
| Teacher KL | 0.15 | KL from the untouched ordinary intact teacher to the own-bank full-vocabulary distribution, on the training split only. |
| Donor hinge | 0.4 | Mean positive part of one minus the own-minus-actual-donor logit margin. Both scores use the same recipient target and foil. Unchanged capacity keys are excluded from this hinge. |
| Crossed binding | 0.25 | Mean positive part of one minus the four-cell binding contrast for the two exchanged keys. |
| Key confusion | 0.05 | Mean squared overlap between distinct stored addresses in one assignment. |
| Collateral change | 0.1 | Mean squared change of the existing reads at earlier keys as each new fact is written. |
| Delayed retention | 0.2 | Mean positive drop from the detached immediate to the delayed true-over-foil native margin on matched queries. |
| Ordinary language | 0.5 | Untouched-to-student full-vocabulary KL plus positive excess next-token NLL with a carried bank on two independent ordinary training prompts. |

Steps 1–32 train immediate single facts. Steps 33–48 introduce crossed facts. When both seeds of a variant have yet to clear the single-fact gate together, even-numbered steps of this interval remain on single facts. Steps 49–64 introduce real unrelated and competing writes at 2, 8 and 32 chunks. The final segment interleaves single-fact and crossed training on earlier unmet gates. Four-fact batches occur at every fourth retained step. Consequently each variant exercises the loss for interference or collateral change even after a failed easier measurement. The gate status is recorded as an outcome in its own right. Development data determine this fixed schedule and selection, and never receive gradients.

The development scorer measures single facts at steps 0, 32 and 64, crossed facts at 48 and 64, and ordinary-language preservation at 64. The final candidate ranking first prefers two seeds meeting both full immediate criteria, next prefers two seeds meeting the initial single-fact criterion, and then minimizes the two-seed mean single-fact CE. The initial selection status also requires the ordinary-language threshold in both seeds. Exact ties follow the configuration order in the table. Irrespective of its development score, the top completed candidate is frozen for the prespecified untouched sealed characterization. A prematurely terminated development worker cannot select from an incomplete comparison.

Private step-32, step-48 and final checkpoint files retain the configuration and actual learned tensors. SHA-256 values in the numerical fit/selection receipts permit integrity checking. Replaying optimization requires the pinned private Qwen assets and runtime. Checking reported score differences requires only the archived rows. [Campaign protocol](PROTOCOL.md)
