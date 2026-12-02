# Native associative memory v2.0

**PARTIAL at human review.** On two panels of synthetic facts with unseen item identities, a 512 KiB matrix causally supported immediate recall through frozen Qwen’s native head after a genuine context reset. Swapping the recipient’s matrix for its twin’s or zeroing it removed every immediate unrestricted hit on the single- and two-fact tasks in both panels and seeds. At four facts the donor matrix still contained two unchanged bindings. The first unmet criterion was unrestricted accuracy at zero delay. At delay 32 exact recall declined further. [Preregistered decision](PREREGISTRATION.md) · [Raw qualification and independent recount](results/seal_recount.json)

## Immediate native answers

Each panel contains 16 independent groups, each tested with both assignments. The same groups are scored for both optimizer seeds. All columns below count exact hits. The last column is the paired 95% interval, in percentage points, for correct minus swapped unrestricted accuracy on single facts. The interval for correct minus zero is identical there.

| Panel | Seed | Single among 32 | Single full vocabulary | Crossed among 32 | Crossed full vocabulary | Single full gain, 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| A | 201 | 24/32 | 11/32 | 48/64 | 19/64 | +18.75 to +53.13 |
| A | 202 | 27/32 | 9/32 | 54/64 | 18/64 | +12.50 to +43.75 |
| B | 201 | 32/32 | 14/32 | 64/64 | 24/64 | +31.25 to +56.25 |
| B | 202 | 32/32 | 15/32 | 63/64 | 26/64 | +31.25 to +62.50 |

A zero matrix and disabled memory each scored 1/32 restricted single-fact hits in every panel and seed. Swapped matrices scored 0/32. The four-cell crossed interaction averaged 7.34–8.51 logits across the four panel/seed cells, with all lower paired bounds positive. The two assignments contained the same item words. Which item was stored at the queried key changed the native answer. The intervals are pointwise and conditional on the fixed grammars and item pools. [All paired controls, geometry and intervals](QUALIFICATION.md)

## Against intact Qwen and replay

The first four groups on each panel received matched baseline forwards. Intact Qwen and equal-byte token replay produced the same scores because the entire history fit in the replay buffer. The table gives unrestricted hits on **these same four groups**, rather than comparing the baseline subset with the 16-group primary endpoint. Each baseline is shared across seeds.

| Panel and load | New matrix, seed 201 | New matrix, seed 202 | Historical correct bank | Intact Qwen | Equal-byte replay |
|---|---:|---:|---:|---:|---:|
| A, single | 3/8 | 3/8 | 0/8 | 7/8 | 7/8 |
| A, crossed | 5/16 | 4/16 | 0/16 | 13/16 | 13/16 |
| B, single | 4/8 | 5/8 | 0/8 | 8/8 | 8/8 |
| B, crossed | 8/16 | 8/16 | 0/16 | 13/16 | 13/16 |

Both supervised stages together took 57.18 wall minutes on eight logical CPUs and peaked at 18.124 GiB measured resident memory. Live uncached associative requests took 7.94–9.47 seconds on four timed examples, with one measurement per method and case. The reciprocal assignments, candidates, and controls are public. The unrestricted winner and log partition were saved for each trial. An independent recount cannot rerank the unarchived vocabulary columns. [Resource report](COSTS.md) · [Raw trial predictions](results/seal/qualification.jsonl)

## Retention and scope

After 32 intervening chunks, the correct matrix yielded 0–3 unrestricted crossed answers per 64 trials across the eight panel/seed/interference cells. It still ranked 13–32 items correctly among the 32 candidates. The mean crossed interaction remained positive in every cell, ranging from 3.10 to 3.94 logits. The remaining binding signal was too weak for reliable unrestricted production. This design does not separately identify the contribution of address overlap, state rescaling or readout direction to the delayed decline. The short ordinary-language check met its .25-nat noninferiority limit on both panels and both seeds. It used eight ordinary next-token targets per panel. [Delay, capacity and language records](QUALIFICATION.md)

The candidates shared the same input positions, matrix size, curriculum and training budget. The selected arm uses **bounded additive writes and a query-gated read**. It won the preregistered development selection over the delta-rule arms. The held-out decision applies to this complete arm on these panels. The untrained initializer already achieved 8/16 unrestricted development answers, and qualification did not include a sealed untrained arm. The effect of providing a correct matrix is established here. The contribution of training to that gain needs a separate comparison. [Ablations](DEVELOPMENT.md) · [Immutable selection](SELECTION.md)

The fact identifier occupies a fixed early position, the value ends the fact chunk, and each answer is one ordinary token. Target identities and templates were disjoint across training, development and the two holdouts. The study does not establish free-form fact extraction, long-term robustness, an open-domain accuracy gain or an advantage over ordinary replay. At this state budget the short replay histories fit in full. [Deployment and baselines](RUNTIME.md) · [Measured resource costs](COSTS.md)

## Provenance and review

The preregistration was published at `e1de99bd2e3beafb1bc88610db5567fcabe26a41`. The selected checkpoint hashes and development predictions were published at `e8f378f2c76a9e714507ff688c22e0e8d50763e2` before evaluation. Local checkpoints contain the newly trained interface. The original GGUF and historical adapter remained frozen. The supplemental audit preserves 206 training CE reconstruction discrepancies in 512 updates, with maximum absolute difference 0.000073 nats. The independent development decision used the archived native predictions. [Training discrepancy audit](TRAINING_RECONCILIATION.md) · [Verified commands and test scope](VERIFICATION.md)

Human review precedes any new experiment. A fresh, paired comparison of an initialized and trained interface, at immediate and delayed recall, would distinguish the gains from native feature alignment and training. This release contains no such evaluation.
