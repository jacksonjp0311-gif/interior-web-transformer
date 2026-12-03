# Decision ledger · v2.6.0

Overall **HOLD**. Each row below uses its own panel and frozen seed. The intervals are pointwise, clustered by context or language prompt. The same contexts appear under both seeds. [Full decision](results/seal/decision.json) · [Independent recount](results/recount.json) · [Preregistration](PREREGISTRATION.md)

| Panel / seed | STORE | Query | Revision | Capacity | Active language | Grammar | Composition |
|---|---:|---:|---|---|---|---|---|
| A/201 | 262/266 | 108/109 | PASS | PASS | FAIL | PASS 16/16 | PASS 16/16 |
| A/202 | 262/266 | 108/109 | PASS | PASS | FAIL | PASS 16/16 | PASS 16/16 |
| B/201 | 263/266 | 109/109 | PASS | PASS | FAIL | PASS 16/16 | PASS 14/16 |
| B/202 | 264/266 | 109/109 | PASS | PASS | FAIL | PASS 16/16 | PASS 14/16 |

## Matched end-to-end recall

Latest and unchanged are exact sequence counts. Joint requires every present answer in a bank. Gains are percentage points with 95% intervals against the comparison in the header. Frozen gains here use the latest question. Donor and disabled gains use all positive questions. See the machine-readable decision for target lengths, signed stops, raw winners, separate latest dependence, retention, role and absence checks.

### A/201

| Task | Latest | Unchanged | Joint | vs frozen | vs donor | vs disabled | Gate |
|---|---:|---:|---:|---|---|---|---|
| reverse | 24/24 | 24/24 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| restore | 24/24 | 24/24 | 24/24 | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| repeat | 24/24 | 24/24 | 24/24 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| grow | 24/24 | 24/24 | 24/24 | 87.5 [66.7, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| shrink | 24/24 | 24/24 | 24/24 | 75.0 [54.1, 95.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| relations | 24/24 | 48/48 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delay32 | 24/24 | 24/24 | 24/24 | 75.0 [62.5, 87.5] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delete | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| absent | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |

### A/202

| Task | Latest | Unchanged | Joint | vs frozen | vs donor | vs disabled | Gate |
|---|---:|---:|---:|---|---|---|---|
| reverse | 24/24 | 24/24 | 24/24 | 62.5 [50.0, 75.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| restore | 24/24 | 24/24 | 24/24 | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| repeat | 24/24 | 24/24 | 24/24 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| grow | 24/24 | 24/24 | 24/24 | 75.0 [54.2, 91.7] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| shrink | 24/24 | 24/24 | 24/24 | 83.3 [62.5, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| relations | 24/24 | 48/48 | 24/24 | 62.5 [50.0, 75.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delay32 | 24/24 | 24/24 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delete | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| absent | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |

### B/201

| Task | Latest | Unchanged | Joint | vs frozen | vs donor | vs disabled | Gate |
|---|---:|---:|---:|---|---|---|---|
| reverse | 24/24 | 24/24 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| restore | 24/24 | 24/24 | 24/24 | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| repeat | 24/24 | 24/24 | 24/24 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| grow | 24/24 | 24/24 | 24/24 | 79.2 [58.3, 95.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| shrink | 23/24 | 24/24 | 23/24 | 79.2 [66.7, 91.7] | 97.9 [93.8, 100.0] | 97.9 [93.8, 100.0] | PASS |
| relations | 24/24 | 47/48 | 23/24 | 66.7 [54.2, 79.2] | 98.6 [95.8, 100.0] | 98.6 [95.8, 100.0] | PASS |
| delay32 | 24/24 | 24/24 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delete | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| absent | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |

### B/202

| Task | Latest | Unchanged | Joint | vs frozen | vs donor | vs disabled | Gate |
|---|---:|---:|---:|---|---|---|---|
| reverse | 24/24 | 24/24 | 24/24 | 70.8 [58.3, 83.3] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| restore | 24/24 | 24/24 | 24/24 | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| repeat | 24/24 | 24/24 | 24/24 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| grow | 24/24 | 24/24 | 24/24 | 62.5 [37.5, 83.3] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| shrink | 23/24 | 24/24 | 23/24 | 79.2 [66.7, 91.7] | 97.9 [93.8, 100.0] | 97.9 [93.8, 100.0] | PASS |
| relations | 24/24 | 48/48 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delay32 | 24/24 | 24/24 | 24/24 | 66.7 [54.2, 79.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| delete | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |
| absent | – | 24/24 | 24/24 | – | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | PASS |

## Order alone

Identical multiset, unrelated value held fixed. Both orders must be right for an order pair. Latest gain in percentage points.

| Panel / seed | Active latest | Frozen latest | Active pairs | Frozen pairs | Paired gain |
|---|---:|---:|---:|---:|---|
| A/201 | 24/24 | 8/24 | 12/12 | 0/12 | 66.7 [54.2, 79.2] |
| A/202 | 24/24 | 9/24 | 12/12 | 0/12 | 62.5 [50.0, 75.0] |
| B/201 | 24/24 | 8/24 | 12/12 | 0/12 | 66.7 [54.2, 79.2] |
| B/202 | 24/24 | 8/24 | 12/12 | 0/12 | 66.7 [54.2, 79.2] |

## Ordinary next-token loss

Excess target NLL in nats. The last column is a post-run paired diagnostic of the forced stress difference. It has no role in the gates.

| Panel / seed | Normal routes | Carried | Forced | Forced frozen | Active minus frozen, forced |
|---|---:|---|---|---|---|
| A/201 | 0 | 0.00 [0.00, 0.00] | 71.92 [69.76, 73.97] | 56.45 [47.23, 65.75] | 15.46 [6.15, 24.92] |
| A/202 | 0 | 0.00 [0.00, 0.00] | 60.37 [58.18, 62.44] | 47.72 [37.77, 57.74] | 12.65 [2.70, 22.85] |
| B/201 | 0 | 0.00 [0.00, 0.00] | 70.59 [68.27, 72.86] | 55.74 [46.24, 65.12] | 14.86 [5.92, 23.88] |
| B/202 | 0 | 0.00 [0.00, 0.00] | 59.91 [57.97, 61.85] | 47.48 [37.33, 57.52] | 12.43 [2.67, 22.36] |

## Positive primary misses

Each row lists the attempted write statuses in order. Targets and predictions are token IDs. These are the non-load misses, with all load misses retained in the raw file.

| Panel / seed | Group / assignment / question | Task | Expected | Emitted | Writes |
|---|---|---|---|---|---|
| B/201 | 3/1/2 | relations | [3719] | [13, 198, 12, 2972] | ok ok selector ok |
| B/201 | 11/0/0 | shrink | [4881] | [91983, 3579, 478, 37807] | ok ok selector |
| B/202 | 11/0/0 | shrink | [4881] | [91983, 3579, 478, 37807] | ok ok selector |
