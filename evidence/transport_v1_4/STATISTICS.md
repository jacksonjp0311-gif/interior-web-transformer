# Statistical results, v1.4.0

All 32 candidate IDs have independent labeled reference examples for the enrolled readers. The logit and Jacobian lenses use Qwen's vocabulary matrix. Exact counts always refer to top-1 in the named output scope. Each input replication contributes 32 keyed lanes per domain from 16 matched contexts and shares one frozen model fit. Values in brackets are pointwise 95% percentile intervals. Only the two separate replications determine a gate. [Protocol](PROTOCOL.md) · [Machine-readable distributions, intervals and decisions](summary.json)

## Positive controls

The first normalized-deposit reader passed in both replications and domains, and the original copy-grammar ridge recovered 48/64 correct cues with 0/64 after swapping. On the keyed panel, applying a separately enrolled reader to the accumulated final bank recovered 56/64 familiar cues with 1/64 swapped, and 64/64 unseen cues with 0/64 swapped. Strong discrimination persisted across all five bank observations. The earliest replicated loss on the bank-to-first-read path was the comparison with the first query injection, in both domains. These stage measurements use different representations and readers.

| Rep. | Original-grammar ridge, own / donor / zero of 32 | Familiar first normalized deposit, of 32 | Unseen first normalized deposit, of 32 |
|---|---:|---:|---:|
| A | 24 / 0 / 1 | 26 / 0 / 1 | 32 / 0 / 1 |
| B | 24 / 0 / 1 | 29 / 0 / 1 | 32 / 0 / 1 |

The first column uses an independently sampled copy grammar and the historical ridge. The other columns use the keyed histories and enrolled reader on the isolated first deposit. [Original control rows](positive_predictions.jsonl) · [Keyed rows](writer_predictions.jsonl)

## Familiar cue margins after every write and at the fixed query

Each interval uses the actual own-bank observations. The margin M is half of the difference in twin preferences. The two-choice measure gives half credit for ties. D is the mean twin Euclidean distance in the corresponding representation. Exact hits list own, donor and zero in that order. The enrolled query readers measure the vector added by the packet read (inj) or the residual immediately after that read (res).

| Stage | Rep. | M [CI] | Two-choice % [CI] | 32-way hits, own / donor / zero | D | Strong |
|---|---|---:|---:|---:|---:|---|
| first | A | 2.454 [2.093, 2.774] | 100.00 [100.00, 100.00] | 26 / 0 / 1 | 0.0502 | Pass |
| first | B | 2.748 [2.347, 3.127] | 100.00 [100.00, 100.00] | 29 / 0 / 1 | 0.0523 | Pass |
| bank1 | A | 2.453 [2.092, 2.772] | 100.00 [100.00, 100.00] | 26 / 0 / 1 | 0.0362 | Pass |
| bank1 | B | 2.751 [2.350, 3.130] | 100.00 [100.00, 100.00] | 29 / 0 / 1 | 0.0377 | Pass |
| bank2 | A | 2.607 [2.250, 2.937] | 96.88 [90.62, 100.00] | 26 / 1 / 1 | 0.0262 | Pass |
| bank2 | B | 2.884 [2.477, 3.267] | 100.00 [100.00, 100.00] | 30 / 0 / 1 | 0.0271 | Pass |
| bank3 | A | 2.492 [2.157, 2.800] | 100.00 [100.00, 100.00] | 29 / 0 / 1 | 0.0212 | Pass |
| bank3 | B | 2.837 [2.428, 3.223] | 100.00 [100.00, 100.00] | 30 / 0 / 1 | 0.0219 | Pass |
| bank4 | A | 2.458 [2.130, 2.761] | 96.88 [90.62, 100.00] | 28 / 1 / 1 | 0.0192 | Pass |
| bank4 | B | 3.048 [2.616, 3.459] | 100.00 [100.00, 100.00] | 29 / 0 / 1 | 0.0199 | Pass |
| bank5 | A | 2.573 [2.223, 2.933] | 96.88 [90.62, 100.00] | 28 / 1 / 1 | 0.0322 | Pass |
| bank5 | B | 3.280 [2.841, 3.699] | 100.00 [100.00, 100.00] | 28 / 0 / 1 | 0.0333 | Pass |
| inj1 | A | 0.335 [0.036, 0.648] | 56.25 [40.62, 71.88] | 9 / 2 / 1 | 0.0010 | Fail |
| inj1 | B | 0.179 [-0.023, 0.393] | 62.50 [53.12, 75.00] | 7 / 0 / 1 | 0.0009 | Fail |
| inj3 | A | -0.205 [-0.546, 0.029] | 46.88 [34.38, 59.38] | 5 / 2 / 1 | 0.0043 | Fail |
| inj3 | B | 0.222 [-0.004, 0.566] | 56.25 [50.00, 65.62] | 6 / 0 / 1 | 0.0033 | Fail |
| inj5 | A | 0.336 [-0.122, 0.775] | 68.75 [50.00, 84.38] | 13 / 2 / 1 | 0.0007 | Fail |
| inj5 | B | 0.341 [0.060, 0.657] | 65.62 [56.25, 78.12] | 11 / 1 / 1 | 0.0007 | Pass |
| res1 | A | 0.335 [0.036, 0.648] | 56.25 [40.62, 71.88] | 9 / 2 / 1 | 0.0010 | Fail |
| res1 | B | 0.179 [-0.023, 0.393] | 62.50 [53.12, 75.00] | 7 / 0 / 1 | 0.0009 | Fail |
| res3 | A | -0.214 [-0.618, 0.101] | 43.75 [28.12, 59.38] | 2 / 2 / 1 | 0.0094 | Fail |
| res3 | B | 0.093 [-0.250, 0.517] | 46.88 [34.38, 59.38] | 3 / 1 / 1 | 0.0072 | Fail |
| res5 | A | -0.180 [-0.587, 0.177] | 46.88 [31.25, 62.50] | 3 / 3 / 1 | 0.0491 | Fail |
| res5 | B | -0.014 [-0.392, 0.372] | 50.00 [37.50, 62.50] | 2 / 1 / 1 | 0.0367 | Fail |

### Familiar controlled stage contrasts

A positive difference is an earlier-minus-later decline in balanced two-choice accuracy. Each edge is reported regardless of its gate outcome. A change of calibrated reader, feature units or score basis can change discrimination at an edge. Residual-to-native edges also change to Qwen's vocabulary head. [Edge definitions and uncertainty](PROTOCOL.md)

| Earlier → later | A difference, pp [CI] | B difference, pp [CI] | Replicated decline |
|---|---:|---:|---|
| first → bank1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank1 → bank2 | 3.12 [0.00, 9.38] | 0.00 [0.00, 0.00] | FAIL |
| bank2 → bank3 | -3.12 [-9.38, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank3 → bank4 | 3.12 [0.00, 9.38] | 0.00 [0.00, 0.00] | FAIL |
| bank4 → bank5 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank5 → inj1 | 40.62 [25.00, 59.38] | 37.50 [25.00, 46.88] | PASS |
| inj1 → res1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| res1 → native | 6.25 [-9.38, 21.88] | 12.50 [3.12, 25.00] | FAIL |
| inj3 → res3 | 3.12 [-6.25, 12.50] | 9.38 [0.00, 18.75] | FAIL |
| inj5 → res5 | 21.88 [6.25, 40.62] | 15.62 [0.00, 34.38] | FAIL |
| res3 → native | -6.25 [-21.88, 9.38] | -3.12 [-15.62, 9.38] | FAIL |
| res5 → native | -3.12 [-18.75, 12.50] | 0.00 [-12.50, 12.50] | FAIL |
| res1 → res3 | 12.50 [-3.12, 28.12] | 15.62 [6.25, 28.12] | FAIL |
| res3 → res5 | -3.12 [-12.50, 6.25] | -3.12 [-12.50, 6.25] | FAIL |

### Familiar lens and native recall

The ordinary logit lens and anchored Jacobian lens score all vocabulary IDs at the same query position and fixed layer. Site 5 is primary. Intact and reset are standalone Qwen controls. Unrestricted winners can fall outside the 32 candidates. The two accuracy scopes are separate. Counts below pool 64 lanes for compactness. [Per-replication outcomes and paired contrasts](summary.json)

| Method | A M [CI] | B M [CI] | Pooled restricted own / donor / zero | Pooled full own / donor / zero |
|---|---:|---:|---:|---:|
| logit1 | 8.5e-05 [-3e-05, 0.0002] | -1.9e-05 [-0.0001, 8.4e-05] | 2 / 2 / 2 | 0 / 0 / 0 |
| logit3 | 0.0001 [-9.7e-05, 0.0005] | -0.0002 [-0.0006, 4.4e-05] | 2 / 2 / 2 | 0 / 0 / 0 |
| logit5 | 0.0029 [-0.0007, 0.0066] | -0.0040 [-0.0105, 0.0009] | 2 / 2 / 2 | 0 / 0 / 0 |
| jac1 | 0.0002 [-0.0007, 0.0012] | 4.3e-06 [-0.0005, 0.0005] | 2 / 2 / 2 | 0 / 0 / 0 |
| jac3 | 0.0014 [-0.0037, 0.0063] | -0.0010 [-0.0043, 0.0022] | 2 / 2 / 2 | 0 / 0 / 0 |
| jac5 | 0.0067 [-0.0029, 0.0150] | -0.0010 [-0.0058, 0.0034] | 2 / 2 / 2 | 0 / 0 / 0 |
| native | -0.0019 [-0.0141, 0.0074] | -0.0044 [-0.0121, 0.0018] | 2 / 2 / 2 | 0 / 0 / 0 |
| intact | 4.4794 [3.6721, 5.2195] | 4.7417 [3.9777, 5.4301] | 53 | 47 |
| reset | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 2 | 0 |

## Unseen cue margins after every write and at the fixed query

Each interval uses the actual own-bank observations. The margin M is half of the difference in twin preferences. The two-choice measure gives half credit for ties. D is the mean twin Euclidean distance in the corresponding representation. Exact hits list own, donor and zero in that order. The enrolled query readers measure the vector added by the packet read (inj) or the residual immediately after that read (res).

| Stage | Rep. | M [CI] | Two-choice % [CI] | 32-way hits, own / donor / zero | D | Strong |
|---|---|---:|---:|---:|---:|---|
| first | A | 3.836 [3.571, 4.130] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0756 | Pass |
| first | B | 4.383 [4.067, 4.691] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0787 | Pass |
| bank1 | A | 3.835 [3.570, 4.130] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0545 | Pass |
| bank1 | B | 4.385 [4.068, 4.693] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0568 | Pass |
| bank2 | A | 3.966 [3.690, 4.296] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0387 | Pass |
| bank2 | B | 4.343 [4.035, 4.650] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0395 | Pass |
| bank3 | A | 3.980 [3.684, 4.335] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0308 | Pass |
| bank3 | B | 4.320 [4.030, 4.621] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0312 | Pass |
| bank4 | A | 3.892 [3.598, 4.236] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0273 | Pass |
| bank4 | B | 4.343 [4.090, 4.608] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0275 | Pass |
| bank5 | A | 4.019 [3.810, 4.241] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0484 | Pass |
| bank5 | B | 4.696 [4.510, 4.884] | 100.00 [100.00, 100.00] | 32 / 0 / 1 | 0.0473 | Pass |
| inj1 | A | 0.698 [0.407, 1.020] | 78.12 [65.62, 90.62] | 13 / 1 / 1 | 0.0010 | Pass |
| inj1 | B | 0.551 [0.433, 0.687] | 78.12 [65.62, 90.62] | 10 / 1 / 1 | 0.0011 | Pass |
| inj3 | A | 0.089 [-0.012, 0.224] | 56.25 [40.62, 71.88] | 7 / 1 / 1 | 0.0031 | Fail |
| inj3 | B | 0.288 [0.088, 0.546] | 75.00 [62.50, 87.50] | 8 / 0 / 1 | 0.0037 | Pass |
| inj5 | A | 0.640 [0.206, 1.134] | 62.50 [50.00, 75.00] | 11 / 0 / 1 | 0.0008 | Fail |
| inj5 | B | 0.785 [0.400, 1.248] | 78.12 [65.62, 90.62] | 12 / 1 / 1 | 0.0009 | Pass |
| res1 | A | 0.698 [0.407, 1.020] | 78.12 [65.62, 90.62] | 13 / 1 / 1 | 0.0010 | Pass |
| res1 | B | 0.551 [0.433, 0.687] | 78.12 [65.62, 90.62] | 10 / 1 / 1 | 0.0011 | Pass |
| res3 | A | 0.121 [-0.030, 0.320] | 65.62 [50.00, 81.25] | 2 / 0 / 1 | 0.0069 | Fail |
| res3 | B | 0.278 [0.099, 0.536] | 59.38 [46.88, 71.88] | 3 / 1 / 1 | 0.0080 | Fail |
| res5 | A | 0.132 [-0.001, 0.392] | 59.38 [46.88, 71.88] | 3 / 1 / 1 | 0.0314 | Fail |
| res5 | B | 0.271 [0.012, 0.633] | 59.38 [46.88, 71.88] | 6 / 2 / 1 | 0.0403 | Fail |

### Unseen controlled stage contrasts

A positive difference is an earlier-minus-later decline in balanced two-choice accuracy. Each edge is reported regardless of its gate outcome. A change of calibrated reader, feature units or score basis can change discrimination at an edge. Residual-to-native edges also change to Qwen's vocabulary head. [Edge definitions and uncertainty](PROTOCOL.md)

| Earlier → later | A difference, pp [CI] | B difference, pp [CI] | Replicated decline |
|---|---:|---:|---|
| first → bank1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank1 → bank2 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank2 → bank3 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank3 → bank4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank4 → bank5 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| bank5 → inj1 | 21.88 [9.38, 34.38] | 21.88 [9.38, 34.38] | PASS |
| inj1 → res1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | FAIL |
| res1 → native | 28.12 [15.62, 40.62] | 25.00 [12.50, 37.50] | PASS |
| inj3 → res3 | -9.38 [-31.25, 12.50] | 15.62 [6.25, 28.12] | FAIL |
| inj5 → res5 | 3.12 [-6.25, 12.50] | 18.75 [-3.12, 40.62] | FAIL |
| res3 → native | 15.62 [0.00, 31.25] | 6.25 [-6.25, 18.75] | FAIL |
| res5 → native | 9.38 [-3.12, 21.88] | 6.25 [-6.25, 18.75] | FAIL |
| res1 → res3 | 12.50 [0.00, 25.00] | 18.75 [3.12, 37.50] | FAIL |
| res3 → res5 | 6.25 [-12.50, 21.88] | 0.00 [-9.38, 9.38] | FAIL |

### Unseen lens and native recall

The ordinary logit lens and anchored Jacobian lens score all vocabulary IDs at the same query position and fixed layer. Site 5 is primary. Intact and reset are standalone Qwen controls. Unrestricted winners can fall outside the 32 candidates. The two accuracy scopes are separate. Counts below pool 64 lanes for compactness. [Per-replication outcomes and paired contrasts](summary.json)

| Method | A M [CI] | B M [CI] | Pooled restricted own / donor / zero | Pooled full own / donor / zero |
|---|---:|---:|---:|---:|
| logit1 | -5.5e-06 [-5.7e-05, 3.6e-05] | 2.6e-05 [-3.1e-05, 8.3e-05] | 2 / 2 / 2 | 0 / 0 / 0 |
| logit3 | 4.6e-05 [-0.0001, 0.0002] | -6.4e-05 [-0.0002, 4e-05] | 2 / 2 / 2 | 0 / 0 / 0 |
| logit5 | -0.0009 [-0.0039, 0.0019] | 0.0047 [0.0010, 0.0093] | 2 / 2 / 2 | 0 / 0 / 0 |
| jac1 | -5.2e-05 [-0.0005, 0.0005] | 3.3e-05 [-0.0006, 0.0007] | 2 / 2 / 2 | 0 / 0 / 0 |
| jac3 | -0.0011 [-0.0042, 0.0019] | 0.0014 [-0.0012, 0.0044] | 2 / 2 / 2 | 0 / 0 / 0 |
| jac5 | 0.0047 [-0.0019, 0.0117] | 0.0075 [-0.0017, 0.0176] | 2 / 2 / 2 | 0 / 0 / 0 |
| native | 0.0084 [0.0018, 0.0164] | -0.0002 [-0.0143, 0.0132] | 2 / 2 / 2 | 0 / 0 / 0 |
| intact | 8.8121 [7.8734, 9.7067] | 8.8568 [7.8529, 9.9188] | 59 | 9 |
| reset | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 2 | 0 |

Changing the incoming bank moved native logits, although it never changed the unrestricted winning ID within a twin. The mean paired own-minus-swapped true-cue shift was −0.00194 and −0.00445 logits in the familiar replications. On unseen cues it was +0.00842 [0.00184, 0.01636] in A and −0.00018 [−0.01430, 0.01318] in B. The continuous direction gate failed to replicate in both domains. A negative or inconclusive true-cue effect can coexist with a measurable counterfactual change in other logits. [All native effect distributions](summary.json)

## Fidelity on held counterfactuals

NRMSE is the root squared error divided by the root measured squared delta across all 32 candidate logits and all relevant lanes. Cosine uses the same stacked vectors without centering. The held-side-state clamp transports only a residual perturbation in the zero-bank query. Natural bank swaps or zeroing also change the packet side state. Calibration has four held identities in one independent reference context per replication and domain, so it supplies no within-replication context interval. Evaluation pairs lanes within each of 16 independent contexts. [Calibrated fits and held-context vectors](calibration.json) · [All errors, raw magnitudes and interval endpoints](summary.json)

| Domain | Site | Rep. | Calibration clamp NRMSE / cosine | Evaluation clamp NRMSE [CI] | Evaluation clamp cosine [CI] | Evaluation natural NRMSE / cosine |
|---|---:|---|---:|---:|---:|---:|
| familiar | 1 | A | 1.442 / 0.637 | 1.443 [1.442, 1.444] | 0.638 [0.637, 0.639] | 0.692 / 0.937 |
| familiar | 1 | B | 1.309 / 0.670 | 1.308 [1.308, 1.309] | 0.670 [0.669, 0.671] | 0.729 / 0.893 |
| familiar | 3 | A | 0.722 / 0.880 | 0.682 [0.673, 0.690] | 0.886 [0.885, 0.888] | 0.482 / 0.886 |
| familiar | 3 | B | 0.699 / 0.882 | 0.684 [0.674, 0.696] | 0.885 [0.883, 0.886] | 0.491 / 0.880 |
| familiar | 5 | A | 0.946 / 0.712 | 0.960 [0.952, 0.969] | 0.702 [0.697, 0.708] | 0.960 / 0.702 |
| familiar | 5 | B | 0.971 / 0.698 | 0.970 [0.958, 0.980] | 0.699 [0.693, 0.707] | 0.970 / 0.699 |
| unseen | 1 | A | 0.897 / 0.669 | 0.899 [0.898, 0.900] | 0.669 [0.668, 0.669] | 0.768 / 0.891 |
| unseen | 1 | B | 0.968 / 0.591 | 0.970 [0.969, 0.971] | 0.591 [0.591, 0.591] | 0.791 / 0.828 |
| unseen | 3 | A | 0.493 / 0.876 | 0.500 [0.496, 0.504] | 0.871 [0.869, 0.874] | 0.480 / 0.938 |
| unseen | 3 | B | 0.500 / 0.876 | 0.496 [0.495, 0.498] | 0.879 [0.879, 0.880] | 0.488 / 0.926 |
| unseen | 5 | A | 1.065 / 0.710 | 1.074 [1.066, 1.083] | 0.704 [0.698, 0.709] | 1.076 / 0.703 |
| unseen | 5 | B | 1.297 / 0.642 | 1.269 [1.253, 1.283] | 0.656 [0.648, 0.664] | 1.269 / 0.656 |

No site passed both the held-reference and evaluation controlled fidelity gates in both replications for either domain. At the primary fifth site, pooled controlled NRMSE and cosine were 0.965 and 0.701 for familiar cues, and 1.168 and 0.679 for unseen cues. The fixed Jacobian-lens evidence therefore leaves output-relevant transport unresolved. The actual native logits and the external enrolled readers remain separately interpretable. [Qualification decisions](GATES.md)

## Searching across three sites

The following entries count an exact candidate winner at any one of sites 1, 3 or 5 in the correct-bank condition. Each permutation reassigns whole ordered cue pairs among the same contexts before repeating the identical search. The shuffled expected rate and its central 95% range are false-hit calibrations. The p-value uses the plus-one rule. Evaluating three sites provides no fixed-site or unrestricted recall credit. [All donor and zero searches, continuous midranks and permutation results](summary.json)

| Domain | Method | Rep. | Any-site hits / 32 | Shuffled expected % [range] | p |
|---|---|---|---:|---:|---:|
| familiar | logit | A | 3 | 9.38 [9.38, 9.38] | 1 |
| familiar | logit | B | 3 | 9.38 [9.38, 9.38] | 1 |
| familiar | jac | A | 1 | 3.12 [3.12, 3.12] | 1 |
| familiar | jac | B | 1 | 3.12 [3.12, 3.12] | 1 |
| unseen | logit | A | 3 | 9.38 [9.38, 9.38] | 1 |
| unseen | logit | B | 2 | 6.25 [6.25, 6.25] | 1 |
| unseen | jac | A | 3 | 9.38 [9.38, 9.38] | 1 |
| unseen | jac | B | 2 | 6.25 [6.25, 6.25] | 1 |

All eight correct-bank search cells achieved exactly their respective shuffled expected top-one detection rates. The degenerate ranges arise with balanced labels and a search whose winning candidate sets give the same hit count under the tested pair permutations. A window hit on these streams offers no measured advantage over that shuffled control.

## Independent arithmetic check

An independent lane-level recount reproduced **3,063** estimated means, both confidence-interval endpoints and all five distribution quantiles for each. It reconstructed **540** fidelity point estimates from the 32 archived candidate deltas and replayed **72** permutation summaries across the 20,000 pair-identity shuffles. These checks used saved observations. [Raw scores](writer_predictions.jsonl) · [Replay](REPLAY.md)
