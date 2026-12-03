# State, compute and test scope

## Serialized stream

| Component | Bytes |
|---|---:|
| 61 fp32 addresses and augmented values | 515,084 |
| Digests, ordinals, occupancy and padding | 552 |
| Version, seed and quarantine | 16 |
| SHA-256 integrity digest | 32 |
| **Total** | **515,684** |
| Temporary query cursor | 1 |

The 515,964-byte ceiling leaves 279 bytes with the cursor counted. At 61 slots, a stream can hold 61 singletons or 15 four-token records and one singleton. None of the latter's value IDs are present as a list in deployment. Numerical value columns are designed to reveal token identity and provide no confidentiality.

Each seed has 8,232 shared controller bytes, including the 2,048-coordinate calibrated axis, two normalization constants and eight learned fp32 scalars. The inherited address core uses 2,571,016 shared projection, mask and indexing bytes. The parser grammar, model, historical comparator, interpreter objects, transient fp64 workspace, write copy, forward activations and evaluation-only scratch are outside the stream ceiling. The frozen fp32 head cache alone occupies 2,034,237,440 bytes. [Interface](INTERFACE.md) · [State proof](../mutable-v2-6/MATH.md)

## Guarded CPU campaign

| Segment | Wall seconds | CPU seconds | Peak sampled bytes |
|---|---:|---:|---:|
| [Calibration through startup failure](results/seal/resource.json) | 373.562 | 1,702.891 | 19,404,673,024 |
| [Frozen continuation](results/resume/resource.json) | 4,972.203 | 25,570.594 | 22,270,238,720 |

Total 5,345.765 wall seconds (89.10 minutes), 27,273.484 CPU seconds and 20.741 GiB peak sampled working set. At most eight logical CPUs. The final guard reported 4,953,032 campaign bytes before its last receipt. Calibration and integration remained under the 16,200-second allowance, 48 GiB sampled memory and 1 GiB output ceiling. The Stage 3 reserve remained unused. [Startup correction](CONTINUATION.md)

Aggregate historical and fresh bank-building times were 78.076 and 87.898 seconds. They include the frozen comparator, diagnostic dictionary, transactions, geometry and setup. Candidate generation plus answer-effect audit took 1,029.707 and 1,031.308 seconds. The accumulated comparator took 308.571 and 344.832 seconds after prefix reuse. Empty and disabled controls took 625.569 and 616.144 seconds. These offline batch timings share current query work and include different instrumentation. They cannot establish per-request latency or a speed advantage. The separate practical update-cost, restart and equal-budget comparison stage was blocked. [Batch costs](results/resume/costs.json) · [Native timing](results/resume/runtime_resource.json)

## Verification

Before fitting, 27 software tests passed. After the startup correction a new regression verified the unchanged evaluation suffix and distinct class aliases. All 28 current tests and 263 inherited tests passed in separate package interpreters, [291 tests across 11 packages](results/fixture_totals.json). The 29-file [numerical manifest](evidence_sha256.json) includes the unsuccessful process, frozen selection and evaluation receipts. The output hashes of eight inherited files and the two selected private controllers were checked locally. This verifies identity, not independent reproduction of a fit on another host. No controller or backbone weights are included.
