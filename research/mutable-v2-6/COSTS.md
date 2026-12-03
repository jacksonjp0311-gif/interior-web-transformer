# State and measured resources

## What persists

One [packed bank](bank26.py) holds 61 active columns. Its fixed allocation is **515,636 bytes** even when empty. The 515,084 fp32 payload bytes cover 62 address and 2,049 output coordinates per ordinal. Metadata occupies 552 bytes, including 488 digest bytes, 61 ordinal bytes, one occupancy byte and two padding bytes. Length and insertion order are implicit. There is no persistent covariance, factorization, clock, replay or answer table. The fresh one-byte cursor brings the payload plus cursor to 515,637, leaving 327 bytes below the v2.5 bank ceiling.

The byte ceiling applies to the stream payload. It excludes interpreter objects, transient transaction copies, query prefixes, activations and numerical solver workspace. Each interface also uses 2,571,016 shared address/index bytes and 28,672 shared selector bytes in addition to the inherited B_gate and base model. The worker materialized a 2,034,237,440-byte shared fp32 output head from the local frozen Q4 checkpoint. The separate token replay control allocated exactly 515,636 bytes including its header. It used at most 980 bytes of token payload in this comparison. [State proof and computational complexity](MATH.md)

## One worker

[Supervisor receipt](results/seal/resource.json) · [Native counters](results/seal/runtime_resource.json) · [Uncached timing and shared prefixes](results/seal/resources.json) · [Progress](results/seal/progress.jsonl)

The offline job ran for 3,495.719 seconds (58.26 minutes), using 19,130.14 CPU seconds with eight logical CPUs. Peak sampled working set was 21,070,372,864 bytes (19.623 GiB). The campaign contained 2,247,778 bytes before the final supervisor receipt. Limits were six hours, 48 GiB and 1 GiB of outputs. No training took place. Context reset, both candidate and comparator measurements, native history baselines and the conditional extension share that wall time. Setup, tokenization, software tests and subsequent archive checks are outside it.

Each uncached measurement used three STOREs followed by queries 0, 1 and 0 on the same bank. Three queries took 17.328, 13.000, 16.641 and 16.719 seconds in A/201, A/202, B/201 and B/202. Combined STORE times were recorded as 0, 16, 16 and 16 milliseconds. The first measurement is below the resolution of this wall clock. These are single triplets. The intact/replay reference batches shared forwards and took 495.797 and 508.031 seconds for 20 cases per panel. Batched arm timings reuse independent current-prefix computations, so execution order affects the charges. They cannot estimate a speedup.

## Dual solve and conditioning

Median microseconds for the fp64 dual solve including the value product, after one warmup and 20 repetitions on each of two assignments. The headers count presented singleton facts. Transaction validation, membership, address construction, head and decoding are outside this microbenchmark.

| Panel / seed | 1 | 8 | 16 | 32 | 48 | 61 |
|---|---:|---:|---:|---:|---:|---:|
| A/201 | 67.8 | 101.5 | 128.2 | 221.4 | 194.4 | 276.6 |
| A/202 | 71.0 | 132.0 | 155.4 | 193.8 | 214.8 | 232.1 |
| B/201 | 68.0 | 133.1 | 173.9 | 192.3 | 192.5 | 213.8 |
| B/202 | 67.3 | 114.2 | 151.9 | 171.6 | 178.4 | 218.9 |

At 61 attempted facts A held 59 active columns, B held 61. At these snapshots, numerical rank equalled committed slots. Mean participation ratios by stratum were 30.53, 30.23, 31.58 and 30.84. Across the separately saturated 61-slot rejection snapshots, regularized Gram condition numbers ranged from 14.85 to 16.34. No recorded primary or order-only bank contained a pair at absolute cosine 0.9 or greater. Observed geometry is conditional on admitted columns. These receipts cannot exclude unseen collisions or reconstruct the original embeddings.

[Measured geometry and solve times](results/seal/transactions.jsonl) · [Full-bank alternatives](results/seal/policy.jsonl) · [Recount](results/recount.json)
