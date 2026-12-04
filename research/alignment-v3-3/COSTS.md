# v3.3.0 · Resources and provenance

The single offline worker completed in **12,074.093 seconds** (3 h 21 min 14 s). The [supervisor](results/seal/resource.json) recorded 75,125.375 aggregate CPU seconds including supervision, 74,076.625 job CPU seconds, eight logical CPUs and 22,481,793,024 bytes peak working set (20.94 GiB). Output totaled 23,416,361 bytes before the supervisor receipt. Limits were 16,200 seconds, eight logical CPUs, 48 GiB and 1 GiB of output. No conditional worker ran. Book preparation, regression tests, archival recount and packaging are outside the worker budget.

| Item | Bytes | Scope |
|---|---:|---|
| Numerical bank and metadata | 515,636 | Per stream, up to 61 ordinal slots |
| Header and quarantine bitmap | 16 | Per stream |
| Checksum | 32 | Per stream |
| Serialized state | 515,684 | Measured in the freeze receipt |
| Temporary cursor | 1 | No extra stopping metadata |
| **State including cursor** | **515,685** | Ceiling 515,964 |
| Head covariance factor | 16,777,216 | Shared fp32, derived from frozen head |
| Direction map | 24 | Three shared float64 coefficients per fit and seed, cast to 12 bytes of fp32 values on use |
| v3.0 controller | 8,232 | Shared per seed in that arm |
| Dequantized head | 2,034,237,440 | Shared runtime |

Numeric payloads exclude interpreter and container overhead. Peak memory includes evaluator copies of streams, Qwen, vocabulary arrays, development references, current-prefix scratch and the runtime. The loader's legacy 524,288-byte field describes the earlier graft. Only the active-set payload crosses independent queries in this study. No extra per-stream parameters or enrollment.

[Batch timings](results/seal/costs.json) sum to 2,828.10 seconds for B_gate, 1,084.02 for v3.0, 791.92 for contrast, 845.60 for matched raw, 1,357.41 for shuffle and 1,095.39 for tangent. These include matched controls and diagnostics. B_gate runs first, warming the current-prefix cache. Later trials reuse identical generated prefixes and verified accumulated-ridge predictions. The number of distinct continuations differs between arms. These times cannot support a standalone speed comparison. Matched policies require triangular solves, two directional vocabulary projections, five contrast steps per direction, native generation and a structural membership check. The [runtime log](results/seal/runtime_resource.json) counts 317,164 head lanes, 2,970 current-feature lanes and 674 intact-context lanes including reset probes.

## Integrity

| Frozen input | SHA-256 |
|---|---|
| Qwen3.6-35B-A3B Q4 | `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7` |
| Original graft | `c63c3d5aa72f6f6dc964585b8876d6024cab8b4c44eb1cb045f8b40477378cc9` |
| Controller 201 | `6f32f7410f78ded202472940f7309e56eeeabceb22ced7623286f050d948165a` |
| Controller 202 | `3b2ee940594a251299f51d34d5a72b450fff14059c4884f4821378679ffa7c12` |
| Derived Cholesky factor | `62c247b131d931bd202e424db7b72c8615b2bc8ca87f7e7efbff0435dec57ef3` |

[Inherited fit hashes and versions](results/seal/environment.json) · [Freeze](results/freeze.json) · [Reset](results/seal/reset.json) · [Progress](results/seal/progress.jsonl) · [Full evidence manifest](evidence_sha256.json)

All 556 software tests passed in 23 isolated suites. [Research packages](results/fixture_totals.json) contributed 361 including 32 new fixtures. [Earlier evidence](results/older.json) contributed 195. The manifest covers the evidence directory. Git pins implementation, inputs, reports and the public preregistration. Native replay needs the privately held frozen assets. The portable verifier uses only the published records.
