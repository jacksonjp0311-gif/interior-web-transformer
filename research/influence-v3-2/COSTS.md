# v3.2.0 · Resource and provenance report

One serial offline campaign completed under the [registered guard](guard32.py) with exit code zero. The [supervisor](results/seal/resource.json) recorded **5,574.329 seconds elapsed**, 30,420.65625 aggregate CPU seconds including supervision, 29,941.53125 Windows job CPU seconds, eight logical CPUs and a peak working set of 22,007,861,248 bytes (20.50 GiB). Output occupied 11,342,924 bytes before the final receipt. Limits were 16,200 seconds, 48 GiB working set and 1 GiB of output. Unused time was left unused after Stage 1 failed. No conditional stage ran. Tokenization, software fixtures, packaging and portable recount are excluded from native runtime.

| Item | Bytes | Scope |
|---|---:|---|
| Frozen active bank and metadata | 515,636 | Persistent per stream, up to 61 ordinal slots |
| Header and quarantine bitmap | 16 | Persistent per stream |
| Checksum | 32 | Persistent per stream |
| **Serialized state** | **515,684** | Each matched reader |
| Cursor | 1 | Temporary generation state |
| State including cursor | 515,685 | Under 515,964 |
| Structural stopping metadata | 0 additional | Reads existing membership |
| Frozen Cholesky factor | 16,777,216 | Shared static candidate tensor |
| Historical v3.0 controller | 8,232 | Shared per seed in that control |
| Dequantized output head | 2,034,237,440 | Shared runtime |

The historical loader reports 524,288 bytes for the earlier graft. The active-set payload size was measured from the carried serialized bytes. Process memory also covers the GGUF runtime, Qwen, shared fits, temporary covariance and vocabulary arrays, current prefixes, comparison copies, evaluator-only captures and scratch. Scratch keys reuse current-prefix computations only. No benchmark latency advantage is inferred from the ordered [batch timing report](results/seal/costs.json). Cost includes controls and diagnostics, and the candidate reuses verified v2.5 comparator predictions. Unlike the original linear blend, contrast requires additional projections, triangular solves, dense vocabulary reductions and a next-ordinal validity check.

## Integrity

| Local input | SHA-256 |
|---|---|
| Qwen3.6-35B-A3B Q4 | `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7` |
| Frozen graft | `c63c3d5aa72f6f6dc964585b8876d6024cab8b4c44eb1cb045f8b40477378cc9` |
| Controller 201 | `6f32f7410f78ded202472940f7309e56eeeabceb22ced7623286f050d948165a` |
| Controller 202 | `3b2ee940594a251299f51d34d5a72b450fff14059c4884f4821378679ffa7c12` |
| Derived fp32 factor | `62c247b131d931bd202e424db7b72c8615b2bc8ca87f7e7efbff0435dec57ef3` |

[Input books and controller hashes](results/seal/freeze.json) · [Inherited fits and software](results/seal/environment.json) · [Native loader and model](results/seal/runtime_resource.json) · [Reset receipt](results/seal/reset.json) · [Shared metric](results/seal/metric.json) · [Progress](results/seal/progress.jsonl) · [Evidence SHA-256](evidence_sha256.json)

All **524 software tests** passed in 22 isolated suites. [Research packages](results/fixture_totals.json) contributed 329 tests including 20 v3.2 fixtures. [Earlier evidence](results/older.json) contributed 195. The fixtures cover software behavior separately from qualification. The public package includes synthetic inputs, raw predictions and numerical receipts. Private model files, hidden-state vectors and machine-specific paths are excluded.
