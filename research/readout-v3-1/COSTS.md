# v3.1.0 · Resource and provenance report

One guarded offline CPU campaign completed with exit code 0. The [supervisor](results/seal/resource.json) recorded 5,148.687 seconds elapsed, 27,295.203125 aggregate CPU seconds including supervision, 26,884.375 Windows job CPU seconds, eight logical CPUs and a peak working set of 22,032,617,472 bytes (20.52 GiB). Campaign output before its final receipt was 6,398,161 bytes. Limits were 16,200 seconds elapsed, 48 GiB and 1 GiB of output. Tokenization, packaging, portable analysis and tests fall outside the native run.

| Resource | Bytes | Scope |
|---|---:|---|
| Active numerical bank and its metadata | 515,636 | Persistent per stream, 61 ordinal slots |
| Header and quarantine bitmap | 16 | Persistent per stream |
| Integrity checksum | 32 | Persistent per stream |
| **Serialized state** | **515,684** | Both matched arms |
| Generation cursor | 1 | Temporary per active query |
| Total including cursor | 515,685 | Below the inherited 515,964-byte limit |
| Controller tensors | 8,232 | Shared per v3.0 seed |
| Dequantized output matrix | 2,034,237,440 | Shared CPU runtime |

The inherited runtime’s `historical_state_bytes` describes the original graft. The [measured carried payload](results/seal/freeze.json) is the serialized active-set stream. Shared Qwen weights, frozen readers, temporary linear solves, current prefixes, the evaluator’s copies of alternative states and offline caches are outside that payload. They contribute to process memory. No allocator-size or compression advantage is claimed. The one-byte cursor measures the ordinal and stop flag. Normal generation also needs its current output prefix.

[Batch timings and scratch counts](results/seal/costs.json) are ordered, with common current computations reused across arms. They include evaluation overhead and cannot establish a latency advantage. [Progress](results/seal/progress.jsonl) · [Reset](results/seal/reset.json) · [Native runtime and loader hashes](results/seal/runtime_resource.json) · [Inherited fit hashes and software versions](results/seal/environment.json) · [Frozen v3.0 controllers](results/seal/freeze.json) · [Archive SHA-256](evidence_sha256.json)

| Local asset | SHA-256 |
|---|---|
| Qwen3.6-35B-A3B Q4 | `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7` |
| Frozen adapter | `c63c3d5aa72f6f6dc964585b8876d6024cab8b4c44eb1cb045f8b40477378cc9` |
| Controller 201 | `6f32f7410f78ded202472940f7309e56eeeabceb22ced7623286f050d948165a` |
| Controller 202 | `3b2ee940594a251299f51d34d5a72b450fff14059c4884f4821378679ffa7c12` |

All 504 software fixtures passed across 21 separately discovered suites, comprising [309 research tests](results/fixture_totals.json) including 18 new tests, and [195 historical evidence tests](results/older.json). The first draft of a new fixture paired different marker grammars and compared unused nonmember ridge diagnostics across wrappers. The final registered fixture uses the same grammar and compares the actual inactive emissions. No native panels were run during fixture development. Tests cover software behavior. The native qualification remains HOLD.
