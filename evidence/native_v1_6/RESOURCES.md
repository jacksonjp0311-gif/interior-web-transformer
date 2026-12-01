# Resource use

Two sequential CPU workers used the local Q4_K_M checkpoint. Each worker was limited to eight logical CPUs, 1,800 elapsed seconds and 48 GiB peak process working set. A shared 1 GiB limit covered all campaign output, including temporary logs and private fitted coefficients. [Preregistration](PROTOCOL.md) · [Supervisor](guard.py)

| Worker | Outcome | Wall seconds | Sampled CPU seconds | Peak process GiB | Stage output bytes at exit |
|---|---|---:|---:|---:|---:|
| Development | complete | 470.110 | 2205.656 | 16.415 | 2,497,189 |
| Qualification | complete | 1609.172 | 9260.344 | 17.093 | 10,429,507 |

Total guarded wall time was **2079.282 seconds** (34.65 minutes). The supervisor sampled process CPU time and peak Windows working set. The qualification supervisor counted 12,927,071 campaign bytes before writing its final receipt. Verification, Git operations and document preparation are outside these worker measurements. [Development receipt](development/resource.json) · [Qualification receipt](qualification/resource.json)

## Cost by stage

| Operation | Elapsed seconds |
|---|---:|
| Development checkpoint loading and verification | 24.61 |
| geometry | 267.76 |
| read development | 143.44 |
| retention isolation | 26.32 |
| Qualification checkpoint loading and verification | 24.11 |
| closed loop qualification | 1577.38 |

Nested timings overlap the corresponding worker total. The release uses the local quantization loader, which materializes weights for CPU math. Packed interventions and reused fixed controls share computation. These timings do not estimate single-query serving latency or the overhead of a deployed graft. No GPU benchmark or whole-model training was performed. [Development timings](development/timings.jsonl) · [Qualification timings](qualification/timings.jsonl)

## Memory per stream and read interface

The float32 bank holds 64 slots of width 2,048, or 524,288 bytes (512 KiB) per stream. Both write policies have that same persistent payload. The fitted query correction uses two four-direction float32 bases (65,536 bytes total) and one 4 × 4 float32 coefficient matrix (64 bytes), shared by all streams. This count excludes allocator overhead and the temporary research instrumentation that retains counterfactuals and model outputs. The reported process peaks include these temporaries and the frozen model. [Read parameterization](READ_INTERFACE.md) · [Retention derivation](RETENTION_MATH.md)
