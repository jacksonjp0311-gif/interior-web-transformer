# v1.7 resource report

One local CPU worker ran at a time. The aggregate model budget was 3,600 elapsed seconds. Each worker used up to eight logical CPUs and a 48 GiB memory limit. One shared 1 GiB output ceiling covered timing logs, diagnostics and private checkpoint files as well as public scores. [Guard](guard17.py) · [Study protocol](PROTOCOL.md)

| Worker | Status | Wall s | CPU s | Peak GiB | Qwen forwards | Prompt token positions | Task positions/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Development | complete | 313.625 | 1701.969 | 12.648 | 20 | 1882 | 6.653 |
| Native | complete | 895.219 | 5112.672 | 14.442 | 61 | 4568 | 5.286 |
| Audit | complete | 326.703 | 1502.672 | 12.464 | 18 | 1828 | 6.151 |

Total guarded wall time was **1535.547 seconds (25.59 minutes)**, with 8317.313 sampled CPU seconds and a maximum measured working set of 14.442 GiB. Completed forward counters recorded 8,278 prompt token positions, including repeated counterfactuals. Task positions per second count positions in all packed Qwen forwards after checkpoint loading, divided by task time including measurement and bookkeeping. These rates apply to this scoring workload. The run did not measure interactive generation throughput or a production latency advantage. [Development receipt](development/resource.json) · [Native receipt](native/resource.json) · [Historical audit receipt](audit/resource.json)

The persistent float32 bank is 64 × 2,048 × 4 = 524,288 bytes per stream in all seven configurations, including the plain recurrent baseline. Each fitted alternative has 16 float32 coefficients (64 bytes) shared across streams. The quantized base and original splice weights are frozen. Research overhead includes per-prefix bank tensors, packed evaluation arms, intermediate features and CPU dequantization. These transient allocations are represented in the process memory measurement. [Writer implementation](BRIDGE.md)

Numerical verification, Git operations, local tokenization and documentation ran outside the guarded model workers. Replay of unrestricted recall uses the archived global argmax and log partition. The public candidate columns allow direct reconstruction of 32-way ranks and scores. [Replay](REPLAY.md)
