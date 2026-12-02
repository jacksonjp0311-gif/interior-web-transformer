# v2.1 runtime and storage costs

The supervised stages used 3,956.859 wall seconds (65.95 minutes) and 24,610.250 process-tree CPU seconds including the supervisor. Peak measured memory reached 21,501,042,688 bytes (20.024 GiB). The fixed budget allowed 9,000 wall seconds per stage, 18,000 total, eight logical CPUs, 48 GiB memory and 1 GiB combined output. Measurements include loading and preparation. [Guard](guard21.py)

| Stage | Guard status | Logical CPUs | Wall s | CPU s | Peak bytes | Cumulative output bytes before receipt |
|---|---|---|---|---|---|---|
| Development | complete | 8 | 1,774.031 | 10,551.000 | 20,766,060,544 | 142,574,077 |
| Qualification | complete | 8 | 2,182.828 | 14,059.250 | 21,501,042,688 | 170,066,865 |

The guard samples combined resident working sets and tracks individual process peaks where provided. It can miss shorter peaks between samples. The recorded campaign size includes private checkpoints, training outputs and logs. [Development guard receipt](results/fit/resource.json) · [Qualification guard receipt](results/seal/resource.json)

## Native work by path

| Stage | Path | Calls | Lanes or head vectors | Token positions or head vectors | Wall s |
|---|---|---|---|---|---|
| Development | current_chunk_features | 20 | 91 | 673 | 256.858 |
| Development | current_store_first_block | 43 | 304 | 1,568 | 11.957 |
| Development | native_context | 11 | 194 | 3,530 | 324.812 |
| Development | native_head | 1675 | 32,412 | 32,412 | 453.446 |
| Development | reset_disabled_query | 2 | 2 | 20 | 17.110 |
| Development | reset_reference_native_full | 1 | 1 | 10 | 11.421 |
| Qualification | current_chunk_features | 30 | 107 | 856 | 405.590 |
| Qualification | current_store_first_block | 93 | 338 | 1,738 | 21.519 |
| Qualification | native_context | 50 | 130 | 7,762 | 1,049.112 |
| Qualification | native_head | 1358 | 21,104 | 21,104 | 340.116 |
| Qualification | reset_disabled_query | 2 | 2 | 20 | 18.563 |
| Qualification | reset_reference_native_full | 1 | 1 | 10 | 12.859 |

One reusable fp32 native vocabulary matrix occupied 2,034,237,440 bytes in each process. The pinned GGUF occupied 20,419,565,568 bytes on disk. These differ from the per-stream numerical state and from peak physical memory. Every available runtime receipt reports zero native parameters requiring gradients. The training optimizer received only the new memory module parameters. [Development runtime](results/fit/runtime_resource.json) · [Qualification runtime](results/seal/runtime_resource.json)

The first-layer STORE and full decoder paths have different numbers of operations per position. Native-head counts use the number of residual vectors scored. Runtime instrumentation excludes time outside each named method. Private teacher and current-chunk feature caches facilitate preparation and evaluation. Their allocations and autograd intermediates count toward the guard peak. Runtime-method times and optimizer-step times can overlap.

## Matched optimization

The fit receipt records 1,792 per-arm optimizer updates across 16 writer, readout and seed combinations. It contains 896 grouped optimizer calls and 10,752 synthetic target observations summed across arms. Each arm completed between 112 and 112 updates. Measured grouped update intervals sum to 807.265 seconds. Joint intervals include multiple arms sharing a frozen native-head batch. They overlap runtime path measurements. [Training receipt](results/fit/training.jsonl.gz)

The persistent fp32 payload allowance is 524,288 bytes per stream. The original additive arm allocates 524,288 bytes. Additive 62 and selective 62 allocate 507,904 bytes. Ridge 62 allocates 523,280 bytes including the inverse covariance. Input histories, checkpoints, fixed model weights, allocator overhead and training activations have different storage lifetimes. [State layout and measured fixture](MATH.md)

## Single-stream timing

The live benchmark returned **complete**, with 20 completed method/case observations. It used the selected fit for seed 201 and group zero in each panel. For one- and two-fact inputs, five methods received the same assignment-zero history and query. Each method ran once per case in a single lane. The frozen weights were already resident; there were no extra timed-benchmark warmups. No cross-request history cache was used by the fitted associative methods. [Live receipt](results/seal/live_costs.json) · [Timing implementation](secondary21.py)

| Panel | Facts | Method | STORE ms | READ ms | Total ms | Retained bytes | Native hit |
|---|---|---|---|---|---|---|---|
| A | 1 | selected | 209.426 | 9,684.778 | 9,894.205 | 523,280 | no |
| A | 1 | v20_trained | 146.657 | 9,831.131 | 9,977.787 | 524,288 | no |
| A | 1 | v20_initialized | 186.255 | 9,288.246 | 9,474.502 | 524,288 | no |
| A | 1 | intact | 0.041 | 11,296.106 | 11,296.147 | 20 | yes |
| A | 1 | replay | 0.212 | 12,388.040 | 12,388.252 | 523,280 | yes |
| A | 2 | replay | 0.084 | 13,057.395 | 13,057.479 | 523,280 | no |
| A | 2 | intact | 0.033 | 12,878.639 | 12,878.672 | 40 | no |
| A | 2 | v20_initialized | 349.551 | 9,836.386 | 10,185.938 | 524,288 | no |
| A | 2 | v20_trained | 335.105 | 8,937.441 | 9,272.546 | 524,288 | no |
| A | 2 | selected | 295.890 | 8,953.058 | 9,248.947 | 523,280 | no |
| B | 1 | selected | 177.407 | 8,650.162 | 8,827.569 | 523,280 | no |
| B | 1 | v20_trained | 191.336 | 8,819.118 | 9,010.454 | 524,288 | no |
| B | 1 | v20_initialized | 204.548 | 8,796.454 | 9,001.002 | 524,288 | no |
| B | 1 | intact | 0.038 | 12,134.632 | 12,134.670 | 20 | yes |
| B | 1 | replay | 0.085 | 11,795.706 | 11,795.792 | 523,280 | yes |
| B | 2 | replay | 0.083 | 13,841.052 | 13,841.135 | 523,280 | yes |
| B | 2 | intact | 0.043 | 13,685.707 | 13,685.750 | 40 | yes |
| B | 2 | v20_initialized | 388.979 | 8,762.094 | 9,151.073 | 524,288 | no |
| B | 2 | v20_trained | 351.771 | 8,592.311 | 8,944.082 | 524,288 | no |
| B | 2 | selected | 432.231 | 9,029.213 | 9,461.444 | 523,280 | no |

The raw-intact comparator saves a uint32 token vector and reprocesses its entire history. The equal-byte replay comparator allocates a token ring matching the selected state size, including its eight-byte header. V2.0 uses a 524,288-byte associative matrix. Live timings measure the two ordinary-context arms separately. Their token inputs can be identical for these short histories. Method order reverses on the second task. These few observations do not estimate production latency or offer an accuracy-matched speedup.

## Reproduction

The archived environment was Windows AMD64, Python 3.12.10, PyTorch 2.15.0+cpu and NumPy 2.5.4. PyTorch used 8 intra-op threads and 1 inter-op thread. Deterministic algorithms were enabled: True. [Development environment](results/fit/environment.json) · [Qualification environment](results/seal/environment.json)
