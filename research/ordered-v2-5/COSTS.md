# Resource accounting

The single guarded CPU campaign used **8,349.3 wall seconds** (139.15 minutes) and 47,995.1 CPU seconds. Peak sampled resident memory was 21.252 GiB. The budget was eight logical CPUs, 25,200 total seconds, 48 GiB of working memory and 1 GiB of campaign files. [Development](results/fit/resource.json) · [Qualification](results/seal/resource.json)

| Stage | Wall s | Ceiling s | CPU s | Peak GiB | Cumulative output bytes |
|---|---:|---:|---:|---:|---:|
| fit | 941.938 | 5400 | 5126.047 | 17.696 | 577,180 |
| seal | 7407.359 | 19800 | 42869.031 | 21.252 | 3,915,808 |

Counts cover the guarded runs through the last sample before each closing receipt. Brief peaks may fall between samples. Offline evidence replay, tokenization, publication and regression tests are separate.

## What crosses a reset

Both ordinal designs carry 515,964 bytes. The 2,048 value rows cost 507,904 bytes, the signed end row 248 bytes, and the packed inverse 7,812 bytes. The query-local uint8 cursor and terminal bit share **one additional transient byte**. No cursor persists across queries. The old v2.4 bank carries 523,280 bytes. In repeated-query measurements its four-step horizon is the evaluation loop. The prefix and output buffers used for free generation are temporary. Neither system stores token history between chunks.

The selected role model has 1,024 fitted scalars, plus fixed folding parameters, 28,672 bytes shared across streams. Ordinal projections, masks and triangle indices occupy a further 2,571,016 shared bytes per core. Both exclude the original model, reader and native head. A packed state is expanded transiently during computation. [Mathematics](MATH.md) · [Selector](SELECTOR.md)

## Uncached requests

One group per panel, seed 201, two stores followed by three queries in order 0, 1, 0. Resident weights. The equality checks compare the first and last answer and the complete bank across the three queries. Timing includes the bank comparison snapshot before the reads. This sample cannot identify a population latency advantage.

| Panel | Two STOREs s | Three READs s | Same repeated answer |
|---|---:|---:|---|
| A | 0.016 | 35.687 | True |
| B | 0.016 | 36.234 | True |

The intact matched histories occupy 56–952 bytes as uint32 IDs. Replay reserved 515,964 bytes including an eight-byte header. All histories fit. The two reference controls shared identical frozen forwards after checking token equality. The combined reference passes took 914.7 s. No independent replay speedup or compression is measured.

## Batching and environment

Windows AMD64, Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, deterministic algorithms with 8 Torch threads. [Environment](results/seal/environment.json) · [Runtime](results/seal/runtime_resource.json)

| Stage | Frozen path | Calls | Lanes | Input positions or head rows | Seconds |
|---|---|---:|---:|---:|---:|
| fit | current_chunk_features | 42 | 446 | 2,995 | 654.187 |
| fit | current_store_first_block | 20 | 96 | 768 | 6.248 |
| fit | native_context | 2 | 2 | 14 | 15.813 |
| fit | native_head | 454 | 12,900 | 12,900 | 150.728 |
| fit | reset_disabled_query | 2 | 2 | 10 | 13.031 |
| fit | reset_reference_native_full | 1 | 1 | 5 | 9.453 |
| seal | current_chunk_features | 192 | 3,815 | 26,180 | 4158.279 |
| seal | current_store_first_block | 65 | 832 | 6,976 | 30.300 |
| seal | native_context | 42 | 162 | 10,846 | 924.633 |
| seal | native_head | 5,680 | 173,314 | 173,314 | 1875.874 |
| seal | reset_disabled_query | 2 | 2 | 10 | 13.422 |
| seal | reset_reference_native_full | 1 | 1 | 5 | 9.422 |

The experiment reuses the frozen representation only for identical current chunks and identical actually generated prefixes within the same split. It computes each stored direction from the incoming fact. Because arms share some forwards, elapsed worker time per arm depends on evaluation order and is unsuitable as a deployment benchmark. The separate uncached requests bypass these tables. [Timing receipts](results/seal/resources.json)
