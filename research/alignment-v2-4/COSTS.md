# v2.4 compute, memory and request times

## Process-tree resources

The 2 closed stage receipts account for **8,582.032 wall seconds (143.03 minutes)**, 49,595.797 CPU seconds and a sampled peak of **23.522 GiB**. The registered limits were 8 logical CPUs, 48 GiB of resident memory, 1 GiB of private output and 25,200 combined wall seconds.

| Stage | Wall s | CPU s | Peak bytes | Peak GiB | Cumulative output bytes | Wall ceiling s |
|---|---|---|---|---|---|---|
| fit | 1,508.500 | 7,630.172 | 22,694,842,368 | 21.136 | 43,247,868 | 10,800 |
| seal | 7,073.532 | 41,965.625 | 25,256,890,368 | 23.522 | 86,635,319 | 14,400 |

The supervisor samples the process tree. Very brief peaks can occur between samples. The cumulative byte count covers private worker outputs before writing each guard receipt. Offline recounts and editorial work run outside the native stage budget. [Fit guard](results/fit/resource.json) · [Seal guard](results/seal/resource.json)

## Frozen runtime and state size

| Stage | Runtime path | Calls | Lanes | Token positions or head vectors | Wall s |
|---|---|---|---|---|---|
| fit | current_chunk_features | 34 | 192 | 1,324 | 437.908 |
| fit | current_store_first_block | 336 | 1,016 | 5,208 | 72.434 |
| fit | native_context | 2 | 2 | 10 | 12.968 |
| fit | native_head | 1,231 | 12,316 | 12,316 | 235.328 |
| fit | reset_disabled_query | 2 | 2 | 20 | 17.500 |
| fit | reset_reference_native_full | 1 | 1 | 10 | 13.141 |
| seal | current_chunk_features | 76 | 358 | 3,186 | 927.903 |
| seal | current_store_first_block | 284 | 798 | 4,366 | 65.083 |
| seal | native_context | 70 | 874 | 60,342 | 4,278.516 |
| seal | native_head | 2,840 | 84,216 | 84,216 | 839.762 |
| seal | reset_disabled_query | 2 | 2 | 20 | 16.282 |
| seal | reset_reference_native_full | 1 | 1 | 10 | 12.390 |

Runtime paths can overlap, including native head work inside joined-context forwards. Only the supervisor wall totals cover the complete native stages. [Fit counters](results/fit/runtime_resource.json) · [Seal counters](results/seal/runtime_resource.json)

The per-stream fp32 map takes 2,048 × 62 × 4 = 507,904 bytes. Its 62 × 62 inverse covariance takes 15,376 bytes. Together they use **523,280 bytes** of the 524,288-byte allowance. Shared vocabulary rows, gate and backbone weights, optimizer state, study caches and live scratch space also affect resident memory. The numerical stream stores no target IDs or text.

| Stage | Shared fp32 head bytes | Head load s | Added fp64 geometry bytes | Geometry setup s | Joint B/C inputs | Joint encoding s | A diagnosis s |
|---|---|---|---|---|---|---|---|
| fit | 2,034,237,440 | 0.969 | 4,070,461,440 | 0.807 | 508 | 489.039 | 0.000 |
| seal | 2,034,237,440 | 0.953 | 4,070,461,440 | 0.757 | 332 | 224.368 | 25.698 |

The shared fp64 effective head and row norms serve C and offline measurement. Standalone B uses only the observed rows of the existing fp32 head. The joint path constructs B, generates and checks C, and evaluates both through the actual native head. Its input count includes any self-contained C calls. The monitor and qualification harness reuses previously observed current chunks across methods. [Geometry derivation](MATH.md) · [Fit STORE accounting](results/fit/store_resource.json) · [Seal STORE accounting](results/seal/store_resource.json)

## Development and shared parameters

The development worker recorded **SELECTED** after 1,232.890 s inside the fitter. It completed 448 optimizer updates across 224 paired seed/batch calls. These calls took 590.828 s including any newly required feature and geometry work. They logged 2,688 native factual answers and 896 ordinary-language targets. The monitoring and selection archive contains 6,720 trial rows and 640 language rows. Rows count repeated observations across methods and conditions.

| Method | Frozen interface parameters per fit | Trainable scalars per fit | Seed 201 updates | Seed 202 updates |
|---|---|---|---|---|
| A | 399,401 | 0 | 0 | 0 |
| B_direct | 399,401 | 0 | 0 | 0 |
| B_gate | 399,401 | 2 | 112 | 112 |
| C_direct | 399,401 | 0 | 0 | 0 |
| C_gate | 399,401 | 2 | 112 | 112 |

The frozen interface count includes the inherited readout and writer. It excludes the shared Qwen backbone, buffers and transient optimizer allocations. Each learned gate uses two global fp32 scalars. A and both direct blends receive zero optimizer updates. [Parameter record](results/fit/optimizer_protocol.json) · [Training rows](results/fit/training.jsonl.gz) · [Selection](results/fit/selection.json)

## Sealed measurement scope

The qualification summary recorded **FULL** in 6,326.578 s within the scorer. It archived 20,160 reader trials across 280 timed cells, 1,280 ordinary-language observations, and 432 matched reference queries. The extensions completed all 384 trial rows and both failed qualification. The release decision is **PARTIAL**. [Qualification summary](results/seal/summary.json) · [Extension decision](results/seal/extension.json)

| Arm | Panel/seed/task cells | Factual queries | Instrumented s |
|---|---|---|---|
| A | 56 | 4,032 | 560.325 |
| B_direct | 56 | 4,032 | 496.656 |
| B_gate | 56 | 4,032 | 282.685 |
| C_direct | 56 | 4,032 | 288.178 |
| C_gate | 56 | 4,032 | 278.999 |

Cell times include diagnostic counterfactuals, paired prediction logging, state reconstruction and any first fills of shared frozen features. Earlier methods can pay setup costs reused later. These totals characterize the measurement procedure. Use the separate uncached table for request latency.

| Reference | Batches | Lanes | Unique inputs summed within batches | Native hits on archived pairs | Batched s | Payload bytes, range |
|---|---|---|---|---|---|---|
| intact | 28 | 432 | 432 | 236 | 2,098.219 | 20–808 |
| replay | 28 | 432 | 432 | 236 | 2,101.560 | 523,280 |

Each panel contributes the first 12 contexts immediately and first four at each delay and interference type. Both assignments and all relevant queries enter each reference. The scorer reprocessed the joined history with Qwen for each reference method, deduplicating identical inputs within that method and batch. The two reference methods returned identical recorded scores on every archived matched pair. Their timings include history assembly and native passes. [Raw timing and prediction rows](results/seal/qualification.jsonl.gz)

## Matched uncached requests

The timing stage recorded **complete** for 28 method/case observations. Each method ran once on the first group in each panel for one and two facts, using seed 201. The order was reversed between fact counts. Timings start with resident weights and, where used, a resident effective matrix. Each method recomputes the required chunk features.

| Method | Requests | Native hits | STORE s, range | READ s, range | Total s, range | Retained bytes, range |
|---|---|---|---|---|---|---|
| A | 4 | 4 | 0.1512–0.3301 | 7.7933–8.1622 | 8.1234–8.3420 | 523,280 |
| B_direct | 4 | 4 | 0.1669–0.3469 | 8.1069–8.1480 | 8.2780–8.4949 | 523,280 |
| B_gate | 4 | 4 | 0.1578–0.3634 | 7.9291–8.0675 | 8.2060–8.2926 | 523,280 |
| C_direct | 4 | 4 | 2.3354–5.1827 | 7.9806–8.7875 | 11.1229–13.2614 | 523,280 |
| C_gate | 4 | 4 | 2.1206–5.0318 | 7.9165–8.4505 | 10.0370–13.4822 | 523,280 |
| intact | 4 | 3 | 0.0000–0.0001 | 9.8798–11.3008 | 9.8799–11.3009 | 20–40 |
| replay | 4 | 3 | 0.0001–0.0002 | 9.7500–10.9811 | 9.7502–10.9812 | 523,280 |

These requests needed 20–40 bytes of compact uint32 history. Replay used an eight-byte header in a 523,280-byte ring and retained the entire history. Intact and replay both recompute the full joined context at READ. The C paths include solver and numerical verification at STORE. The B paths look up and normalize only the observed row. These four requests per method give limited precision. The study measured CPU requests with no warm history cache. GPU speed, service throughput, energy and monetary costs remain unmeasured. [Live timings](results/seal/live_costs.json)

## Environment

Fit used Windows AMD64, Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4 and 8 Torch threads. Deterministic algorithms were enabled. [Environment](results/fit/environment.json)

Seal used Windows AMD64, Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4 and 8 Torch threads. Deterministic algorithms were enabled. [Environment](results/seal/environment.json)
