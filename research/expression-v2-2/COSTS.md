# v2.2 CPU, storage and language measurements

The 2 completed guard receipts account for 4,023.500 wall seconds (67.06 min), 23,829.766 process-tree CPU seconds and a peak sampled resident memory of 19.399 GiB. The campaign had eight logical CPUs, a 48 GiB resident limit, 1 GiB private-output limit and a 21,600-second combined wall limit. Development had 12,600 seconds and qualification 9,000, each including a final 45-second shutdown allowance. At the last guard observation cumulative private outputs occupied 114,379,174 bytes. The guard receipts include loading, caching and initialization. Short-lived peaks between resource samples can be missed.

| Stage | Guard status | Wall seconds | CPU seconds | Peak bytes | Peak GiB | Cumulative output bytes before receipt |
|---|---|---|---|---|---|---|
| fit | complete | 2,121.719 | 12,489.234 | 19,628,216,320 | 18.280 | 97,054,735 |
| seal | complete | 1,901.781 | 11,340.531 | 20,829,495,296 | 19.399 | 114,379,174 |

[Development guard](results/fit/resource.json) · [Qualification guard](results/seal/resource.json)

## Native forwards

| Stage | Runtime path | Calls | Lanes or vectors | Token positions or head vectors | Wall seconds |
|---|---|---|---|---|---|
| fit | current_chunk_features | 36 | 204 | 1,428 | 420.861 |
| fit | current_store_first_block | 98 | 656 | 3,408 | 24.905 |
| fit | native_context | 32 | 410 | 7,290 | 732.048 |
| fit | native_head | 1,264 | 34,621 | 34,621 | 357.590 |
| fit | reset_disabled_query | 2 | 2 | 20 | 16.265 |
| fit | reset_reference_native_full | 1 | 1 | 10 | 12.016 |
| seal | current_chunk_features | 40 | 198 | 1,416 | 471.094 |
| seal | current_store_first_block | 134 | 652 | 3,388 | 33.186 |
| seal | native_context | 50 | 130 | 7,894 | 930.936 |
| seal | native_head | 842 | 12,780 | 12,780 | 206.661 |
| seal | reset_disabled_query | 2 | 2 | 20 | 16.626 |
| seal | reset_reference_native_full | 1 | 1 | 10 | 11.422 |

The cached frozen vocabulary matrix has 2,034,237,440 bytes in float32 (1.895 GiB). Native-context timing includes its head call. Path times can overlap hierarchically and are unsuitable for addition. The native-head counter measures calls through the frozen runtime head. Geometry additionally projects effective rows in fp64 blocks and checks head reordering independently. The enclosing stage times include those operations. Head-load seconds were fit 0.812, seal 0.891.

[Runtime counts](results/fit/runtime_resource.json) · [Qualification runtime counts](results/seal/runtime_resource.json)

## Shared, trainable and carried storage

| Arm | Trainable parameters | Trainable fp32 payload bytes | Frozen adapter parameters | Frozen buffer elements | Carried bytes per stream |
|---|---|---|---|---|---|
| A | 0 | 0 | 300,997 | 126,976 | 523,280 |
| B | 4 | 16 | 300,997 | 126,976 | 523,280 |
| C | 131,155 | 524,620 | 300,997 | 126,976 | 523,280 |
| D | 98,404 | 393,616 | 300,997 | 126,976 | 523,280 |

Every arm carries 523,280 bytes in its fp32 map and inverse covariance. The 512 KiB payload allowance leaves 1,008 bytes unused. Query-local temporary tensors, shared reader weights, frozen base model and optimizer state have different lifetimes and are outside per-stream storage. A is the frozen reference. All three trainable readers use the same fact and query batches within each seed, with different parameter counts and arithmetic.

The archived optimizer executed 2,304 updates across 768 shared seed/step batches and recorded 13,824 ordinary recall prediction rows across arms. Completed updates per seed 201/202 were B 384/384, C 384/384, D 384/384. Shared update calls consumed 632.152 seconds. D received 3,072 teacher presentations sampled from 52 validated training examples. These presentations repeat contexts. The offline geometric pass consumed 318.656 seconds within its separate 2,400-second limit. Immutable training cache entries verified against direct computation included 192 writes, 48 queries and 192 ordinary-history teacher inputs.

[Shared model sizes and cache checks](results/fit/optimizer_protocol.json) · [Optimizer rows](results/fit/training.jsonl.gz) · [Geometry subbudget](results/fit/oracle_summary.json)

## Uncached single-stream timings

One fixed immediate one-fact and one two-fact request per panel used seed 201, for up to four observations per method. Shared model weights were resident. The associative methods recomputed the required current-chunk representations. The intact baseline retained a compact uint32 history and reprocessed it at READ. The replay comparator allocated a ring exactly matching the selected-state byte budget, including its eight-byte header. There was no truncation on these short histories. Single-fact method order was reversed for the two-fact timing. Each method and case ran once. These data do not establish a production speedup.

The live timing status was **complete** with 16 method/case measurements.

| Panel | Facts | Method | STORE s | READ s | Total s | Payload bytes | Target ID | Winner ID | Exact hit |
|---|---|---|---|---|---|---|---|---|---|
| A | 1 | selected | 0.1319 | 7.7711 | 7.9030 | 523,280 | 24007 | 6170 | no |
| A | 1 | v21 | 0.1739 | 7.7294 | 7.9033 | 523,280 | 24007 | 6989 | no |
| A | 1 | intact | 0.0000 | 9.1537 | 9.1538 | 20 | 24007 | 24007 | yes |
| A | 1 | replay | 0.0002 | 9.3209 | 9.3212 | 523,280 | 24007 | 24007 | yes |
| A | 2 | replay | 0.0001 | 10.6829 | 10.6830 | 523,280 | 24007 | 24007 | yes |
| A | 2 | intact | 0.0000 | 10.9907 | 10.9908 | 40 | 24007 | 24007 | yes |
| A | 2 | v21 | 0.3478 | 7.7797 | 8.1275 | 523,280 | 24007 | 6989 | no |
| A | 2 | selected | 0.3055 | 8.2262 | 8.5317 | 523,280 | 24007 | 6170 | no |
| B | 1 | selected | 0.1620 | 7.7308 | 7.8928 | 523,280 | 3117 | 3117 | yes |
| B | 1 | v21 | 0.1364 | 7.8072 | 7.9436 | 523,280 | 3117 | 3117 | yes |
| B | 1 | intact | 0.0000 | 9.7332 | 9.7333 | 20 | 3117 | 1455 | no |
| B | 1 | replay | 0.0001 | 9.6083 | 9.6083 | 523,280 | 3117 | 1455 | no |
| B | 2 | replay | 0.0001 | 10.9176 | 10.9176 | 523,280 | 27706 | 27706 | yes |
| B | 2 | intact | 0.0000 | 10.6217 | 10.6218 | 40 | 27706 | 27706 | yes |
| B | 2 | v21 | 0.3525 | 7.9320 | 8.2845 | 523,280 | 27706 | 1455 | no |
| B | 2 | selected | 0.3096 | 7.7428 | 8.0524 | 523,280 | 27706 | 22682 | no |

| Method | Completed queries | Full-vocabulary hits | Minimum end-to-end s | Maximum end-to-end s |
|---|---|---|---|---|
| selected | 4 | 1 | 7.8928 | 8.5317 |
| v21 | 4 | 1 | 7.9033 | 8.2845 |
| intact | 4 | 3 | 9.1538 | 10.9908 |
| replay | 4 | 3 | 9.3212 | 10.9176 |

[Raw live timings](results/seal/live_costs.json) · [Timing implementation](qualification22.py)

## Ordinary-language preservation

The target is the actual next token of each authored language prompt. Each panel uses 32 prompts. The unit of uncertainty is a prompt, and the two seeds share those prompts. The tolerance requires the upper 95% bound on excess mean NLL relative to reset Qwen to be at most 0.25 nats independently in the zero- and carried-state conditions. Positive excess means less probability on the ordinary target. These measurements concern a small next-token panel.

| Panel | Seed | Prompts | Zero excess NLL [95%], nats | Carried excess NLL [95%], nats | Preservation gate |
|---|---|---|---|---|---|
| A | 201 | 32 | +0.0000 [+0.0000, +0.0000] | +0.0334 [-0.0078, +0.0770] | pass |
| A | 202 | 32 | +0.0000 [+0.0000, +0.0000] | +0.0454 [-0.0189, +0.1102] | pass |
| B | 201 | 32 | +0.0000 [+0.0000, +0.0000] | +0.0003 [-0.0512, +0.0504] | pass |
| B | 202 | 32 | +0.0000 [+0.0000, +0.0000] | -0.0970 [-0.1684, -0.0321] | pass |

[Sealed paired language estimates](results/seal/summary.json) · [Ordinary-language raw rows](results/seal/qualification.jsonl.gz)

## Environment

The registered run used Windows AMD64, Python 3.12.10, CPU PyTorch 2.15.0+cpu and NumPy 2.5.4. Deterministic algorithms were enabled. The frozen GGUF and original adapter hashes are recorded in the runtime receipts. Local weight and library paths are excluded.

[Development environment](results/fit/environment.json) · [Qualification environment](results/seal/environment.json)
