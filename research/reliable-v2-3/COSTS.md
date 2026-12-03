# v2.3 compute, storage and request timing

## Process-tree resources

The 2 available guard receipts total 8,461.984 wall seconds (141.03 minutes), 50,295.500 CPU seconds and a largest sampled resident working set of 19.615 GiB. The supervisor allowed 8 logical CPUs, 48 GiB of resident memory, 1 GiB of private output and 23,400 wall seconds across the campaign.

| Stage | Guard status | Wall s | CPU s | Sampled peak bytes | Peak GiB | Cumulative output bytes at sample | Stage wall ceiling s |
|---|---|---|---|---|---|---|---|
| fit | complete | 6,181.984 | 37,375.203 | 20,193,644,544 | 18.807 | 225,039,905 | 14,400 |
| seal | complete | 2,280.000 | 12,920.297 | 21,061,771,264 | 19.615 | 248,446,602 | 9,000 |

Resident measurements cover the worker tree, including Qwen, cached native rows, temporary activations, controllers and optimizer state where present. Their samples can miss short peaks. Cumulative output counts private checkpoint and evidence files before the corresponding guard receipt was written.

[Fit guard](results/fit/resource.json) · [Seal guard](results/seal/resource.json)

## Frozen model work

| Stage | Runtime path | Calls | Lanes | Token positions or head vectors | Wall s |
|---|---|---|---|---|---|
| fit | current_chunk_features | 50 | 224 | 1,618 | 592.043 |
| fit | current_store_first_block | 134 | 864 | 4,448 | 34.907 |
| fit | native_context | 40 | 514 | 9,130 | 977.592 |
| fit | native_head | 6,736 | 150,604 | 150,604 | 1,893.077 |
| fit | reset_disabled_query | 2 | 2 | 20 | 16.531 |
| fit | reset_reference_native_full | 1 | 1 | 10 | 11.641 |
| seal | current_chunk_features | 48 | 202 | 1,404 | 559.389 |
| seal | current_store_first_block | 152 | 658 | 3,418 | 37.260 |
| seal | native_context | 50 | 130 | 7,894 | 1,038.966 |
| seal | native_head | 1,102 | 16,944 | 16,944 | 308.262 |
| seal | reset_disabled_query | 2 | 2 | 20 | 16.672 |
| seal | reset_reference_native_full | 1 | 1 | 10 | 11.953 |

The shared fp32 vocabulary matrix occupied 2,034,237,440 bytes (1.895 GiB). Recorded head-cache load times were fit 0.750 s, seal 0.891 s. Context inference includes the native head. Some path timings overlap. The development guard includes independent fp64 geometry projection, validation and optimizer work.

[Fit runtime counters](results/fit/runtime_resource.json) · [Seal runtime counters](results/seal/runtime_resource.json)

## Shared and carried memory

The registered per-stream fp32 map has 2,048 × 62 entries (507,904 bytes). Its 62 × 62 inverse covariance adds 15,376 bytes, giving **523,280 carried bytes**. The 512 KiB allowance leaves 1,008 bytes. Fixed allocation measures stored bytes. It does not measure usable fact capacity. A query's temporary basis requires separate working memory and expires before the next request.

| Width | Fitted parameters per reader | Fitted fp32 bytes | Frozen adapter parameters | Inherited fixed buffer elements | Additional shared sign-buffer bytes | Carried bytes |
|---|---|---|---|---|---|---|
| 4 | 98,404 | 393,616 | 300,997 | 126,976 | 0 | 523,280 |
| 8 | 98,472 | 393,888 | 300,997 | 126,976 | 32,768 | 523,280 |
| 16 | 98,608 | 394,432 | 300,997 | 126,976 | 98,304 | 523,280 |
| 32 | 98,880 | 395,520 | 300,997 | 126,976 | 229,376 | 523,280 |

Matched plain and region variants have identical architecture at each width. Shared sign masks are reconstructible fp32 buffers. The frozen Qwen checkpoint and the development worker's multiple simultaneous candidate copies have separate memory costs. [Optimizer and parameter record](results/fit/optimizer_protocol.json)

## Development work

The fit receipt records **SELECTED**, a last common checkpoint of 640 updates, and stopping rule `640_step_ceiling`. [Fit decision](results/fit/selection.json)

The optimizer rows contain 10,240 completed per-reader updates across 5,120 width/seed batch pairs, 61,440 ordinary recall observations and 3,819.244 seconds summed over paired update calls. Distilled arms received 20,480 region presentations. Plain arms computed 20,480 auxiliary presentations at zero loss weight. A presentation can reuse an earlier training example. [Optimizer rows](results/fit/training.jsonl.gz)

Privileged training/monitor geometry recorded **complete** in 404.297 s under a 3,600 s ceiling. It produced 512 width-specific observations and 200 native-validated training regions. [Geometry receipt](results/fit/cone_summary.json)

## Matched uncached requests

The timing receipt records **complete** with 20 method/case observations. Seed 201 ran the first fixed one-fact and two-fact request in each panel once per method. The order reversed between fact counts. Weights were resident, and current-chunk features were recomputed. These four requests per complete method characterize this timing sample.

| Method | Cases | Unrestricted hits | STORE s, range | READ s, range | Total s, range | Retained bytes, range |
|---|---|---|---|---|---|---|
| selected | 4 | 2 | 0.1620–0.4353 | 8.1817–8.7545 | 8.5417–8.9440 | 523,280 |
| matched | 4 | 2 | 0.1740–0.3592 | 8.1795–8.5895 | 8.5346–8.7763 | 523,280 |
| v22 | 4 | 2 | 0.1876–0.3587 | 8.3258–8.7136 | 8.5134–9.0555 | 523,280 |
| intact | 4 | 2 | 0.0000–0.0001 | 9.8667–11.9388 | 9.8668–11.9389 | 20–40 |
| replay | 4 | 2 | 0.0001–0.0002 | 10.3498–12.7454 | 10.3501–12.7455 | 523,280 |

The matched intact histories establish a replay token-payload range of 20–40 bytes across 4 paired cases. The ring also used its eight-byte header and reserved the remainder of its allocation.

The matched method uses the selected width with the opposite distillation objective. The v2.2 D reader is timed directly on the same new requests. Intact Qwen stores the previous tokens in a compact uint32 vector and reprocesses the joined history at READ. Equal-byte replay allocates a 523,280-byte ring with an eight-byte header. The intact payload sizes show how many history bytes each case actually requires. The matched timings did not measure warm-KV service latency, energy or monetary cost. [Timing rows](results/seal/live_costs.json)

## Historical timing context

The v2.2 run timed different synthetic identities on four requests per complete method. Its within-run comparisons below describe the older workload. The v2.3 table above provides the contemporary control whenever the v2.2 reader was timed on the same new requests.

| v2.2 method | Requests | Unrestricted hits | End-to-end s, range |
|---|---|---|---|
| selected | 4 | 1 | 7.8928–8.5317 |
| v21 | 4 | 1 | 7.9033–8.2845 |
| intact | 4 | 3 | 9.1538–10.9908 |
| replay | 4 | 3 | 9.3212–10.9176 |

[Published v2.2 cost account](../expression-v2-2/COSTS.md) · [Historical raw timings](../expression-v2-2/results/seal/live_costs.json)

## Recorded environment

Windows AMD64, Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, 8 Torch threads, deterministic algorithms enabled.

[Fit environment](results/fit/environment.json) · [Seal environment](results/seal/environment.json)
