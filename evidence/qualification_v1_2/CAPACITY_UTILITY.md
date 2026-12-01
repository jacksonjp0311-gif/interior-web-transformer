# Packet capacity and natural-text utility

**No packet-capacity condition qualified.** The 64-slot web recovered zero MQAR values in either output scope. The 16-slot web recovered one value among the 32 candidates, on the same underlying query at both delays, and zero across Qwen’s full vocabulary. An exact dictionary recovered every queried value. On natural text, the web’s full-vocabulary head recovered **15/48** next tokens, compared with **20/48** for Qwen after a context reset and **21/48** for Qwen with intact context. The quality and carry-size requirements failed in both replications. Web latency passed the threshold against reset Qwen and failed against intact Qwen. [Protocol](PROTOCOL.md) · [All decision rules and outcomes](GATES.md)

## MQAR capacity

We tested a compact configuration of Zoology multi-query associative recall (MQAR) with sequence length 16, input vocabulary 64, zero filler and two or four key–value facts. All 16 frozen input arrays and their label arrays matched the authors’ pinned generator. The study added an optional two-token delay and an intervention on the number of carried packet slots. These results cover evaluation of an existing frozen graft on this configuration. [Arora et al., *Zoology*](https://arxiv.org/abs/2312.04927) · [Authors’ pinned generator](https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/data/multiquery_ar.py) · [Input checks](INPUTS.md)

The dictionary stored the exact prefix key–value pairs. Reset Qwen saw the query suffix alone. Intact Qwen saw the same prefix, any additional delay, and the suffix in one uninterrupted forward. The web carried either all 64 slots or the first 16. Each interchunk carry had its own exact-size float32 allocation. The scorer zero-filled omitted slots immediately before each frozen forward and compacted the state again after a delay chunk. The projection dimensions and within-chunk computation were the same at both carry sizes.

The table gives **restricted hits / full-vocabulary hits**. Restricted predictions rank all 32 possible value IDs (32–63), including values absent from the current prefix. Full-vocabulary predictions rank 248,320 IDs. Each replication has four independent sequences per fact count. The same 48 labeled query positions were scored at both delays, yielding 96 scored query conditions.

| Facts | Extra delay chunks | Replication | Queries | Web, 16 slots | Web, 64 slots | Reset Qwen | Intact Qwen | Dictionary |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 0 | A | 8 | 0 / 0 | 0 / 0 | 1 / 0 | 7 / 5 | 8 / 8 |
| 2 | 0 | B | 8 | 1 / 0 | 0 / 0 | 1 / 0 | 6 / 4 | 8 / 8 |
| 2 | 0 | Pooled | 16 | 1 / 0 | 0 / 0 | 2 / 0 | 13 / 9 | 16 / 16 |
| 2 | 1 | A | 8 | 0 / 0 | 0 / 0 | 1 / 0 | 7 / 4 | 8 / 8 |
| 2 | 1 | B | 8 | 1 / 0 | 0 / 0 | 1 / 0 | 7 / 4 | 8 / 8 |
| 2 | 1 | Pooled | 16 | 1 / 0 | 0 / 0 | 2 / 0 | 14 / 8 | 16 / 16 |
| 4 | 0 | A | 16 | 0 / 0 | 0 / 0 | 0 / 0 | 9 / 5 | 16 / 16 |
| 4 | 0 | B | 16 | 0 / 0 | 0 / 0 | 0 / 0 | 6 / 3 | 16 / 16 |
| 4 | 0 | Pooled | 32 | 0 / 0 | 0 / 0 | 0 / 0 | 15 / 8 | 32 / 32 |
| 4 | 1 | A | 16 | 0 / 0 | 0 / 0 | 0 / 0 | 9 / 7 | 16 / 16 |
| 4 | 1 | B | 16 | 0 / 0 | 0 / 0 | 0 / 0 | 9 / 5 | 16 / 16 |
| 4 | 1 | Pooled | 32 | 0 / 0 | 0 / 0 | 0 / 0 | 18 / 12 | 32 / 32 |

The 16-slot hits at both delays came from replication B, trial 9, query position 6, with target ID 32. Reset Qwen also selected this target in the 32-way task. Across all conditions intact Qwen produced 60/96 restricted and 37/96 unrestricted hits. The dictionary produced 96/96 in both scopes. Counts across delays reuse sequences and targets. [Raw winners and target positions](mqar_predictions.jsonl)

### Paired effects and qualification

Each entry below gives a pooled packet-minus-baseline accuracy difference in **percentage points**, followed by its 95% interval. The bootstrap used 20,000 draws with seed 120211, resampling whole sequences within each replication and keeping all matched query positions, delays, sizes and arms together. The two fact counts use different sequences. Full replicate-specific intervals, paired 64-minus-16 differences, and within-sequence delay differences are available in the numerical summary. [Statistical summary](summary.json)

| Facts | Delay | Slots | Minus reset, restricted | Minus reset, full | Minus intact, restricted | Minus intact, full |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 16 | -6.25 [-18.75, 0.00] | 0.00 [0.00, 0.00] | -75.00 [-93.75, -50.00] | -56.25 [-75.00, -37.50] |
| 2 | 0 | 64 | -12.50 [-31.25, 0.00] | 0.00 [0.00, 0.00] | -81.25 [-93.75, -62.50] | -56.25 [-75.00, -37.50] |
| 2 | 1 | 16 | -6.25 [-18.75, 0.00] | 0.00 [0.00, 0.00] | -81.25 [-93.75, -62.50] | -50.00 [-68.75, -31.25] |
| 2 | 1 | 64 | -12.50 [-31.25, 0.00] | 0.00 [0.00, 0.00] | -87.50 [-100.00, -68.75] | -50.00 [-68.75, -31.25] |
| 4 | 0 | 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -46.88 [-59.38, -34.38] | -25.00 [-40.62, -9.38] |
| 4 | 0 | 64 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -46.88 [-59.38, -34.38] | -25.00 [-40.62, -9.38] |
| 4 | 1 | 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -56.25 [-75.00, -40.62] | -37.50 [-62.50, -21.88] |
| 4 | 1 | 64 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -56.25 [-75.00, -40.62] | -37.50 [-62.50, -21.88] |

A capacity cell required at least 25% exact recall, a gain of at least 10 points over reset Qwen, and a positive paired lower endpoint in **each** replication. All 16 cells failed in both replications (two fact counts × two delays × two sizes × two output scopes). Increasing the carry from 16 to 64 slots produced a pooled restricted difference of −6.25 points [−18.75, 0] for two facts at either delay, and zero for four facts. Varying the delay changed no packet hit count. The empirical intervals collapse to zero where all observed differences are zero. Four sequences per cell cannot establish population equivalence or a general capacity limit. Both dictionary gates passed. The aggregate capacity claim is **BLOCKED**.

## Natural-text next-token prediction

Each replication contains eight independently authored, eight-token English sentences. The first four tokens form the prefix. The fifth token starts the common suffix, and all arms score the final three tokens by teacher forcing, one prediction per target. The 64-slot web carries its prefix bank. Reset Qwen processes and discards the prefix before consuming the suffix. Intact Qwen computes the same target logits in one forward over the full context. Mean negative log-likelihood (NLL) is in natural-log units per target. Time is the mean end-to-end scoring time for a two-sentence batch. The RSS column gives the mean of the **per-batch sampled peak working sets** of the shared process. [Sentence and tokenizer provenance](INPUTS.md) · [Target and winner IDs](utility_predictions.jsonl)

| Replication | Arm | Hits | Targets | Accuracy (%) | Mean NLL | Seconds / batch | Mean sampled peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| A | web | 7 | 24 | 29.17 | 4.822 | 15.340 | 18.06 |
| A | reset | 9 | 24 | 37.50 | 4.395 | 15.247 | 18.03 |
| A | intact | 9 | 24 | 37.50 | 2.083 | 9.946 | 18.04 |
| B | web | 8 | 24 | 33.33 | 4.422 | 14.647 | 18.16 |
| B | reset | 11 | 24 | 45.83 | 3.683 | 14.645 | 18.13 |
| B | intact | 12 | 24 | 50.00 | 2.138 | 9.730 | 18.13 |
| Pooled | web | 15 | 48 | 31.25 | 4.622 | 14.994 | 18.11 |
| Pooled | reset | 20 | 48 | 41.67 | 4.039 | 14.946 | 18.08 |
| Pooled | intact | 21 | 48 | 43.75 | 2.110 | 9.838 | 18.09 |

The web and reset Qwen returned different winning IDs on 17 of 48 targets. The web alone was correct on two targets, reset alone on seven, and both on 13. The web and intact Qwen differed on 37 targets. The web alone was correct on seven, intact alone on 13, and both on eight. These are paired outcomes on the same suffix tokens.

### Quality and latency differences

The table gives **web minus baseline** for NLL and exact accuracy, and **web divided by baseline** for latency. Time ratios are geometric means of within-batch ratios. Intervals are 95% paired percentile intervals. The analysis resampled the four two-sentence batches within each replication, sharing each draw across arms. The three modes were warmed on fixed synthetic input. Measured order rotated across batches. [Paired batch timings](utility_timings.jsonl) · [Analysis implementation](analyze.py)

| Replication | Baseline | ΔNLL (nats per target) | Δaccuracy (points) | Latency ratio |
|---|---|---:|---:|---:|
| A | reset | 0.427 [0.229, 0.639] | -8.33 [-16.67, 0.00] | 1.004 [0.936, 1.077] |
| A | intact | 2.739 [1.642, 3.836] | -8.33 [-25.00, 8.33] | 1.540 [1.463, 1.585] |
| B | reset | 0.739 [0.582, 0.897] | -12.50 [-16.67, -4.17] | 1.000 [0.961, 1.031] |
| B | intact | 2.284 [1.875, 2.815] | -16.67 [-33.33, 0.00] | 1.505 [1.448, 1.566] |
| Pooled | reset | 0.583 [0.455, 0.717] | -10.42 [-14.58, -4.17] | 1.002 [0.961, 1.047] |
| Pooled | intact | 2.512 [1.871, 3.101] | -12.50 [-25.00, 0.00] | 1.523 [1.475, 1.565] |

Quality required the upper NLL-difference endpoint to be at most +0.25 nats and the lower accuracy-difference endpoint to be at least −10 points. Both quality comparisons **FAIL** in A and B. Latency required an upper ratio endpoint no greater than 1.25. Against reset Qwen the gate **passed** in both replications (upper endpoints 1.077 and 1.031). Against intact Qwen the gate **failed** in both (1.585 and 1.566). The pooled 1.523× time ratio versus intact compares two forwards with one. It measures the complete evaluated inference paths on short text, including timing through score reduction. [Raw timed batches](utility_timings.jsonl)

### Boundary storage and resource scope

A 64-slot packet bank carried **524,288 bytes** per stream, and a 16-slot bank carried **131,072 bytes**. Reset Qwen retained zero prefix bytes. Intact Qwen could replay its four natural-text prefix token IDs from **32 bytes** of int64 inputs. The 64-slot bank used **16,384 times** the bytes of that four-token replay, so the carry gate **failed** in both replications. On MQAR, token-prefix replay occupied 32 or 64 bytes for two or four facts without the added delay, rising to 48 or 80 bytes with the delay. These figures account for carry or literal input replay only. A deployment that retains native KV or recurrent caches has a different memory requirement.

The shared-worker working sets in the timing table include the loaded checkpoint, temporary activations, allocator caches and scorer. They do not estimate marginal per-stream packet memory. The complete eight-CPU campaign took **1,391.375 seconds** (23.19 minutes) and reached **19.01 GiB peak process working set**, within its 30-minute and 48-GiB caps. MQAR took 342.09 seconds and the utility suite 353.81 seconds including warm-up. The small synthetic benchmark and 48 natural-text targets supply no broad language-quality or deployment throughput estimate. The preregistered practical-utility claim is **BLOCKED** by the capacity, native-transfer, language-quality, intact-latency and carry-size requirements. [Campaign timings](timings.jsonl) · [Resource receipt](resource.json) · [Gate ledger](GATES.md)
