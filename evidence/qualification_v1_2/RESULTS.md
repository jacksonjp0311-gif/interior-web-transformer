# Qualification campaign v1.2.0

**The first replicated loss of cue discrimination occurred between the input to the first writer and its sparse deposit.** On the keyed task, a reader with independent references chose the correct twin cue at the first writer input on every lane. After projection, slot selection and capping, two-choice accuracy fell in both domains in both replications. The final bank also fell short of the prespecified readout criteria. The evidence narrows the first problem to the write transformation or how its output was measured. It does not isolate a particular projection, routing decision or causal mechanism. [Preregistration commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/a8d74e054fc248510386e61281fb071bdcb21d44) · [Protocol](PROTOCOL.md) · [Writer measurements](WRITER_RESULTS.md)

## Writer and transfer

The positive control used the historical copy grammar and frozen 32-class ridge. Correct banks yielded **21/32** and **20/32** hits in A and B. Swapping the twin banks yielded **0/32** twice, and zeroing them yielded **1/32** twice. The prior **69/100** correct and **1/100** swapped remain separate observations. Both tests show that this readout can recover familiar cues under the copy grammar. The keyed grammar below asks a different question. [Positive-control rows](positive_predictions.jsonl) · [Original matched result](../matched/RESULTS.md)

| Keyed cue panel | First input, balanced two-choice | First deposit, balanced two-choice | Paired input minus deposit, percentage points [95% interval] |
|---|---:|---:|---:|
| Familiar A | 100% | 59.38% | 40.63 [28.13, 53.13] |
| Familiar B | 100% | 62.50% | 37.50 [25.00, 46.88] |
| Unseen A | 100% | 78.13% | 21.88 [9.38, 34.38] |
| Unseen B | 100% | 56.25% | 43.75 [31.25, 56.25] |

The first deposit qualified on unseen A alone. The paired decline qualified on all four panels. Each later writer input retained strong two-choice discrimination. For unseen cues the second deposit and the third updated bank passed the replicated discrimination gate. Neither domain qualified at the final committed bank. These observations rule out a simple account in which every later representation lacks measurable identity. [All 15 stages, twin distances and margins](WRITER_RESULTS.md) · [Reference calibration](calibration.json)

| Final bank, 32-way exact hits out of 64 per domain | Familiar own / swapped / zero | Unseen own / swapped / zero |
|---|---:|---:|
| Reader enrolled on independent references for each cue | 2 / 1 / 2 | 10 / 3 / 2 |
| Frozen ridge-to-embedding reader without new-cue examples | 7 / 2 / 2 | 1 / 2 / 2 |

On unseen cues the enrolled reader's pooled own-minus-swapped advantage was 10.94 percentage points [1.56, 20.31]. It recovered 5/32 in each replication, below the 20% exact-recall floor. The reader without enrollment showed a pooled difference of −1.56 points [−7.81, 3.13]. Transferable packet recall remains **BLOCKED** under the frozen rules. [Lane-level scores](writer_predictions.jsonl) · [All paired intervals](summary.json)

## Native answer production

Each column uses the same 64 keyed streams. Restricted top-1 ranks all 32 identities in that domain. The unrestricted measure ranks Qwen's entire vocabulary. The query after reset is identical for the two members of a twin. Intact Qwen sees the original keyed fact, delay and query in ordinary context.

| Native condition | Familiar 32-way | Familiar unrestricted | Unseen 32-way | Unseen unrestricted |
|---|---:|---:|---:|---:|
| Correct bank | 2/64 | 0/64 | 2/64 | 0/64 |
| Swapped bank | 2/64 | 0/64 | 2/64 | 0/64 |
| Zero incoming bank | 2/64 | 0/64 | 2/64 | 0/64 |
| Untouched, reset | 2/64 | 0/64 | 2/64 | 0/64 |
| Untouched, intact history | 58/64 | 56/64 | 62/64 | 20/64 |

The paired native accuracy difference between correct and swapped banks was zero in each domain and scope, with both empirical interval endpoints zero. Both bootstrap endpoints reflect identical observed hit indicators within each matched pair. The population effect remains uncertain. Intact context passed the native competence criterion in both domains and scopes. Restricting the candidates added 42 hits for intact Qwen on unseen IDs. The intact condition contained no answer demonstrations. The earlier answer-exposed ceiling remains in its original study. [Native scores](writer_predictions.jsonl) · [Earlier oracle](../diagnostic_v1_1/RESULTS.md)

## Capacity and utility

On the compact Zoology multi-query associative recall (MQAR) panel, **all 16 capacity gates failed**. Each of 48 labeled query positions was measured at two delays. Pooling these 96 position-by-delay observations descriptively, the 16-slot carry yielded 2 restricted hits and zero unrestricted. The 64-slot carry yielded zero in either scope. Suffix-only Qwen scored 4 and zero, intact Qwen scored 60 and 37, and the exact dictionary scored 96 in both scopes. The repeated delays on a sequence are paired. These data give no estimate of a maximum fact capacity. [Per-cell decisions, intervals and generator provenance](CAPACITY_UTILITY.md) · [Benchmark rows](mqar_predictions.jsonl)

On 48 teacher-forced English target tokens, the web recovered 15, reset Qwen 20 and intact Qwen 21. The web increased mean NLL by **0.583 nats per token** against reset [0.455, 0.717] and by **2.512** against intact [1.871, 3.101]. Both language-quality gates failed. Its paired geometric time ratio was **1.002** against reset [0.961, 1.047] and **1.523** against intact [1.475, 1.565]. The latency gate passed only against reset. The full float32 carry used **524,288 bytes** per stream, compared with 32 bytes for the four-token prefix replay and zero for reset. These costs concern these short sequences, this CPU implementation and its uncached baselines. [Language rows](utility_predictions.jsonl) · [Timed batches](utility_timings.jsonl) · [Capacity and utility analysis](CAPACITY_UTILITY.md)

## Qualification and reproducibility

All independent measurements finished in the single guarded run. Across 113 decisions, **30 passed**, **79 failed** and **4 dependent claims were blocked**. Those four claims are transferable packet recall, native transfer, capacity across the grid and practical utility. Each decision has a separate record for the two input replications or a list of unmet prerequisites. The interval for each paired metric resamples whole contexts, original-grammar pairs, benchmark sequences or timing batches. Thresholds apply in each replication. Pooled intervals are descriptive and pointwise. Both replications share one frozen checkpoint and adapter. With four sequences per fact count and four timing batches per replication, the capacity and timing intervals have few independent units. [All decisions](GATES.md) · [Means, intervals and distributions](summary.json)

The guard recorded **1,391.375 seconds** wall time and **20,408,373,248 bytes** peak working set within the sealed eight-logical-CPU, 1,800-second, 48-GiB and 1-GiB-output limits. The statistical replay works from the public numeric records. Repeating model inference requires the original hash-matched local assets. The reference bank construction was completed before evaluation. The archive includes calibration hashes and scores. The pinned local inputs are required to regenerate the full representation arrays. [Resource receipt](resource.json) · [Execution status](execution.json) · [Stage timing record](timings.jsonl) · [Input and output hashes](archive_sha256.json) · [Replay instructions](REPLAY.md)

An independent implementation reconstructed **2,340 means, 4,680 interval endpoints, 11,700 distribution quantiles and all 113 gate outcomes** from the saved observations. It verified the chronology of reference calibration and the reported resource limits. From the repository root, run the following offline check. [Independent verifier](verify_archive.py)

```sh
python -B evidence/qualification_v1_2/verify_archive.py
```

A clean checkout of the results commit `846c1d451c7d21b81fc349d6d44abc9efe665a07` reproduced the published summary byte for byte (SHA-256 `f4b55d102ff62806965799aeba7bbb376645551883b0e8a7b54e24db6bc79725`). It passed 21 qualification fixtures, 17 v1.1 component checks, six v1.0 analysis checks and 12 archived mathematical checks, 56 in total. All 12 published archive digests and 36 structured timing events matched. A separate preservation check confirmed the 48 original local evidence files and all 64 inherited repository files outside the three updated documents.

```sh
python -B -m unittest discover -s evidence/qualification_v1_2 -p "test_*.py"
python -B -m unittest discover -s evidence/diagnostic_v1_1 -p "test_*.py"
python -B -m unittest discover -s evidence/unseen_v1 -p test_analysis.py
python -B -m unittest discover -s evidence -p test_archived_math.py
```

**Human review checkpoint.** A useful next diagnostic would measure cue discrimination in the first writer's dense value output, address scores, selected slots and capped deposit on fresh paired contexts. An independent reference-only reader on each representation would help distinguish a loss at the write from a loss due to the choice of reader. That proposal requires a new review and preregistration.
