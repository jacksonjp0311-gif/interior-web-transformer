# First-writer diagnostic v1.3.0

**The first sparse deposit retained a cue-discriminating direction that the slot-by-slot reader largely missed.** On the same deposits, summing across slots, normalizing and reading with an independently calibrated template raised 32-way exact recall from **3/64 to 46/64** on familiar cues and from **9/64 to 61/64** on unseen cues. The paired two-choice improvement qualified in both input replications, in both domains. Each reader received separate labeled references for its candidate identities. [Public preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/847c4176e0a844e8391f1e3e7b3eac52ed8fd2b3) · [Protocol](PROTOCOL.md) · [Every stage and paired contrast](STAGES.md)

## Comparing readings of the same write

| Keyed domain, 64 streams each | Flattened capped deposit, own / swapped / zero | Normalized slot-sum, own / swapped / zero | Paired two-choice gain from the slot-sum, pp [95% interval] |
|---|---:|---:|---:|
| Familiar | 3 / 3 / 2 | **46 / 0 / 2** | **39.06** [31.25, 46.88] |
| Unseen | 9 / 2 / 2 | **61 / 0 / 2** | **32.81** [25.00, 40.63] |

Counts are exact top-1 among 32 candidates. The final column uses balanced two-choice decisions on the same twins. The familiar two-choice gains were 34.38 points [21.88, 50.00] in A and 43.75 [34.38, 50.00] in B. The unseen gains were 34.38 [21.88, 43.75] and 31.25 [18.75, 43.75]. Pooled symmetric margins rose from 0.184 to 2.902 on familiar cues and from 0.779 to 3.867 on unseen cues. Each margin is in its own reader's reference-dispersion units. The positive-control frozen ridge, applied to the *original copy grammar*, scored **26/32 and 24/32** with its own bank, **0/32 twice** after swapping, and **1/32 twice** after zeroing. This is a separate task from the keyed measurements. [Paired distributions](summary.json) · [Original-grammar raw scores](positive_predictions.jsonl)

Each active first-write row is a positive scalar multiple of the same value vector. All four selected rows reached their cap on every keyed stream. Their sum therefore points in the original value direction. Across all 128 evaluation lanes, the largest absolute coordinate difference between the normalized sum and normalized dense value was **1.12 × 10⁻⁸**. Their separately calibrated readers made identical two-choice decisions and selected the same 32-way winners on every lane. The first-bank recurrence reproduced the observed bank with zero recorded discrepancy, and the fifth bank equaled the carried state. This explains why a prespecified change of measurement could expose cue identity. The change combines removal of slot position, normalization before centering and separate reference calibration. Their individual effects were not isolated. [Mathematical identity and observed support](MEASUREMENT.md) · [Per-lane routing, scores and checks](writer_predictions.jsonl)

## Earliest measured declines and unresolved transitions

| Domain and directed comparison | A decline in pp [95% interval] | B decline in pp [95% interval] | Interpretation under the frozen criteria |
|---|---:|---:|---|
| Familiar, input → dense value | 28.13 [12.50, 40.63] | 21.88 [9.38, 34.38] | First replicated decline on the content branch. The raw value still passed strong discrimination. |
| Familiar, input → address logits | 25.00 [12.50, 37.50] | 15.63 [6.25, 28.13] | First replicated decline on the parallel address branch. The raw address still passed. |
| Unseen, dense value → uncapped routed matrix | 21.88 [6.25, 37.50] | 31.25 [18.75, 43.75] | Earliest replicated decline on the content branch. The routed matrix still passed strong discrimination. |
| Familiar, input → capped deposit | 34.38 [21.88, 50.00] | 50.00 [50.00, 50.00] | Overall v1.2 decline replicated. |
| Unseen, input → capped deposit | 34.38 [21.88, 43.75] | 31.25 [18.75, 43.75] | Overall v1.2 decline replicated. |

For familiar cues, the selected-slot mask and weights were the first address representations to miss the strong criterion. The uncapped routed matrix was the first miss on the content path. The individual address-to-selected and value-to-routed decline gates failed to replicate for familiar cues. These observations distinguish a stage missing a threshold from evidence of a paired drop at its incoming edge. For unseen cues, **every stage met the absolute two-choice criterion**, including the deposit and committed bank. No edge confined to the unseen address branch met the replicated material-decline rule. The routed-to-capped contrast showed no qualifying decline in either domain. [Stage margins, balanced accuracy, exact recall and twin distances](STAGES.md) · [Gate-by-gate decisions](GATES.md)

At the **final committed bank**, the enrolled flattened reader selected **1/64 familiar** cues with the correct bank, versus 1 swapped and 2 zero. On unseen cues it selected **11/64**, versus 0 swapped and 2 zero. The measurement that recovered the isolated first deposit's direction was not applied to a separately identifiable component after the four subsequent writes. How much of that cue-specific contribution remains separately readable after mixing, and whether it influences native output, remains unresolved. This study makes no new native-output, capacity or language-utility estimate. The v1.2.0 failures and its original **41/64 versus 0/64** copy-grammar control remain archived. [Previous writer results](../qualification_v1_2/WRITER_RESULTS.md) · [Previous native, capacity and utility outcomes](../qualification_v1_2/RESULTS.md)

## What was verified

The preregistered source, controls, 32 independent keyed contexts and reference assignments were frozen before inference. Both replications share one model and adapter. Gains depend on these cue alphabets, the four-token storage grammar and enrolled references. Whole-context paired intervals are pointwise. Material loss and measurement sensitivity required replication, and every failed gate was retained. In all, **32 decisions passed and 21 failed**. [Sealed inputs](INPUTS.md) · [Reader calibration fingerprints](calibration.json) · [All decisions](GATES.md)

One guarded inference worker completed both suites in **459.61 seconds**, using eight eligible logical CPUs and reaching **18,723,344,384 bytes** peak process working set. The 30-minute, 48-GiB and 1-GiB-output limits were respected. One preliminary attempt to start the supervisor used a Python environment missing psutil and ended before creating an output directory or worker. The installed supervisor environment launched the single scoring pass with the frozen PyTorch environment as its worker. The public archive preserves the worker's raw scores and receipts. Full activation replay requires the local hash-matched assets. [Timing events](timings.jsonl) · [Resource receipt](resource.json) · [Run completion](execution.json) · [SHA-256 index](archive_sha256.json)

The independent verifier reproduced **1,440 means, 2,880 paired interval endpoints, 7,200 distribution quantiles and all 53 decisions**. It checked 64 keyed twin geometries and the routing diagnostics for 128 lanes. Seven altered copies or in-memory fixtures were rejected, covering integrity, instrumentation, calibration order and numerical results. The 23 prescoring tests passed before the study started. A preservation check matched all 48 original local evidence files. The 96 inherited repository files outside the three synchronized documents were preserved byte for byte, and the model SHA-256 matched the starting digest after the run. From the repository root run the following command. [Verifier](verify_archive.py) · [Fixture tests and replay](REPLAY.md)

```sh
python -B evidence/first_writer_v1_3/verify_archive.py
```

A clean checkout of results commit `d0301be01b7dc916d24085582f226bca106fbb94` passed **79 tests** across this diagnostic (23), v1.2 qualification (21), v1.1 components (17), v1.0 analysis (6) and the archived mathematics (12). It regenerated both the inputs and the statistical summary byte for byte. The summary SHA-256 is `924561edabfa7e7db87c7457282030b0a543bd81f846da23313450656b0100ff`. All nine archive digests matched, and the v1.2 verifier independently reproduced its original 113 decisions.

**Human review checkpoint.** A next diagnostic worth reviewing would track the known first-write value direction and the contributions of subsequent writes separately through the remaining four boundaries, then compare those contributions with the final native read on fresh contexts. It would need a separate preregistration. This cycle ended after the single frozen-model pass.
