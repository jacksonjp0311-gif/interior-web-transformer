# Retention through five writes and transport into Qwen, v1.4.0

**Cue identity was readable from the accumulated bank after every write. The first replicated decline occurred when that bank was read into the query residual stream.** The enrolled reader recovered 56/64 familiar and 64/64 unseen cues from the fifth bank. Swapping the banks gave 1/64 and 0/64. The native head recovered no unrestricted cues from correct, swapped or zero incoming banks. The conditional Jacobian approximation failed its validation gates, so the study leaves open which part of the retained signal aligns with output-relevant directions. [Preregistration before scoring](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/1cff9dd5fb73567ab72b2a13320d8c2ce86905f8) · [All decisions](GATES.md)

![Correct and swapped 32-way accuracy across the five writes, reader injections, post-read residuals and native output.](retention.svg)

The bank, injection and intermediate residual rows use independently calibrated enrolled readers. The native row uses Qwen's vocabulary head restricted to the same 32 candidates. The shaded rows are storage measurements. Whiskers are pointwise 95% intervals from resampling matched contexts within replication. Regenerate the figure with Matplotlib 3.11.2 using `python -B evidence/transport_v1_4/plot.py --out fresh-retention.svg`. [Plot source](plot.py) · [Stage estimates and distributions](summary.json)

## What survived and where discrimination fell

| Keyed history measurement | Familiar exact, out of 64 | Familiar symmetric margin | Unseen exact, out of 64 | Unseen symmetric margin |
|---|---:|---:|---:|---:|
| First isolated deposit, normalized slot-sum | 55 | 2.601 | 64 | 4.109 |
| Accumulated bank after write 1 | 55 | 2.602 | 64 | 4.110 |
| After write 2 | 56 | 2.746 | 64 | 4.155 |
| After write 3 | 59 | 2.665 | 64 | 4.150 |
| After write 4 | 57 | 2.753 | 64 | 4.118 |
| After write 5, committed | 56 | 2.926 | 64 | 4.357 |
| First reader injection at the reset query | 16 | 0.257 | 23 | 0.624 |

Every bank passed the strong-discrimination gate separately in both input replications and domains. The original copy-grammar ridge positive control yielded **48/64 correct, 0/64 swapped and 2/64 zero**. For the keyed task, all enrolled readers received independent labeled reference examples for each candidate, including previously untested cue IDs. The study tests five splice updates during one four-token history. Each writer can receive the cue again from the residual stream. These measurements establish accessible identity at commit and allow later writes to refresh it. They leave retention across separate later facts or a long delay unmeasured. [Original-grammar rows](positive_predictions.jsonl) · [Per-write margins, controls and intervals](WRITE_TRACE.md)

Holding subsequent deposits at their observed values, the first deposit's coefficient fell from 0.1 to 0.06561 by write 5. The mean cosine between the actual committed-bank sum and the first direction was **0.976 familiar** and **0.975 unseen**. The first term's norm was about 15.9% of the bank-sum norm in both domains. This ratio is conditional vector accounting. Only the bank interventions and residual clamps supply controlled counterfactuals here. [Derivation and observed recurrence](WRITE_TRACE.md)

Balanced two-choice accuracy fell from the committed bank to the first query injection by **39.06 percentage points [28.13, 50.00]** on familiar cues and **21.88 [14.06, 31.25]** on unseen cues (paired pooled 95% intervals). Both drops qualified in A and B. The familiar injection failed the strong criterion. The unseen injection and its immediate post-read residual still passed in both replications at 78.13% two-choice, while their 32-way accuracy was 23/64. The unseen post-read residual at splice 3 was the first sampled residual to miss the strong criterion. This transition includes the query-time write, attention read, read projection and choice of measurement. The observations locate the first loss in discrimination without isolating a causal defect in one of these operations. [Paired transitions and replications](STATISTICS.md)

## Native output and search-window controls

| Query condition | Familiar 32-way / unrestricted | Unseen 32-way / unrestricted |
|---|---:|---:|
| Native head, correct bank | 2 / 0 | 2 / 0 |
| Native head, swapped bank | 2 / 0 | 2 / 0 |
| Native head, zero incoming bank | 2 / 0 | 2 / 0 |
| Untouched Qwen, reset query | 2 / 0 | 2 / 0 |
| Untouched Qwen, intact history | 53 / 47 | 59 / 9 |
| Ordinary logit lens, fixed splice 5, correct bank | 2 / 0 | 2 / 0 |
| Jacobian lens, fixed splice 5, correct bank | 2 / 0 | 2 / 0 |

Each cell gives hits out of 64 in each scope. No unrestricted native winner changed under reciprocal exchange on these streams. Changing the bank did change continuous logits. The mean paired own-minus-swapped true-token change was **−0.00319 logits [−0.01016, 0.00262]** familiar and **+0.00412 [−0.00351, 0.01177]** unseen. The unseen directional effect had a positive lower endpoint in A only. Neither domain passed a replicated cue-specific output gate. [Raw per-candidate scores, winners and interventions](writer_predictions.jsonl) · [Statistical analysis](STATISTICS.md)

Searching for a target that ranked first at *any* of three splices gave the ordinary lens 6/64 familiar and 5/64 unseen hits; the Jacobian lens gave 2/64 and 5/64. Identical searches on 20,000 within-replication permutations gave those same top-1 rates in every shuffle, yielding one-sided p = 1 in each domain and replication. The wider search contributed no excess detections. The target's maximum midrank percentile and its shuffled distribution are reported separately from fixed-site and unrestricted recall. [Search controls](STATISTICS.md)

## Did the Jacobian predict actual logit changes?

The estimator used four calibration directions per replication and source splice. It transported a residual perturbation through the remaining hybrid model into the final RMS-normalized hidden state, then used the actual vocabulary matrix. To measure the target effect, the evaluator injected the observed own-minus-zero residual difference at that splice on the otherwise zero-bank trajectory. It also measured the natural whole-bank intervention separately. Averages over generic prompts and positions in the original implementation have a different interpretation. [Local derivation](LENS.md) · [Anthropic source](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/fitting.py)

| Fixed splice 5, controlled candidate-logit change | Held-out reference NRMSE / cosine | Evaluation NRMSE / cosine |
|---|---:|---:|
| Familiar, A | 0.946 / 0.712 | 0.960 / 0.702 |
| Familiar, B | 0.971 / 0.698 | 0.970 / 0.699 |
| Unseen, A | 1.065 / 0.710 | 1.074 / 0.704 |
| Unseen, B | 1.297 / 0.642 | 1.269 / 0.656 |

No site validated for either domain across both replications. The requirement was normalized root-mean-square error ≤0.50 and cosine ≥0.80 on both held-out calibration and evaluation. Unseen splice 3 came closest. Its held-out calibration NRMSE was 0.492832 in A and **0.500448** in B; its evaluation NRMSE was **0.500020** in A and 0.496280 in B. Some natural-change errors were smaller than the controlled-clamp errors. A natural change also alters the packet trajectory and cannot substitute for the prespecified test of a residual-only perturbation. Even at splice 5, one unseen trial showed a 0.04751-logit RMS discrepancy between the natural and controlled changes. Its cause remains unresolved. Validation concerns the 32 archived candidate-logit deltas. The unrestricted winners alone cannot validate full-vocabulary transport. [All errors, calibration, raw magnitudes and numerical controls](FIDELITY.md)

## Record, reproducibility and review

The single guarded CPU run took **735.859 seconds** with eight eligible logical CPUs, **18,502,909,952 bytes** peak process working set and **3,588,652 bytes** of supervisor-counted log and prediction output. The caps were 1,800 seconds, 48 GiB per process and 1 GiB new output. One float32 64 × 2,048 bank is 512 KiB per stream. Each replication's three pairs of float64 transport factors together occupy 384 KiB. The two replicate-specific fits and 48 enrolled readers were sealed before evaluation. Only two transport centers were used per replication and the held-out transport validation had one context per domain and replication. The evidence is conditional on one checkpoint, one adapter, a fixed query token and two synthetic alphabets. [Calibration receipt](calibration.json) · [Timing events](timings.jsonl) · [Resource receipt](resource.json) · [Completion](execution.json)

Of 101 recorded decisions, **22 passed, 67 failed and 12 dependent claims were blocked**. A separate verifier reconstructed 3,063 means and their paired intervals, 540 fidelity estimates, 72 shuffled-search summaries and all 101 decisions. The original copy-grammar result and earlier negative transfer, native-recall, capacity and utility findings remain part of the evidence. The archive contains synthetic predictions, checksums and code. Reproducing full activations requires the pinned local files. [Hashes](archive_sha256.json) · [Replay commands](REPLAY.md) · [v1.3.0 results](../first_writer_v1_3/RESULTS.md)

A clean checkout passed 104 fixture and archive tests, including 25 for v1.4. The sealed panel and numerical summary reproduced byte for byte. The summary SHA-256 is `25e8392fe2b060b8fc06f9cb7ae38f9a5ff438a5dfb797299f3d67448a4ec0fa`. All nine archive checksums matched, as did the regenerated figure. The release check verified the 14 preregistered files, 121 inherited repository files outside the three amended top-level documents, and 48 earlier local archive files. The historical v1.2 and v1.3 decision tables also reproduced. These checks ran from saved observations and fixtures.

```sh
python -B evidence/transport_v1_4/verify_archive.py
```

**Human review checkpoint.** The five storage writes retained accessible cue identity. The earliest reproducible weakening occurred when the committed bank entered the first query read. Some cue information remained in the injected vector, particularly for unseen identities, yet the present native head did not use it for replicated exact recall. A future evaluation could independently clamp the query-time deposit, attention mixture and projected read, then measure paired cue-logit contrast at each step. It would require fresh calibration and separate review.
