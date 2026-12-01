# v1.5.0 · First-read isolation and counterfactual transport

**The first replicated loss of cue discrimination occurred when the frozen read-output projection mapped the attention mixture into residual coordinates.** The mixture scored 100% in balanced two-choice in both domains. The projected vector scored 51.56% familiar and 73.44% unseen. No tested magnitude-matched intervention restored enrolled discrimination or produced a qualifying gain in native recall. This localizes a change in measured accessibility. Some cue contrast remains after the projection, and this study does not identify a uniquely defective model parameter. [Preregistration published before model scoring](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/3f7142cea53e5c8f4490d772d01e97d0e0f47f4b) · [All 249 decisions](GATES.md)

![Balanced two-choice and restricted accuracy at the bank, query-time write, mixture, projection, injected vector and post-addition residual.](read_channel.svg)

## Reproduced controls and earliest decline

| Fixed ordinary read, correct bank | Familiar 32-way hits / 64 | Familiar balanced two-choice | Unseen 32-way hits / 64 | Unseen balanced two-choice |
|---|---:|---:|---:|---:|
| First history deposit, normalized slot sum | 50 | 96.88% | 64 | 100% |
| Committed bank before query | 56 | 100% | 59 | 100% |
| Bank after first query-time write | 56 | 100% | 59 | 100% |
| Attention-weighted value mixture | 49 | 100% | 59 | 100% |
| Frozen read-output projection | 10 | 51.56% | 16 | 73.44% |
| Injected vector | 10 | 51.56% | 16 | 73.44% |
| Residual after addition | 10 | 51.56% | 16 | 73.44% |

The frozen original-grammar ridge positive control scored 35/64 correct, 0/64 swapped and 2/64 zero. The keyed first-write and original-grammar controls each passed separately in A and B. External readers enrolled each candidate on independent labeled contexts, including the two new unseen alphabets. One input replication contains 32 streams per domain in 16 independent twin contexts. Replications use one shared fitted checkpoint. [Raw original-grammar observations](positive_predictions.jsonl) · [Enrolled references and anchor](calibration.json)

The paired mixture-to-projection loss in balanced two-choice was **48.44 percentage points** familiar (pooled 95% interval 40.63–56.25) and **26.56 points** unseen (18.75–34.38). Familiar loss was 46.88 points in A and 50.00 in B. Unseen loss was 34.38 and 18.75. In contrast, balanced two-choice changed by zero at the query write, from updated bank to mixture, and from projection through cast and residual addition. Familiar 32-way recall had already slipped from 56 to 49 at the mixture. The registered localization uses balanced two-choice. Unseen discrimination still passed the absolute strong-contrast gate after projection. [Per-stage margins, exact scores, cross-entropies and paired intervals](STATISTICS.md)

## What the forward differences establish

The first reset-query write has a common deposit across reciprocal lanes. Holding that deposit fixed, the update is invertible in real arithmetic: $P=(B-0.1d)/0.9$. Donor bank differences scaled by 0.9 in the actual run to numerical precision. The sparse top-four selection belongs to this write. The subsequent read averages over all 64 slots with dense attention. [Equations and interventions](MATH.md) · [Recorded write logits, support, read logits and probabilities](writer_predictions.jsonl)

For $R=AB$, the midpoint identity $\Delta R=\bar A\Delta B+\Delta A\bar B$ separates content and routing contributions on the observed pair of trajectories. The own/donor cross term was constructive in all 64 distinct twins before projection and in 59 after projection. The mean donor content norm before projection was 0.000752 familiar and 0.001194 unseen, compared with routing norms 0.000079 and 0.000092. The ratio of summed projected to incoming **content-component** norms was 0.773 familiar and 0.737 unseen. For the **routing component** the ratios were 4.569 and 4.503. The total donor difference had norm gains of 1.122 and 0.977. The drop in discrimination can therefore occur while much of the total difference norm survives. Reader calibration and the change of coordinates matter when interpreting these effects. [Paired geometry, direction and cancellation](GEOMETRY.md)

The largest absolute coordinate reconstruction errors across own/donor and own/zero were $2.83\times10^{-10}$ at the mixture, $3.08\times10^{-9}$ after projection and $4.48\times10^{-7}$ at the residual. Own and donor had identical pre-read residuals; the singleton zero-control computation differed by at most $5.25\times10^{-6}$. Raw score and geometry verifiers use the archived observations. Recreating full bank, residual or component vectors requires the pinned local assets. [Independent geometry checks](geometry_verification.json) · [Verifier source](geometry_checks.py)

## Interventions and native output

| Fixed query comparison, own cue | Familiar 32-way / unrestricted hits | Unseen 32-way / unrestricted hits |
|---|---:|---:|
| Ordinary native head, unscaled | 2 / 0 | 3 / 0 |
| Ordinary native head, matched magnitude | 2 / 0 | 2 / 0 |
| Projection bypass, matched magnitude | 3 / 0 | 2 / 0 |
| Query-write bypass, matched magnitude | 2 / 0 | 3 / 0 |
| Shared, uniform or labeled oracle routing, matched magnitude | 2 / 0 | 2 / 0 |
| Intact-history residual patch, matched magnitude | 2 / 0 | 2 / 0 |
| Intact-history residual patch, natural magnitude | 1 / 0 | 5 / 0 |
| Untouched Qwen with entire ordinary history | 56 / 52 | 60 / 4 |

All denominators are 64. Natural ordinary native swapped and zero arms both scored 2/64 restricted and 0/64 unrestricted per domain. Natural own-minus-donor target-logit changes were +0.00294 [−0.00574, +0.01178] familiar and −0.00141 [−0.00938, +0.00766] unseen. Every immediate intervention missed every unrestricted cue. The differences of one candidate hit for some bypass arms did not qualify. [Paired native scores and controls](STATISTICS.md) · [Raw native predictions and log partitions](writer_predictions.jsonl)

The common norm, taken from the ordinary zero-bank read, was 0.03470. Natural ordinary injections averaged 0.16371 familiar and 0.16327 unseen; natural intact-history displacements averaged 12.24 and 12.23. Every matched own injection, including matched ordinary, yielded 50% balanced two-choice and 2/64 exact with the fixed ordinary-injection reader in each domain. This comparison tests one scale and one fixed reader. The intact patch replaces one layer's final-position residual while the suffix still processes a reset singleton query. Its failure leaves the suffix's dependence on ordinary history unresolved. The oracle uses a supplied target label; seven zero-bank lanes received a nonzero oracle injection because the target-selected slot contained a query deposit. A privileged arm cannot establish deployable recall. [Intervention magnitudes and score distributions](summary.json)

## Delay and information bounds

Freezing the bank across two cue-free singleton chunks preserved all 128 banks and reproduced all full query logits exactly. Ordinary packet updates through the same two chunks lowered 32-way bank recall to **6/64 familiar and 4/64 unseen**, down from **56/64 and 59/64** with frozen state. Paired two-choice declines were 46.88 points [42.19, 50.00] and 37.50 [29.69, 43.75]. These are separate delay and immediate-read effects. The longitudinal readout used its original no-delay calibration. One familiar swapped-bank stream after ordinary delay updates recovered its target in the unrestricted vocabulary; the corresponding correct-bank arm recovered zero. [Delay controls and intervals](STATISTICS.md)

Empirical Fano bounds at the mixture were 3.054 bits familiar [2.369, 3.844] and 4.241 unseen [3.731, 4.677]. For the projected vector they were 0.200 [0.040, 0.446] and 0.488 [0.195, 0.952]. Candidate cross-entropy rose from 1.624 to 3.852 nats familiar and from 0.761 to 3.487 nats unseen. Intervals here describe paired-cluster resampling with a design-uniform 32-class prior. They apply to these enrolled decoders on these streams. A weaker bound after projection leaves the true information content unresolved. The analysis also reports an entropy-reestimated sensitivity interval and the held-out log-loss bound, including vacuous values. [Information derivation](ANALYSIS.md) · [Point estimates and uncertainty](summary.json)

## Evidence and human review

One frozen scoring worker completed 128 keyed lanes and 64 original-grammar controls in **1,174.219 seconds** on eight eligible logical CPUs. It used 19,467,612,160 bytes peak process working set and produced 16,223,432 supervisor-counted bytes of logs and predictions. The ceilings were 1,800 seconds, 48 GiB per process and 1 GiB new output. Model, adapter, loader and ridge digests were checked at load. All modules were in evaluation mode, with zero trainable parameters or gradients before and after. The 20 inference parameter tensors had no mutation version counters. The initial packets retained their digest; the run did not independently rehash every in-memory weight. [Execution](execution.json) · [Resources](resource.json) · [Timing](timings.jsonl)

Of 249 decisions **26 passed, 151 failed and 72 dependent claims were blocked**. Verification from raw score vectors covered 9,699 means, 19,398 interval endpoints, 48,495 distribution quantiles, 1,698 information estimates and all decisions. The independent geometry check covered 384 routing records, 512 geometry identities and 2,688 magnitude checks. The public data are synthetic. Earlier results, including the original 69/100 familiar-cue result and all unsuccessful native, transfer, capacity and utility gates, retain their original task definitions. [Archive digests](archive_sha256.json) · [Offline replay](REPLAY.md) · [Historical qualification](../qualification_v1_2/RESULTS.md)

A clean checkout passed 134 fixture and archive tests, including 30 v1.5 tests. The input panel, numerical summary and figure regenerated byte for byte (canonical LF). The summary SHA-256 is `9cef0c7341ec5c7025c6125da7727062e5e87bf74696b3da63e984020ee85140`. Both independent v1.5 verifiers passed on the public files; the v1.4 verifier independently reproduced its original 101 decisions. The release audit checked all 15 preregistered files, 151 inherited repository paths outside the three updated top-level documents, and 48 historical local artifacts against their original digests.

```sh
python -B evidence/read_v1_5/verify_archive.py
python -B evidence/read_v1_5/geometry_checks.py
python -B evidence/read_v1_5/plot.py --out fresh-read-channel.svg
```

**Human review checkpoint.** The projection is the first reproducible boundary at which the enrolled reader loses discrimination. The interventions tested here yielded no qualified rescue or native recall gain. A new study could distinguish metric distortion from irreversible loss by calibrating a projection-aware diagnostic on fresh references and separately testing a native residual patch with ordinary suffix history available. That proposal requires separate approval and fresh holdouts.
