# Where cue identity was measurable in the packet bank

**The first unresolved stage was immediately after storage.** The reference-calibrated template reader showed that the twin cue affected scores, but it missed the preregistered strong-discrimination criterion in both domains. At storage, its balanced two-choice accuracy was **62.50% and 53.12%** on familiar cues in replications A and B, and **65.62% and 56.25%** on unseen cues. None of the four lower interval endpoints exceeded 50%. The experiment therefore could not localize a replicated material loss to delay, query-time writes, or Qwen’s native readout. [Preregistered revision](https://github.com/jacksonjp0311-gif/interior-web-transformer/tree/00b4d08ccad6988f1713e73a683bb1e6ae976d5e) · [Decision rules](PROTOCOL.md)

Ordinary Qwen with the history intact distinguished the two candidate cues on every trial in both domains. With the full vocabulary available, it produced the exact familiar token on **53/64** trials and the exact unseen token on **24/64**. The grafted native head with its own incoming bank scored **50%** on the two-choice task in every replication and domain, with **1/64** familiar and **0/64** unseen full-vocabulary hits.

## Bank measurements

Each replication had 16 neutral contexts. A context contained two familiar streams and two unseen streams with the same key, distractors and delays. Only the stored cue differed within a twin pair. The domains used corresponding cue offsets. The primary reader had independently labeled references for **every** candidate, including the unseen IDs. “Unseen” describes those IDs’ absence from earlier packet studies. The vocabulary contains them, and their pretraining exposure is unknown. [Inputs](inputs.jsonl) · [References](references.jsonl) · [Calibration](calibration.json)

For a twin with target cues $a,b$, let $m_i=s(a\mid i)-s(b\mid i)$. **$M=(m_0-m_1)/2$** measures the signed change in relative preference when the bank changes. Balanced two-choice accuracy gives equal weight to the two lanes and half credit for an exact tie. A positive $M$ can occur when the same cue wins on both lanes. **$D$** is the Frobenius distance between twin banks. Each cell below gives **A / B**. Counts use 32 streams per domain in each replication. Template margins use the fixed reference calibration scale.

| Domain | Own bank observed | Mean $D$ | Mean $M$ | Two-choice accuracy (%) | 32-way hits /32 |
|---|---|---:|---:|---:|---:|
| Familiar | After storage | 0.290 / 0.290 | 0.487 / 0.211 | 62.50 / 53.12 | 2 / 0 |
| Familiar | After first delay | 0.178 / 0.174 | 0.192 / 0.112 | 56.25 / 56.25 | 2 / 2 |
| Familiar | After second delay | 0.112 / 0.110 | 0.093 / 0.071 | 59.38 / 50.00 | 1 / 1 |
| Familiar | Before query | 0.112 / 0.110 | 0.093 / 0.071 | 59.38 / 50.00 | 1 / 1 |
| Familiar | After standard query | 0.066 / 0.065 | 0.054 / 0.033 | 53.12 / 50.00 | 1 / 1 |
| Familiar | After read-only query | 0.112 / 0.110 | 0.093 / 0.071 | 59.38 / 50.00 | 1 / 1 |
| Unseen | After storage | 0.304 / 0.304 | 0.594 / 0.166 | 65.62 / 56.25 | 5 / 6 |
| Unseen | After first delay | 0.188 / 0.185 | 0.202 / 0.043 | 53.12 / 53.12 | 1 / 4 |
| Unseen | After second delay | 0.114 / 0.115 | 0.068 / 0.037 | 53.12 / 53.12 | 1 / 3 |
| Unseen | Before query | 0.114 / 0.115 | 0.068 / 0.037 | 53.12 / 53.12 | 1 / 3 |
| Unseen | After standard query | 0.067 / 0.068 | 0.037 / 0.020 | 50.00 / 50.00 | 1 / 1 |
| Unseen | After read-only query | 0.114 / 0.115 | 0.068 / 0.037 | 53.12 / 53.12 | 1 / 3 |

The signed margins expose a cue effect that top-1 counts miss. For familiar cues after the second delay, the 95% intervals for mean $M$ were **[0.043, 0.141]** in A and **[0.018, 0.125]** in B. After ordinary query writes they were still **[0.025, 0.083]** and **[0.004, 0.062]**. Yet post-query two-choice accuracy was 53.12% and 50.00%, and each replication recovered only one exact cue among 32. For unseen cues at storage the interval for $M$ was positive in A **[0.275, 0.964]** and crossed zero in B **[−0.167, 0.536]**. These are pointwise intervals conditional on the fixed reader and reference banks.

At storage, the two-choice intervals were **[50.00%, 75.00%]** and **[43.75%, 62.50%]** for familiar cues, and **[50.00%, 81.25%]** and **[43.75%, 68.75%]** for unseen cues. The strong criterion required accuracy of at least 65%, an accuracy lower endpoint strictly above 50%, and a mean $M$ lower endpoint strictly above zero in **each** replication. No primary bank stage qualified. Reciprocal swapping reverses the signed twin margin. A literal zero bank yields zero margin and 50% two-choice accuracy within each twin, even if it strongly favors one cue. The complete score record includes paired own-minus-swapped and own-minus-zero intervals, exact hits, and distributions of $M$ and $D$. [Statistical summary](summary.json) · [Twin observations](pairs.jsonl)

## Delay, query writes and domain differences

Entries are earlier-minus-later differences in primary two-choice accuracy, in percentage points with 95% paired intervals. The final comparison in each domain measures how much accuracy the read-only intervention preserved relative to a standard query. The analysis resampled 16 whole contexts per replication in each of 20,000 draws with seed 25011. Both lanes, both domains and all interventions stayed together. Pooled results resampled separately within each replication.

| Domain | Paired comparison | A | B |
|---|---|---:|---:|
| Familiar | Storage minus delay 1 | 6.25 [-9.38, 21.88] | -3.12 [-9.38, 0.00] |
| Familiar | Storage minus delay 2 | 3.12 [-12.50, 18.75] | 3.12 [-6.25, 12.50] |
| Familiar | Delay 1 minus delay 2 | -3.12 [-12.50, 6.25] | 6.25 [-6.25, 18.75] |
| Familiar | Before minus after standard query | 6.25 [0.00, 15.62] | 0.00 [0.00, 0.00] |
| Familiar | Read-only minus standard after query | 6.25 [0.00, 15.62] | 0.00 [0.00, 0.00] |
| Unseen | Storage minus delay 1 | 12.50 [0.00, 25.00] | 3.12 [-9.38, 15.62] |
| Unseen | Storage minus delay 2 | 12.50 [-3.12, 28.12] | 3.12 [-9.38, 15.62] |
| Unseen | Delay 1 minus delay 2 | 0.00 [-9.38, 9.38] | 0.00 [-12.50, 12.50] |
| Unseen | Before minus after standard query | 3.12 [0.00, 9.38] | 3.12 [0.00, 9.38] |
| Unseen | Read-only minus standard after query | 3.12 [0.00, 9.38] | 3.12 [0.00, 9.38] |

$D$ fell through the delays and again after a standard query. The distance and all reader scores were identical at the end of the second delay, before the query and after the read-only query. Preventing writes preserved that state exactly. Its two-choice advantage over a standard query fell below the 10-point protection criterion in both domains. No delay transition met the required replication, effect-size and strong-start conditions. For example, the pooled unseen decline from storage through the standard query was **10.94 points [1.56, 20.31]**. The initial reader had failed the strong criterion, and the separate declines were 15.62 points in A and 6.25 in B.

At storage, familiar-minus-unseen two-choice accuracy was **−3.12 points** in each replication, with intervals **[−18.75, 12.50]** and **[−18.75, 15.62]**. No primary stage met the prespecified 10-point domain difference and positive lower bound in both replications. The paired design supports comparison of these fixed cue sets under a common grammar. There is no population equivalence conclusion from a failed criterion or a zero-width empirical interval.

## Secondary bank readers

The original fitted affine ridge reader could score only the familiar alphabet. Immediately after storage under this grammar, it produced **5/32** and **4/32** correct familiar cues in A and B, with two-choice accuracy **68.75% and 56.25%**. Its mean storage margin had positive intervals in both replications, **[0.034, 0.081]** and **[0.003, 0.055]**, in the ridge fit’s score units. After the second delay it gave **2/32** in each replication. The earlier 69/100 familiar result used a cue-plus-three-distractor history and a different panel. These counts describe performance of the same fixed classifier under the current keyed grammar. They do not isolate the cause of the difference. [Earlier familiar study](../matched/RESULTS.md)

At storage, the frozen ridge-to-embedding rule, which requires no new-cue reference banks, gave **4/32 and 4/32** familiar hits against **0/32 and 1/32** unseen. Two-choice accuracy was **71.88% and 62.50%** familiar, and **46.88% and 56.25%** unseen. Neither secondary reader supplied replicated strong discrimination at a bank stage. The embedding rule uses vocabulary cosine scores. Only accuracies can be compared directly across that rule, the enrolled template, the ridge classifier and native logits. [All secondary outcomes](summary.json)

## Native production and controls

Here $M$ uses unnormalized vocabulary logits. The unrestricted ranking spans 248,320 token IDs. A standard query can write to its incoming bank, including an initially zero bank. The read-only intervention holds the incoming bank fixed across the five splices. Untouched Qwen after reset sees only the query key. Intact Qwen sees the original history, both delays and the key. The **answer-exposed oracle** receives additional demonstrations containing the target and the key. Each entry again gives **A / B**, with 32 streams per replication and domain.

| Domain | Native condition | Mean $M$ | Two-choice accuracy (%) | 32-way hits /32 | Unrestricted hits /32 |
|---|---|---:|---:|---:|---:|
| Familiar | Standard, own | -0.015 / 0.006 | 50.00 / 50.00 | 1 / 1 | 1 / 0 |
| Familiar | Standard, swapped | 0.015 / -0.006 | 50.00 / 50.00 | 2 / 2 | 1 / 0 |
| Familiar | Standard, zero | 0.000 / 0.000 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Familiar | Read-only, own | -0.024 / -0.036 | 46.88 / 50.00 | 1 / 1 | 1 / 0 |
| Familiar | Read-only, swapped | 0.024 / 0.036 | 53.12 / 50.00 | 1 / 1 | 1 / 0 |
| Familiar | Read-only, zero | 0.000 / 0.000 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Familiar | Untouched, query after reset | 0.000 / 0.000 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Familiar | Untouched, intact context | 5.182 / 4.783 | 100.00 / 100.00 | 29 / 31 | 25 / 28 |
| Familiar | Answer-exposed oracle | 7.335 / 7.531 | 100.00 / 100.00 | 32 / 32 | 32 / 32 |
| Unseen | Standard, own | -0.050 / -0.002 | 50.00 / 50.00 | 2 / 1 | 0 / 0 |
| Unseen | Standard, swapped | 0.050 / 0.002 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Unseen | Standard, zero | 0.000 / 0.000 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Unseen | Read-only, own | -0.117 / -0.036 | 46.88 / 50.00 | 1 / 1 | 0 / 0 |
| Unseen | Read-only, swapped | 0.117 / 0.036 | 53.12 / 50.00 | 2 / 1 | 0 / 0 |
| Unseen | Read-only, zero | 0.000 / 0.000 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Unseen | Untouched, query after reset | 0.000 / 0.000 | 50.00 / 50.00 | 1 / 1 | 0 / 0 |
| Unseen | Untouched, intact context | 6.688 / 7.191 | 100.00 / 100.00 | 30 / 32 | 12 / 12 |
| Unseen | Answer-exposed oracle | 11.079 / 10.941 | 100.00 / 100.00 | 32 / 32 | 30 / 32 |

The ordinary own-bank native two-choice interval was **[50%, 50%]** for every replication and domain. The intact-context comparator gained **50 points [50, 50]** over the reset control for every replication and domain. Intact Qwen and the privileged oracle both passed strong two-choice discrimination in all four cells. The oracle recovered all 64 familiar targets and 62/64 unseen targets unrestricted. Ordinary intact Qwen recovered 60/64 familiar and 62/64 unseen among 32 candidates, despite its lower unrestricted scores. A token can outrank the donor cue and still lose to an unrelated token in the vocabulary. Native readout failure under the preregistered rule also required strong discrimination through the post-query bank stages. That prerequisite failed. The native result alone cannot identify a defective read projection. [Per-stream winner IDs and scores](predictions.jsonl)

## Compute, test scope and review

The frozen local Q4 model, graft and old ridge classifier were used for one CPU evaluation. There were **384 labeled reference streams** and **128 evaluation streams** across **32 independent neutral contexts**. Two reference contexts per replication supplied prototypes and a third supplied calibration. The same frozen templates and scales were used across all six observations. The independent reference preparation took **239.93 s**. The evaluation batches took **619.42 s** combined, including **217.63 s** for storage and delays, **73.54 s** for query interventions and **328.19 s** for intact and answer-exposed conditions. Total job wall time was **897.969 s** (14.97 min), with **4,791.953 sampled worker CPU-seconds**, eight logical CPUs and **21.80 GiB** peak process working set. A persistent 64-by-2,048 float32 bank occupies **512 KiB per stream**. The guard recorded **562,337 bytes** for the scorer log, calibration receipt and raw predictions. The limits were 30 minutes, 48 GiB working set and 1 GiB new run output. These totals include calibration, controls and diagnostics. [Resource receipt](resource.json) · [Stage timings](timings.jsonl)

The score tables were checked against the archived lane-level observations. The measured readouts remain conditional on one model and graft, the enrolled references, the small cue sets, one key and two short delays. A different reader could recover information that these readers missed. The study stops at human review with encoding or measurement as the first unresolved stage. [Replay instructions](REPLAY.md) · [Frozen analysis](analyze.py)

An independent implementation reproduced 2,220 point estimates and their paired intervals and agreed on every replication decision. From the repository root, run `python -B evidence/diagnostic_v1_1/verify_archive.py`. [Independent archive verifier](verify_archive.py)
