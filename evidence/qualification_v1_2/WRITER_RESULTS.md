# What the five packet writers retained

**The first measurable loss of cue discrimination occurred between the first writer’s input and its sparse deposit.** The enrolled reader distinguished the two cues perfectly at that input in both domains and replications. Its paired decline at the deposit met the preregistered material-loss criterion in all four cases. Every later writer input also passed the replicated discrimination test. The unseen-cue reader regained strong discrimination at the second deposit and at the third updated bank. Neither domain met the committed-bank recall criterion. [Protocol](PROTOCOL.md) · [Gate ledger](GATES.md)

Replication A and replication B each contained 16 independent contexts for the keyed task and 16 pairs for the separate original-grammar control. Within each keyed context the two domains shared the same neutrals, key, target position and pair of candidate offsets. Intervals below are 95% pointwise percentile intervals from 20,000 whole-context draws. Pooled draws preserved replication sizes. Gates required both replications to pass. [Inputs](INPUTS.md) · [Complete statistics and intervals](summary.json)

## Original-grammar positive control

The original frozen 32-class ridge read the bank after a familiar cue and three distractors. It scored 41/64 exact with its own bank, 0/64 with its donor’s bank and 2/64 with literal zero. The positive-control criterion passed independently in A and B. The candidate set was balanced, giving 3.125% uniform chance. [Positive-control rows](positive_predictions.jsonl)

| Sample | Own hits | Own % [CI] | Donor hits | Zero hits | Own − donor, pp [CI] | Own − zero, pp [CI] |
|---|---|---|---|---|---|---|
| A | 21/32 | 65.6 [50.0, 81.2] | 0/32 | 1/32 | 65.6 [50.0, 81.2] | 62.5 [43.8, 81.2] |
| B | 20/32 | 62.5 [46.9, 78.1] | 0/32 | 1/32 | 62.5 [46.9, 78.1] | 59.4 [40.6, 78.1] |
| Pooled | 41/64 | 64.1 [53.1, 75.0] | 0/64 | 2/64 | 64.1 [53.1, 75.0] | 60.9 [48.4, 73.4] |

## First writer, by replication

The input is the causal mean of the final storage prefix presented to the writer. The deposit is its sparse, capped update. The updated bank includes the incoming state weighted by decay. A separate enrolled reader was calibrated for each replication, domain, site and representation using two labeled prototype contexts and a third calibration context. The mean symmetric margin M is positive when the relative scores favor the matching cues. Two-choice accuracy gives half credit for a tie. [Writer rows](writer_predictions.jsonl) · [Calibration](calibration.json)

| Domain | Rep. | Observed | M [CI] | Two-choice % [CI] | 32-way hits | Strong? |
|---|---|---|---|---|---|---|
| Familiar | A | input | 3.14 [2.66, 3.57] | 100.0 [100.0, 100.0] | 28/32 | PASS |
| Familiar | A | deposit | 0.22 [-0.05, 0.50] | 59.4 [46.9, 71.9] | 1/32 | FAIL |
| Familiar | A | bank | 0.22 [-0.05, 0.50] | 59.4 [46.9, 71.9] | 1/32 | FAIL |
| Familiar | B | input | 3.08 [2.71, 3.40] | 100.0 [100.0, 100.0] | 27/32 | PASS |
| Familiar | B | deposit | 0.09 [-0.12, 0.31] | 62.5 [53.1, 75.0] | 4/32 | FAIL |
| Familiar | B | bank | 0.09 [-0.12, 0.31] | 62.5 [53.1, 75.0] | 4/32 | FAIL |
| Unseen | A | input | 4.28 [4.02, 4.54] | 100.0 [100.0, 100.0] | 30/32 | PASS |
| Unseen | A | deposit | 0.72 [0.31, 1.13] | 78.1 [65.6, 90.6] | 2/32 | PASS |
| Unseen | A | bank | 0.72 [0.31, 1.13] | 78.1 [65.6, 90.6] | 2/32 | PASS |
| Unseen | B | input | 4.71 [4.47, 4.95] | 100.0 [100.0, 100.0] | 31/32 | PASS |
| Unseen | B | deposit | 0.23 [-0.04, 0.53] | 56.2 [43.8, 68.8] | 2/32 | FAIL |
| Unseen | B | bank | 0.23 [-0.04, 0.53] | 56.2 [43.8, 68.8] | 2/32 | FAIL |

The paired input-to-deposit declines were **40.6 pp** [28.1, 53.1] and **37.5 pp** [25.0, 46.9] for familiar cues in A and B. For unseen cues they were **21.9 pp** [9.4, 34.4] and **43.8 pp** [31.2, 56.2]. The unseen first deposit still met the strong-discrimination threshold in A. B’s 56.25% two-choice estimate left the replicated result unqualified. The first bank and first deposit yielded identical decisions on this sample.

## All five writers

Each row uses the correct representation for the margin and balanced two-choice accuracy. The exact columns give own and donor top-1 hits among 32 candidates, each out of 64 streams. Strong discrimination required at least 65% two-choice accuracy, a lower interval endpoint above 50%, and a lower margin endpoint above zero in each replication. Material loss required a strong earlier observation and a paired decline of at least 10 percentage points with a positive lower endpoint in each replication. Representation-specific calibration gives M units of reference score dispersion.

| Splice | Observed | Familiar M | Familiar 2-choice % | Familiar hits, own / donor | Gate | Unseen M | Unseen 2-choice % | Unseen hits, own / donor | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | input | 3.11 | 100.0 | 55 / 0 | PASS | 4.49 | 100.0 | 61 / 0 | PASS |
| 1 | deposit | 0.16 | 60.9 | 5 / 3 | FAIL | 0.47 | 67.2 | 4 / 2 | FAIL |
| 1 | bank | 0.16 | 60.9 | 5 / 3 | FAIL | 0.47 | 67.2 | 4 / 2 | FAIL |
| 2 | input | 3.19 | 96.9 | 51 / 0 | PASS | 3.77 | 100.0 | 58 / 0 | PASS |
| 2 | deposit | 0.33 | 60.9 | 3 / 0 | FAIL | 0.66 | 75.0 | 7 / 1 | PASS |
| 2 | bank | 0.32 | 59.4 | 0 / 2 | FAIL | 0.61 | 68.8 | 5 / 1 | FAIL |
| 3 | input | 3.05 | 93.8 | 40 / 2 | PASS | 3.71 | 98.4 | 56 / 0 | PASS |
| 3 | deposit | 0.15 | 59.4 | 6 / 2 | FAIL | 0.66 | 67.2 | 6 / 6 | FAIL |
| 3 | bank | 0.31 | 54.7 | 2 / 1 | FAIL | 0.73 | 73.4 | 8 / 1 | PASS |
| 4 | input | 2.99 | 95.3 | 48 / 0 | PASS | 3.57 | 98.4 | 57 / 0 | PASS |
| 4 | deposit | 0.49 | 62.5 | 6 / 1 | FAIL | 0.32 | 57.8 | 7 / 4 | FAIL |
| 4 | bank | 0.45 | 60.9 | 2 / 0 | FAIL | 0.66 | 64.1 | 10 / 1 | FAIL |
| 5 | input | 2.91 | 95.3 | 51 / 1 | PASS | 4.04 | 100.0 | 61 / 0 | PASS |
| 5 | deposit | 0.24 | 59.4 | 2 / 2 | FAIL | 0.59 | 65.6 | 9 / 2 | FAIL |
| 5 | bank | 0.39 | 57.8 | 2 / 1 | FAIL | 0.72 | 62.5 | 10 / 3 | FAIL |

Reciprocal exchange reverses M and complements balanced two-choice accuracy on every pair. The zero control had M = 0, two-choice accuracy 50%, and 2/64 exact hits per domain at every site. All ten within-site input-to-deposit declines passed the material-loss gate. Every other adjacent transition failed that loss gate. None of the fifteen familiar-minus-unseen advantage gates passed. In particular, the later gains at the second unseen deposit and third unseen bank occurred alongside new writes from downstream residual representations. They do not track a single deposit through time. [All replicated transitions and domain contrasts](GATES.md)

## Exact recall from the committed bank

The fifth updated bank is the committed bank at the end of the storage chunk. The enrolled reader has independent labeled references for every candidate in the matching domain. The transfer reader projects the original familiar ridge scores into token-embedding space without acquiring labeled examples of unseen cues. For familiar cues its original ridge coefficients already incorporate familiar labels. Each reader ranked 32 candidates on this test. [Reader implementations](writer.py) · [Raw matched scores](writer_predictions.jsonl)

| Domain | Reader | Rep. | Own hits | Own % [CI] | Donor hits | Zero hits | Recall gate |
|---|---|---|---|---|---|---|---|
| Familiar | Enrolled | A | 1/32 | 3.1 [0.0, 9.4] | 1/32 | 1/32 | FAIL |
| Familiar | Enrolled | B | 1/32 | 3.1 [0.0, 9.4] | 0/32 | 1/32 | FAIL |
| Familiar | Transfer | A | 3/32 | 9.4 [0.0, 18.8] | 1/32 | 1/32 | FAIL |
| Familiar | Transfer | B | 4/32 | 12.5 [3.1, 25.0] | 1/32 | 1/32 | FAIL |
| Unseen | Enrolled | A | 5/32 | 15.6 [6.2, 28.1] | 2/32 | 1/32 | FAIL |
| Unseen | Enrolled | B | 5/32 | 15.6 [6.2, 28.1] | 1/32 | 1/32 | FAIL |
| Unseen | Transfer | A | 0/32 | 0.0 [0.0, 0.0] | 1/32 | 1/32 | FAIL |
| Unseen | Transfer | B | 1/32 | 3.1 [0.0, 9.4] | 1/32 | 1/32 | FAIL |

At commit, enrolled own/donor/zero hits were 2/1/2 on familiar streams and 10/3/2 on unseen streams, each out of 64. The transfer reader scored 7/2/2 and 1/2/2 respectively. All four replicated enrollment/transfer gates failed. The original-grammar positive control passed, but it used a different readout and storage grammar. The evidence leaves the broad transferable-packet claim blocked.

After the additional two-token delay and key query, native own, donor, zero and reset each returned 2/64 correct among the candidates in each domain, with 0/64 unrestricted. Intact history yielded 58/64 candidate and 56/64 unrestricted hits for familiar cues, and 62/64 and 20/64 for unseen cues. Both intact gates passed in each domain. Each tested native packet-transfer gate failed. These interventions establish that Qwen could produce the cue with richer access on many of these streams. [Native outcomes and intervals](summary.json)

## What the drop identifies

Both domains first failed replicated strong discrimination at the first deposit, and the drop from its immediately preceding input qualified. The runner reconstructed each capped final-prefix deposit from the frozen projection outputs. The largest recorded recurrence discrepancy was zero in all four evaluation batches, and the fifth updated bank equaled the committed bank. [Capture log](timings.jsonl)

This localizes a loss in what the fixed enrolled readers could recover between those measured representations. Value projection, address selection, top-k weighting, rowwise capping and the change of reader occur together. The study did not intervene separately on those operations. The favorable later residual inputs show that the stream can still present a readable cue after an earlier poor deposit. The results leave open how another reader would perform and how much information remains in the full state. They concern one frozen checkpoint and graft, short synthetic contexts and the sampled cue sets.
