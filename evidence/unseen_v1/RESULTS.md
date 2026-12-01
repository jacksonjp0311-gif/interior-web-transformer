# Recall of cue identities held out from earlier packet studies

**The embedding reader failed the preregistered transfer criteria in both replications.** Among 32 candidates, it recovered 1/50 cues in A and 3/50 in B from the correct bank. It recovered 0/100 across the full vocabulary. Twin histories produced measurably different packet banks, but neither the external embedding reader nor Qwen’s native head reliably selected the value associated with the query key from those banks. Ordinary Qwen recovered 71/100 among the candidates when it could attend to the full history, and 29/100 across the vocabulary. [Preregistered protocol](PROTOCOL.md) · [Frozen study revision](https://github.com/jacksonjp0311-gif/interior-web-transformer/tree/9b33406ecd811022c6644e4ee62e5d89b36264d1)

## What each reader recovered

Each replication contained 25 twin pairs. The twins shared the key, distractors, delay and any other fact. Only the requested value differed. A used cue IDs 256–287 and B used 512–543. The embedding reader used the old fitted ridge scores and frozen vocabulary embeddings, without labeled examples from either new alphabet. The template reader had labeled reference banks for all candidates and used the query key. The oracle saw explicit target-and-key demonstrations in its input. [Inputs](inputs.jsonl) · [Scorer](run.py)

| Reader and condition | A, 32-way /50 | B, 32-way /50 | Pooled, 32-way /100 | A, full vocab /50 | B, full vocab /50 | Pooled, full vocab /100 |
|---|---:|---:|---:|---:|---:|---:|
| Embedding, own bank | 1 | 3 | 4 | 0 | 0 | 0 |
| Embedding, swapped bank | 0 | 2 | 2 | 0 | 0 | 0 |
| Embedding, zero bank | 2 | 2 | 4 | 0 | 0 | 0 |
| Native head, own bank | 2 | 2 | 4 | 0 | 0 | 0 |
| Native head, swapped bank | 2 | 2 | 4 | 0 | 0 | 0 |
| Native head, zero bank | 2 | 2 | 4 | 0 | 0 | 0 |
| Untouched Qwen, query after reset | 2 | 2 | 4 | 2 | 0 | 2 |
| Untouched Qwen, full context | 31 | 40 | 71 | 21 | 8 | 29 |
| Answer-exposed oracle | 50 | 49 | 99 | 49 | 47 | 96 |
| Native logit difference from zero bank, own | 3 | 1 | 4 | 0 | 0 | 0 |
| Native logit difference from zero bank, swapped | 2 | 1 | 3 | 0 | 0 | 0 |
| Enrolled template before query, own | 2 | 5 | 7 | — | — | — |
| Enrolled template before query, swapped | 1 | 3 | 4 | — | — | — |
| Enrolled template just after history, own | 3 | 5 | 8 | — | — | — |
| Enrolled template just after history, swapped | 2 | 1 | 3 | — | — | — |

The full vocabulary contained 248,320 tokens. The template dictionary defined only 32 candidates in each replication. Independent uniform guessing among 32 gives 3.125% expected accuracy. A swapped bank comes from a distinct donor cue and has its own empirical control score. [Predictions](predictions.jsonl) · [Counts, contrasts and strata](summary.json)

## Paired comparisons

Cells give percentage-point differences and 95% percentile intervals, except that the first row gives percent accuracy. Each bootstrap draw resampled whole twin pairs. The pooled calculation resampled within each replication, using 100,000 draws and seed 1705. An interval that collapses to zero describes the observed pairs and leaves equivalence on future streams unresolved.

| Outcome | A | B | Pooled |
|---|---:|---:|---:|
| Embedding own accuracy, 32-way | 2 [0, 6] | 6 [0, 12] | 4 [1, 8] |
| Embedding own minus swapped, 32-way | +2 [0, 6] | +2 [0, 6] | +2 [0, 5] |
| Embedding own minus zero, 32-way | −2 [−8, 4] | +2 [−4, 8] | 0 [−5, 5] |
| Native own minus swapped, 32-way | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| Native own minus zero, 32-way | 0 [0, 0] | 0 [−6, 6] | 0 [−3, 3] |
| Native logit difference, own minus swapped, 32-way | +2 [0, 6] | 0 [0, 0] | +1 [0, 3] |
| Template own minus swapped, just after history | +2 [0, 6] | +8 [0, 18] | +5 [0, 10] |
| Template own minus swapped, before query | +2 [0, 6] | +4 [−6, 14] | +3 [−2, 8] |
| Full context minus reset, 32-way | +58 [42, 74] | +76 [64, 86] | +67 [57, 77] |
| Full context minus reset, full vocabulary | +38 [22, 54] | +16 [6, 28] | +27 [18, 37] |
| Oracle minus full context, 32-way | +38 [22, 54] | +18 [6, 30] | +28 [18, 38] |
| Oracle minus full context, full vocabulary | +56 [40, 72] | +78 [64, 90] | +67 [57, 77] |

The primary rule required three lower endpoints in **each** replication to exceed their thresholds. The own-minus-swapped and own-minus-zero differences had to exceed zero and own accuracy had to exceed 3.125%. Each replication missed all three thresholds. Across the full vocabulary, both embedding contrasts were 0 [0, 0] in each replication. The additional unrestricted criterion also failed. The oracle scores measure how often the native head can produce the token when shown the answer. [Complete intervals and qualification decisions](summary.json)

## Where the signal was observable

**Storage and delay.** The distance between twin banks was positive in every pair. The mean Euclidean distance immediately after the history was 0.2972 in A and 0.2818 in B. Before the query it was 0.2394 and 0.2225. Among the 50 streams with a four-token delay, the mean fell from 0.2859 to 0.1688. The enrolled template recovered 5/50 on those streams immediately after history and 4/50 before query. One trial gained a hit and two lost one. The within-stream change was −2 percentage points [−8, +4] pooled, −4.17 [−12.50, 0] in A and 0 [−11.54, +11.54] in B. Low accuracy was already present at storage. These tests leave open what another readout could recover.

**Native retrieval and production.** The mean largest absolute change in a native vocabulary logit after swapping banks was 0.5061 in A and 0.2109 in B. The mean own-minus-swapped target log probability was −0.00994 and +0.00176 nats, respectively. No 32-way native choice changed across the 100 swaps. Two full-vocabulary choices changed and both still missed. The difference-from-zero logit readout was also near floor. This shows bank-sensitive logits with little evidence of target-specific retrieval. The intact-context and answer-exposed conditions show that Qwen could often produce the target under other input conditions. The experiment does not uniquely locate the packet failure in storage, access or the final projection. [Saved diagnostics and trial rows](predictions.jsonl)

## Interference and position

Each pooled stratum below contains 50 streams. Cells are correct 32-way predictions from each reader’s own input. Rows for different factors overlap. Single-fact histories used neutral placeholders in the unused record, so the one- and two-fact histories had matched lengths within each distractor setting.

| Stratum | Embedding | Native | Logit difference | Template after history | Template before query | Full context |
|---|---:|---:|---:|---:|---:|---:|
| One fact | 2 | 1 | 3 | 3 | 3 | 41 |
| Two facts | 2 | 3 | 1 | 5 | 4 | 30 |
| Zero extra history distractors | 2 | 2 | 1 | 5 | 4 | 36 |
| Two extra history distractors | 2 | 2 | 3 | 3 | 3 | 35 |
| No delay chunk | 3 | 2 | 1 | 3 | 3 | 34 |
| One delay chunk | 1 | 2 | 3 | 5 | 4 | 37 |
| Requested record first | 1 | 1 | 1 | 6 | 5 | 41 |
| Requested record second | 3 | 3 | 3 | 2 | 2 | 30 |

The two-minus-one-fact accuracy difference was zero for the embedding reader and −22 points for intact-context Qwen in the 32-way task. On full-vocabulary scoring, intact-context Qwen recovered 12/50 single-fact and 17/50 two-fact targets. It selected the *unqueried* fact on 12/50 two-fact streams among 32 candidates and on 4/50 unrestricted streams. Among 32 candidates the corresponding unqueried-fact counts were 2/50 for the embedding reader, 0/50 for native, 4/50 for the logit difference and 4/50 for the final template. These exploratory strata contain different contexts and target values, so the differences cannot isolate a causal effect of adding a fact. [All per-replication strata and intrusion denominators](summary.json)

## Scope, cost and provenance

The earlier closed-set reader recovered 69/100 familiar cues with its own bank and 1/100 with a swapped bank. This study changed the cue and neutral vocabularies, the keyed task format and the reader together. The difference between panels cannot be attributed solely to new cue identities. The embedding reader also ignores the query key and restricts its direction to the span of old cue embeddings. Each replication used one alphabet, 25 synthetic pairs and the same frozen fit. Novelty applies to earlier study inputs and labels. Prior exposure during Qwen pretraining is unknown. [Earlier matched panel](../matched/RESULTS.md) · [Current protocol](PROTOCOL.md)

One local CPU job completed all 100 streams with eight compute threads and no fitting. It took **786.515 seconds wall time** (13.11 minutes), with 4,686.438 sampled worker CPU-seconds and a peak process working set of **20.24 GiB**. Each committed packet bank occupied **524,288 bytes** (512 KiB). Logs and predictions accounted for 97,738 bytes. Limits were 30 minutes, 48 GiB of process working set and 1 GiB of new output. Timed stages included 86.98 seconds for template construction and plain queries, 149.75 for history, 60.87 for delay, 51.09 for native queries, 185.31 for ordinary full context and 211.29 for the answer-exposed oracle. Batch totals in the timing log overlap their component stages. These measurements describe this one CPU study, which includes diagnostics and template preparation. [Resource record](resource.json) · [Stage timings](timings.jsonl)

The full-vocabulary reader cached a 4,068,474,880-byte normalized embedding table. Its dense frozen ridge matrix occupied another 32 MiB plus a 256-byte bias. The enrolled dictionary's four centers and 128 centered prototypes require 132 MiB in float64. These are shared reader allocations across streams. The 512 KiB figure describes the persistent state of one stream. The measured process peak above also includes model inference, batch intermediates and temporary allocations. [Scoring implementation](run.py) · [Vocabulary dimensions](timings.jsonl)

The inputs, protocol, scorer and analysis were frozen before scoring. The archive check covered 48 original evidence files, and independent regeneration produced byte-identical inputs. The runner checked the model and adapter identities before inference. An independent raw-row tally matched every arm count. Computing the exact distribution of the resampled pair totals reproduced both endpoints of all 54 selected intervals across A, B and the pooled panel. To replay this cross-check from the repository root using the Python standard library, run `python -B evidence/unseen_v1/verify_archive.py`. [Independent verification](verify_archive.py) · [Input receipt](inputs-receipt.json) · [Replay instructions](REPRODUCE.md)

The next proposed panel would hold the single-fact grammar and distractor distribution fixed for familiar and new IDs, then compare true-cue versus paired-foil identification immediately after storage, after a delay and at the native head. Independent reference contexts would keep the storage measurement separate from the query examples. This cycle ends at human review. [Proposed experiment](../../WHITEPAPER.md#study-status-and-provenance)
