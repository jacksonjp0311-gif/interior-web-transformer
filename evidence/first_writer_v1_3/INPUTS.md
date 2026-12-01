# First-writer diagnostic inputs

The sealed panel has SHA-256 `ff5849eafcf5fc701f0b86bc92540d7fa005b291eebd935b5acd1d72f9caa6c1`. Replications A and B use Python random seeds 20270311 and 20270312. A four-token storage chunk has the same grammar in both domains. The original-grammar positive control uses its own seed stream at replication seed plus 10,000. [Panel](panels.json) · [Generator](prepare.py) · [Historical input archive](../qualification_v1_2/panels.json)

| Array | Independent contexts per replication | Streams across A and B | Contents |
|---|---:|---:|---|
| `keyed` | 16 | 128 | Two familiar twins and two unseen twins per context. Only the cue changes within each pair. |
| `references` | 3 | 384 | Two labeled prototype contexts and one labeled scale-calibration context, each crossed with all 32 candidates in both domains. |
| `positive` | 16 | 64 | Original copy grammar using familiar cues and a fresh odd-ID distractor triple for each twin pair. |

The keyed storage history is `[neutral, 100, cue, neutral]`. Each quartet uses the same neutral IDs, relative cue offsets and token positions across domains. A two-token delay and a one-token key query are recorded to match the earlier task definition. The first-writer measurements end with storage. Familiar IDs are 0–31, and unseen IDs are 16384–16415 in A and 16416–16447 in B. Every candidate occurs exactly once per domain and replication in keyed evaluation. Reciprocal donors belong to the same domain and context. A twin pair is the experimental unit for bank swaps. A matched quartet is the resampling unit for comparisons between domains.

The generator reserves four disjoint neutral ID pools. It excludes every recorded token ID from the earlier synthetic panels and v1.2 language inputs before sampling new neutral IDs. Each reference context uses the same two neutrals for every cue. The 12 distinct reference neutrals and 128 distinct keyed evaluation neutrals are mutually disjoint. The new cue IDs are absent from the historical input inventory. The enrolled diagnostics explicitly use labeled references for those new cues. Exposure during Qwen pretraining is unknown.

The positive control stores `[cue, distractor, distractor, distractor]` and uses the same history within each pair apart from the cue. Distractor IDs are odd and lie between 33 and 63. The input inventory excludes 154 eligible distractor triples already excluded by v1.2 and all 32 extra triples scored in its positive control. The 32 new triples are unique across both replications. Identical familiar labels across the original and keyed grammars are intentional. [Prior exclusion provenance](../qualification_v1_2/INPUTS.md)

## Reproduce the panel

From the repository root with Python 3.12, choose a fresh file for `--out`. The generator checks the SHA-256 digests of the earlier public inputs, validates matching and exclusions, writes UTF-8 with LF line endings and prints the output digest. The tests reproduce the bytes and reject invalid donors, reuse of earlier triples and mismatched or leaked contexts. These commands require only Python’s standard library. [Input-only tests](test_design.py)

```sh
python -B evidence/first_writer_v1_3/prepare.py --out fresh-panels.json
python -B -m unittest discover -s evidence/first_writer_v1_3 -p test_design.py
```
