# Qualification panel inputs

The frozen JSON file has SHA-256 `2bb754d0ff75598fd9c5ce10319b4de52ac965e0afd644b58be2764eaed05cf8`. Replications A and B use seeds 20270211 and 20270212. The file contains evaluation inputs, labeled enrollment contexts, tokenization provenance and historical exclusions. [Panels](panels.json) · [Generator](prepare.py) · [Input tests](test_design.py)

| Array | Rows | Design |
|---|---:|---|
| `keyed` | 128 | Each of 16 contexts per replicate contains two familiar and two unseen streams. The four share a neutral context and the candidate offsets match between domains. |
| `references` | 384 | Two labeled prototype contexts and one labeled calibration context per replication, each crossed with all 32 candidates in each domain. |
| `positive` | 64 | Sixteen familiar twin pairs per replication on the historical cue-plus-three-distractors format. |
| `mqar` | 16 | Four independent base sequences per replication at each of two and four stored facts. Every stored key is queried once, giving 48 labeled query positions. |
| `language` | 16 | Eight original English sentences per replication, each with eight Qwen tokens. The chunk boundary comes after the fourth token. |

## Keyed recall and historical control

The keyed history is `[neutral, 100, cue, neutral]`, followed by one two-token neutral delay chunk and query `[100]`. The familiar candidates are 0–31. The unseen candidates are 4096–4127 in A and 4128–4159 in B. They are new to the earlier synthetic panels and are explicitly enrolled in the reference reader. The model's pretraining exposure is unknown. Evaluation, enrollment and additional MQAR delay tokens use separate neutral pools above 8192. Per replication each candidate appears exactly once in keyed evaluation. Within a context the two lanes differ only in cue identity. Donors are reciprocal within a domain and context. [Preceding keyed design](../diagnostic_v1_1/PROTOCOL.md)

The historical control uses one familiar cue followed by three odd distractors from 33–63, then a common fourth odd query token. Each replication uses each of the 32 cues exactly once. Swapping twin banks holds the distractor history and query fixed and changes which cue was stored. All 32 new history triples are distinct. The generator reconstructed the smoke training/evaluation streams and prior adapter training stream, and checked the original native panels, both ridge-classifier splits and the subsequent matched panel. Ordered triples shifted inside longer historical filler sequences also count toward exclusion. Their union contains 386 triples, of which 154 are all odd. All 154 are recorded as synthetic token IDs in `metadata.positive_exclusions.excluded_odd_triples` so the disjointness check works without private artifacts. This panel preserves the earlier task format with a new sample. [Earlier positive control and evaluation](../matched/RESULTS.md) · [Historical stream reconstruction](../matched/prepare_manifest.py)

## Zoology multi-query associative recall

The base rows use the one-pass MQAR generator published by Arora, Eyuboglu and colleagues. We used the authors' repository at commit `1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb`. The SHA-256 of the raw Python source is `c53c345895a1c153df5461a5f4a812f507d4f7f3894b391028e3a467e3fe6bf3`. During preparation the independently expressed generator ran alongside that exact upstream function. All 16 input arrays and all 16 label arrays agreed element for element. The upstream code is available from its authors. [Zoology paper](https://arxiv.org/abs/2312.04927) · [Pinned generator](https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/data/multiquery_ar.py)

The sequence length is 16, vocabulary size is 64, and the power exponent parameter is 0.01. There is one prefix pass and `random_non_queries=False`. Each group uses seed `replicate_seed + 100 × fact_count`. The first `2 × fact_count` tokens contain alternating distinct keys from 1–31 and distinct values from 32–63. Later queries appear in the assigned suffix slots, with zero filler. The label at query position `p` is the value to score against the logit at `p`. The array contains −100 at unscored positions. Candidate ranking uses all 32 possible values. Each result must identify whether it covers a restricted rank, a vocabulary-wide outcome, or a token probability.

The packet, donor and extra-delay interventions are specific to this study. Each base sequence has a separate two-token neutral delay field. That field is outside the official array and its labels. Donors share the replication, sequence length and fact count. The small dimensions and evaluation-only protocol limit comparisons with the larger published training studies. [Authors' example configurations](https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/experiments/mqar_example_configs/original_mqar_configs.py)

## English text and tokenizer

The sixteen English sentences were written for this study with AI assistance. They are short, neutral descriptions of everyday scenes. They provide a small teacher-forced language-loss and matched-length latency check. General corpus quality requires separate evidence.

The local llama.cpp `llama-tokenize` utility read the vocabulary of the hash-verified Qwen3.6-35B-A3B Q4_K_M GGUF. Its build reported commit `b29c606e2` and build 10964. The run disabled BOS insertion, special-token parsing and escape processing. For each individual sentence the generator concatenated the tokenizer's emitted piece bytes and verified exact equality with the original UTF-8 bytes. It then recorded the corresponding eight IDs, including punctuation. All 16 round trips passed. Only vocabulary processing ran during tokenization. The GGUF and executable digests are in `metadata.language`. [Pinned environment and model provenance](../manifest.json)

## Replay

The input-only tests use Python and NumPy and can be run from the repository root.

```sh
python -B evidence/qualification_v1_2/test_design.py
```

Full regeneration also requires PyTorch, the original local surgery source and classifier input manifest, the local Q4 GGUF, the existing tokenizer and a local copy of the pinned upstream generator. Obtain the upstream Python file from the linked revision. Set the environment variables in the following command to those local files. The generator validates the original hashes, reads only identifiers from historical rows, uses a fresh output file, and writes UTF-8 JSON with LF line endings.

```powershell
python -B evidence/qualification_v1_2/prepare.py --surgery $env:SURGERY_PY --probe-manifest $env:PROBE_INPUTS --model $env:QWEN_MODEL --tokenizer $env:LLAMA_TOKENIZE --zoology-source $env:ZOOL_MQAR --out fresh-panels.json
```

The complete-file hash includes the tokenizer executable digest. Another tokenizer build may yield identical sentence IDs and different provenance bytes. The pinned build and generator inputs reproduce the canonical panel. Model files, binaries and third-party generator source stay outside the published package.
