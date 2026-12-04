# v3.3 marked evaluation panels

A and B test new identities in the original marked syntax. The earlier v3.0
train, development and conditional sentence books stay disjoint from the new
role and value identities. The fresh books do not establish natural-language
generalization.

| Panel | Delay seed | Primary groups | Competitors | Prose prompts | SHA-256 of JSON |
|---|---:|---:|---:|---:|---|
| A | 331019 | 12 | 61 | 32 | `6db7f60c84572a03d720237ecd196c5dc75c5751d24b4ac5caa3de5a5d90b482` |
| B | 332033 | 12 | 61 | 32 | `0a94814c0cd7660c7d9a8d4bd480055c3677ac7675c809b8d5918b1603243f03` |

The [generator](books33.py) draws without replacement across panels from a
common vocabulary permutation with seed 330003. It extends the v3.2 exclusion
set with both v3.2 books, omitting role and value identities from all six v3.0
books and both v3.1 panels as well. It excludes literal marker IDs, ordinary
language IDs from the 40 archived books in its pinned v2.0–v3.2 list and the
tokens of the 64 new prompts. All 64 new next-token input prefixes are distinct
from one another and the archived prose inputs. These controls concern the
study splits. Overlap with backbone pretraining is unknown.

Each panel has 182 distinct role IDs and 283 distinct answer IDs. All 12 key
pairs per panel use single-token title-case labels one letter apart. We
preserve v3.2's grammar markers, eight layout variants, one- through four-token
value patterns, repeated positions, shared prefixes, ambiguous and ignored
questions and invalid five-token writes. Each group samples 32 different
distractors from its panel's pool. There are 24 primary context groups across
the two panels. Reusing each under different revisions, assignments, reader
seeds or delays adds no independent contexts. The shared pool limits
independence, especially across the nested capacity probes.

The JSON books include target tokens and role annotations for scoring.
Deployment receives only rendered input tokens for the current operation.

## Vocabulary coverage

After exclusions and the inherited lexical filter, only 62 eligible
two-to-six-letter all-uppercase codes remained. Even permitting all lengths
left just 338. The unchanged generator needs 602 draws, including tokens
subsequently replaced by a shared prefix or repetition. Each panel uses 61
competitor draws and 240 primary draws.

We retained one-token alphabetic codes starting with a capital and requiring
at least one further capital, allowing lowercase letters elsewhere. At maximum
lengths six, seven and eight, the respective pool sizes were 229, 443 and 618.
We used the shortest sufficient range in that family, two to eight ASCII
letters. The 2,949 eligible three- or four-letter title-case role tokens need
no change. Of the 283 distinct answer IDs per panel, 122 in A and 124 in B
are entirely uppercase. The lexical shift limits comparisons across releases.
All v3.3 readers see the same records within each panel.

## Rebuild and check

Run from this directory with the pinned local GGUF and llama-tokenize binary.
Use an unused output directory. The generator verifies file hashes, reads
vocabulary metadata and checks the native tokenization of rendered questions,
writes and continuations. This step performs no model forward. The structural
tests need only the repository and Python.

```sh
python -B books33.py --model "$MODEL" --tokenizer "$TOKENIZER" --out "$FRESH_DIR"
python -B -m unittest -v test_books33
python -B -c "import pathlib,sys; a,b=pathlib.Path('panels'),pathlib.Path(sys.argv[1]); assert {p.name:p.read_bytes() for p in a.glob('*.json')} == {p.name:p.read_bytes() for p in b.glob('*.json')}" "$FRESH_DIR"
```

A second build into a temporary directory reproduced both JSON books and
their SHA-256 index byte for byte. All six [design checks](test_books33.py)
passed. These checks establish data integrity and structural matching only.
