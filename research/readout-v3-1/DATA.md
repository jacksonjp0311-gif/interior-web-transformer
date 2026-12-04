# v3.1 marked evaluation panels

The development source is the archived v3.0 development book. The fresh
qualification books use the v3.0 marked grammar. They test new identities
within familiar syntax. They do not test natural-language generalization.

| Panel | Delay seed | Groups | Competitor pool | Language prompts | SHA-256 of JSON |
|---|---:|---:|---:|---:|---|
| A | 311021 | 12 | 61 | 32 | `74d87dba173943bd472b59527aa94abdf5514a0522a0515c57265d092478809c` |
| B | 312023 | 12 | 61 | 32 | `774e6c65d37ebc69cf4e910b6e3cd3bb3e0b4a9f1c43aea1aa192b509c5bed96` |

Each panel draws from one common vocabulary permutation (seed 310003)
without replacement across panels. The generator excludes the historical
v3.0 exclusion set, role and value identities in all six v3.0 books,
grammar literals and token IDs in the 64 new language prompts. Each book
contains 182 distinct role IDs and 283 distinct answer IDs. Each primary
key pair consists of two title-case single-token labels one letter apart.
The value tokens are uppercase codes. The original grammar markers, eight
layout variants, one- through four-token lengths, shared prefixes, repeated
tokens, two-key ambiguous questions, ignored questions and five-token
invalid writes are preserved. The language items are newly authored short
English prompts. Their token sequences are distinct from one another and
from v2.6 and v3.0 language items. This separation concerns example
identities and prompts, with no claim about the backbone's pretraining.

Each group samples 32 distinct distractors from its panel's 61-association
pool. There are 12 primary groups per panel, 24 across both. Reusing one
group under multiple readers, swaps, revisions, seeds, occupancies or
delays does not increase this count. Shared competitor identities also
limit independence. The language prompts constitute a separate sample.
The JSON files include scoring metadata. Pass only the rendered current
input to inference, keeping answer fields and role annotations outside
the reader.

## Rebuild and check

Run from this directory with the pinned local GGUF and llama-tokenize
executable. Use a fresh output path outside the tracked panels. The
generator checks both SHA-256 pins, reads the GGUF vocabulary, and
round-trips rendered strings through the tokenizer. It performs no model
forward. The second command checks the committed books without a model.

```sh
python -B books31.py --model "$MODEL" --tokenizer "$TOKENIZER" --out "$FRESH_DIR"
python -B -m unittest -v test_books31
python -B -c "import pathlib,sys; a,b=pathlib.Path('panels'),pathlib.Path(sys.argv[1]); assert {p.name:p.read_bytes() for p in a.glob('*.json')} == {p.name:p.read_bytes() for p in b.glob('*.json')}" "$FRESH_DIR"
```

A second build into a temporary directory reproduced both JSON books and
their SHA-256 index byte for byte. All five design checks passed. These
checks establish data integrity and structural matching only.
