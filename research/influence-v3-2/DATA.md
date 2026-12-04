# v3.2 marked evaluation panels

The development source is the archived v3.0 development book. The fresh
qualification books use the v3.0 marked grammar. They test new identities
within familiar syntax. They do not test natural-language generalization.

| Panel | Delay seed | Groups | Competitor pool | Language prompts | SHA-256 of JSON |
|---|---:|---:|---:|---:|---|
| A | 321019 | 12 | 61 | 32 | `4240196e2d86d5fca15f677008e1e5cc4cb0124a2f26492d58797c621c63bfb8` |
| B | 322033 | 12 | 61 | 32 | `4c6975bd5279fbaf512f40cfcab3dbcda020d9f176730f0494710e0c1b01eb44` |

Each panel draws from one common vocabulary permutation (seed 320003)
without replacement across panels. The generator excludes the historical
v3.1 exclusion set and both v3.1 books, including the role and value
identities of all six earlier v3.0 books. It also excludes literal marker
IDs and language tokens from 38 archived v2.0–v3.1 books and both new
language panels. The two v3.0 conditional natural panels stay separate. Each book
contains 182 distinct role IDs and 283 distinct answer IDs. Each primary
key pair consists of two title-case single-token labels one letter apart.
The value tokens are uppercase codes. The original grammar markers, eight
layout variants, one- through four-token lengths, shared prefixes, repeated
tokens, two-key ambiguous questions, ignored questions and five-token
invalid writes are preserved. The language items are newly authored short
English prompts. Their next-token input prefixes are distinct from one another and from
the archived language inputs. During design, the structural check found
three duplicate prose prefixes. We replaced those prompts before freezing
the data, without using any model outcomes. This separation concerns
example identities and prompts. Qwen pretraining overlap is unknown.

## Vocabulary constraint

After exclusions and the inherited lexical filter, only 94 eligible
single-token uppercase codes of two to four letters remained. Allowing
five letters gives 399, and six gives 628. We used the shortest of those
three ranges that supports the 602 draws required by the original
generator. Each panel draws 61 competitor codes and 240 primary codes
before assigning intentional repeats and shared prefixes. The 3,313
eligible title-case role tokens need no extension. All codes still occupy
one token each. The changed lexical distribution limits comparisons of
absolute performance with earlier versions. All v3.2 arms receive the
same records.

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
python -B books32.py --model "$MODEL" --tokenizer "$TOKENIZER" --out "$FRESH_DIR"
python -B -m unittest -v test_books32
python -B -c "import pathlib,sys; a,b=pathlib.Path('panels'),pathlib.Path(sys.argv[1]); assert {p.name:p.read_bytes() for p in a.glob('*.json')} == {p.name:p.read_bytes() for p in b.glob('*.json')}" "$FRESH_DIR"
```

A second build into a temporary directory reproduced both JSON books and
their SHA-256 index byte for byte. All six design checks passed. These
checks establish data integrity and structural matching only.
