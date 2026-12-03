# v2.5 token books

The [generator](panels25.py) loads the pinned Q4 file for tokenization only. It uses the same native tokenizer wrapper as v2.4, stable sorted pools and Python's seeded sampling. It checks single-token fields and verifies the exact tokenization of complete records and of each primary answer after its query. Text, spans and reciprocal labels in these books are for dataset construction, supervised training or scoring. The deployed interface receives only the actual current chunk IDs.

| Split | Seed | Twin groups | Groups at each length | Different primary value token IDs | Groups sharing a first token |
|---|---:|---:|---:|---:|---:|
| train | 251071 | 64 | 16 | 225 | 24 |
| dev | 252071 | 16 | 4 | 57 | 6 |
| A | 253071 | 12 | 3 | 42 | 6 |
| B | 254071 | 12 | 3 | 42 | 6 |
| extraA | 255071 | 8 | 2 | 29 | 3 |
| extraB | 256071 | 8 | 2 | 29 | 3 |

The conditional books are frozen alongside the primary books. Their existence does not imply that qualification opened them for inference. The books are public, with [SHA-256 receipts](panels/sha256.json). Sealing refers to the scoring protocol and disjoint allocation. There is no cryptographic secrecy.

## Matched factorial design

Each group has two distinct one-token keys, one relation and two values of equal length, from one to four tokens. Assignment 0 uses the original pair and assignment 1 exchanges the entire answers. For a single fact the same query key therefore receives different values. For two facts both reciprocal histories contain the same token multiset. Their order is shuffled once per group. Each completed answer has a different last token from its twin. This permits identical prefixes while preserving a distinguishable target. Some three- and four-token values contain repeated words or a space-prefixed punctuation token. Punctuation is deliberately part of the target even when it is unusual in ordinary prose.

Each group contains eight combinations of three binary factors. The field words and the examples here describe a synthetic record language. A space precedes each token, including the first.

| Factor | Level 0 | Level 1 |
|---|---|---|
| Key location | `owner K field R` | `field R owner K` |
| Value location | `today value V` | `value V today` |
| Wording | `owner`, `field`, `value` | `user`, `slot`, `entry` |

A primary query uses the first two fields and the value marker. It is identical under both value locations. Swapping key and relation fields changes the key index from 1 to 3 and the relation index from 3 to 1 in both fact and query. Moving the value changes its zero-based start from 6 to 5 and leaves both earlier fields fixed. Its last token is either final or followed by a single suffix token. Wording changes none of those indices. The underlying labels, question identity, write order and competing history are held fixed across all interventions. The three factors are crossed, although moving a key also moves its relation and changes both STORE and READ. This design cannot attribute such a change to one of those two operations in isolation.

Each split has 32 different competing single-token facts, each with a distinct new key and value. Each group assigns them a fixed permutation. The delays use nested prefixes of this permutation. The absent query targets a third, never-stored key with the same relation. The two conditional books prepend a one-token variant of archived or recorded to facts and find to queries, shifting the field positions while retaining the explicit role vocabulary. They also provide a second relation on the first key, paired with the other answer. These are modest structured paraphrases.

## Independence and limits

The six split-specific sets of key, relation and value IDs are mutually disjoint, including competing and absent identities. The same four relation IDs can recur within each split. All content IDs exclude the v2.4 candidate vocabulary and the ordinary-language probes. Markers intentionally recur across splits to enable a schema learner. The 192 short ordinary-language probes are newly written and distinct in token space from v2.0–v2.4 probes. Each split has 32. No assertion about pretraining exposure follows.

A and B each supply 12 twin clusters with three groups per length. The eight interventions, two assignments, repeated query keys, two fits and delay prefixes reuse those same groups. They do not multiply the sample of independent contexts. Intervals can be especially coarse for length-specific estimates. Repeated key markers, space-prefixed words and short bounded spans mean that even perfect outcomes here would describe this explicit schema. They cannot establish unrestricted semantic parsing.

[Panel fixtures](test_panels25.py) · [Synthetic interface fixtures](test_engine25.py)
