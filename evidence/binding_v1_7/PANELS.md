# English key–value panels, v1.7

Each split has four independent two-name contexts, 32 one-token candidate words and its own random seed. A fact is one unpadded English sentence. A query is the statement prefix for the requested name. The model must supply the next token after its last word. For example, a development history says “In the ledger, Thomas chose brick.” Its completion prompt ends with “In the ledger, Thomas chose”. The unrestricted head receives no list of answers. The candidate metric applies the fixed list only after the vocabulary logits are produced.

| Split | Seed | Fact / query tokens for contexts 0 through 3 | Sealed inputs |
|---|---:|---|---|
| Train | 170711 | 7/5, 8/6, 7/5, 8/6 | [Train](train.json) |
| Development | 170712 | 8/6, 7/5, 8/6, 7/5 | [Development](dev.json) |
| Replication A | 170713 | 7/5, 8/6, 7/5, 8/6 | [Qualification A](qualification_A.json) |
| Replication B | 170714 | 7/5, 9/7, 7/5, 9/7 | [Qualification B](qualification_B.json) |

## Crossed and single-cue controls

Let the keys be \(k_1,k_2\), and let \(a,b,c,d\) be four different one-token values. The order in which the two chunks are stored is chosen before scoring. Each split has two contexts with each storage order. Both queries are always indexed by key, regardless of storage order.

| Form | Assignments to \(k_1,k_2\) | Purpose |
|---|---|---|
| A | \(a,b\) | Original assignment |
| C | \(b,a\) | Crossed assignment with identical full token multiset |
| change1 | \(c,b\) | Change the first value with the second association fixed |
| change2 | \(a,d\) | Change the second value with the first association fixed |
| reverse | \(a,b\) | Reverse the two original chunks |
| single | \(a\), no second fact | Immediate one-fact baseline for the first key |
| single_donor | \(b\), no second fact | Change the one-fact bank on the same key and query |

Each name occupies one token inside its fact and one token inside its query. The answer occupies the penultimate token of its fact, immediately before the period. The multiset equality covers every token in the separately encoded chunks. For a single-value edit, the generator verifies that only that one answer token changed and that the other history is byte-for-byte identical in token IDs. The context file records key/value positions and answer labels for auditing and supervised training. A model-facing write takes the statement tokens, and a read takes only the saved bank and ordinary query tokens.

## Tokenization and inputs

The local vocabulary-only llama.cpp tokenizer reads the same complete Q4_K_M GGUF used by the checkpoint loader. The generator verifies its SHA-256, disables BOS insertion and escape processing, and uses the GGUF’s own pre-tokenization, vocabulary and merge rules. An ordinary answer includes one leading ASCII space, as in “ brick”. There is a leading space before every history or query, and no trailing whitespace on a query. The answer spelling presented in the manifests omits its one leading space for display. No chat wrapper, role marker, padding or special token belongs to a model prompt. An internal delimiter for batched vocabulary lookup is removed and checked before the IDs are returned. [Generator](panels17.py)

For every context the generator tokenizes all 32 possible complete query–answer continuations at both keys. It checks that the actual result equals the query token sequence plus exactly one answer token. For each form, key and 0/2/8/32 endpoint it also verifies that the concatenation of separately encoded storage chunks, actual intervening chunks and query exactly equals a single ordinary tokenizer call on their joined text. These are 648 checks per split, 2,592 across the four splits. The manifests preserve both the texts and the native IDs. The two fact chunks and the two queries within one context always have matching lengths. [Manifest hashes](panel_sha256.json) · [Offline structural tests](test_panels17.py)

Candidate values, queried names and name–value assignments are disjoint across train, development, A and B. Each split has two sentence constructions, four distinct named settings, and four independently arranged cue-free schedules. The two qualification replications also use different constructions. The exclusion list covers the earlier published synthetic cue panels and candidate IDs gathered in the generator. This establishes novelty within these registered studies; the original words and names may have appeared during Qwen pretraining or in other material. It also means split-to-split differences can involve both vocabulary and wording.

Candidate balance is defined at the level the design supports. Each split samples four distinct answer identities for each of four contexts. The two main values each occur once at each queried key across the A and C assignments. Each of the four roles uses each of the four candidate-rank quartiles exactly once across contexts. Eight identities are primary crossed targets and another eight are targets in the single-value edits. The other 16 are candidate distractors. This is not a panel with one true trial for every one of 32 identities. Reciprocal lanes, their two keys and their order controls share context and must remain paired for uncertainty estimates.

After both facts are stored, the ordinary distractor schedule contains 32 short, harmless sentences. At each measured nonzero endpoint, the competing fork replaces only its final ordinary sentence with a third-name statement whose word is outside the candidate set. All earlier chunks are shared with the ordinary branch. Competitor and ordinary endpoint sentences have equal native token counts. None of the distractor or competitor chunks contains a queried name token or registered candidate answer token. The competing fork is never continued into the next delay. A rotation of context index by one supplies a different context for diagnostic cross-context shuffling if used. Closed-loop main queries operate after clearing ordinary context. Intact competence uses the full joined ordinary text.

## Replay

Use a fresh output directory so the original manifests stay intact. The generator needs the pinned local GGUF and a local executable implementing llama.cpp's vocabulary-only tokenizer. The offline tests require the public repository files and Python.

~~~sh
python -B evidence/binding_v1_7/panels17.py --model /path/to/local-q4.gguf --tokenizer /path/to/llama-tokenize --out /path/to/fresh-panels
python -B -m unittest discover -s evidence/binding_v1_7 -p 'test_panels17*.py'
~~~

The registered GGUF SHA-256 is `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7`. Compare each output file’s digest with the registered manifest. [Manifest hashes](panel_sha256.json)
