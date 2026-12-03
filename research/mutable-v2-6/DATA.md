# Frozen token books for mutable recall

[Generator](panels26.py) | [Checksums](panels/sha256.json) | [Structural tests](test_panels26.py)

The four books are deterministic synthetic interventions. No Qwen forward pass, role prediction or answer score participates in their construction. All IDs represent the local Qwen tokenizer. They belong to the experiment harness. The deployed bank never receives a scoring annotation or keeps a token book.

| Book | Book seed | Groups | Competitor pool | Ordinary probes |
| --- | ---: | ---: | ---: | ---: |
| A | 261041 | 12 | 61 | 32 |
| B | 262043 | 12 | 61 | 32 |
| extraA | 263047 | 8 | 0 | 0 |
| extraB | 264049 | 8 | 0 | 0 |

The identity pool is shuffled once with Python seed 260013 and consumed without replacement across the four books in table order. The book seed initializes the sampler of competing-write orders. Layouts follow a fixed, balanced schedule. Model seeds are separate. The extra books have no competing-write sampler calls and are reserved for the conditional challenge.

## Identity controls

Candidates come from the repository's existing synthetic vocabulary, including capitalized and plural forms. The generator accepts only single tokens with a leading space. It excludes every v2.4 candidate ID, every v2.5 key, relation and value ID across all six splits including competitors, field and prefix tokens, and all tokens in the new language probes. The four books use disjoint sets of key, relation and value IDs, including distinct punctuation. This tests unseen role identities by token ID. A related spelling or inflection may have appeared previously. It makes no claim about Qwen's pretraining corpus.

Each primary group has distinct keys `K`, `J`, an absent key and distinct relations `R`, `T`. In the revision comparisons the two alternatives `A` and `B` have the same length and different last tokens. Three groups per primary panel use each length from one through four. Six groups share an initial token across alternatives. Six contain repeated content in `A` and a space-prefixed symbol in `B`. These categories overlap. The alternative `C` has length five minus the original length. Each direction of length change occurs six times. The pairs `C/E`, `U/D` and `X/Y` provide distinct equal-length alternatives for the changed span, the unrelated binding and the second relation respectively.

The harness renders records from the same group under both update orders. Layout bits switch key/relation order (4), move the word *today* from before the value marker to after the span (2), and switch field names (1). The marker triples are *owner, field, value* and *user, slot, entry*. Queries end at the value marker and omit *today*. The generator verifies all eight layouts against native tokenization, including joined query continuations. The layout and position annotations are for rendering and scoring. Only the resulting input sequence goes to the frozen selector.

Each primary panel has one pool of 61 distinct one-token competitor facts, each with its own key, relation and value. Every delay order samples 32 distinct rows from its panel's pool. Counts refer to presented writes. Selector failures and rejected transactions can reduce actual occupancy. Inference about revisions is conditional on this fixed pool. Repeated load levels on a common history are dependent observations. A sweep of all keys in that history does not supply 61 independent contexts. The ordinary probes use the last token of each newly authored line as the target.

The extra panels preserve familiar field names while adding *we note* or *we record* to writes and *please show* or *please give* to questions. These are limited phrasing changes. The same format permits the first generated answer to serve as the key for a second question. A rendered second-hop question with the expected intermediate key is suitable for a tokenizer consistency check only. The deployed second hop must use the actual generated intermediate result.

## Regeneration

From the repository root, point the variables at the local frozen model, tokenizer and a new output directory. This command reads the tokenizer metadata and hashes the model. It does not run inference.

```powershell
$p = 'research/mutable-v2-6'
python -B "$p/panels26.py" --model $gguf --tokenizer $llamaTokenize --out $freshDirectory
Get-ChildItem -LiteralPath $freshDirectory -Filter '*.json' | Get-FileHash -Algorithm SHA256
python -B -m unittest discover -s $p -p 'test_panels26.py'
```

The pinned GGUF SHA-256 is `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7`. The pinned Windows tokenizer executable SHA-256 is `49ac76768cc968b55096c3a2e97e7d5a5f1078c76f8ab06e1f79461eb9543fbb`. A clean local regeneration was compared byte for byte with the four books and their manifest. Portable structural tests require the inherited panel source and data, with no local model dependency.
