# Frozen v3.0 data design

[Generator](books30.py) · [Split hashes](panels/sha256.json) · [Structural tests](test_books30.py)

| Split | Sampling seed | Independent base groups | Ordinary next-token prompts | Purpose |
|---|---:|---:|---:|---|
| train | 300041 | 12 | 16 | Read calibration |
| dev | 300997 | 12 | 16 | Development only |
| A | 301021 | 12 | 32 | Marked records |
| B | 302023 | 12 | 32 | Independent marked records |
| naturalA | 303053 | 12 | 32 | Conditional English sentence tasks |
| naturalB | 304069 | 12 | 32 | Independent conditional English sentence tasks |

These are prospective books. Their presence does not mean all stages ran. The registered decision determines which panels are eligible for inference. All markers and phrasing patterns are specified in advance. The layouts are shared grammar, while the identities and base contexts of the splits are separate.

## Identity and context controls

The generator reads the local tokenizer vocabulary from the GGUF header, without loading weights into a model. It uses the pinned tokenizer to check rendering. It selects synthetic three- or four-letter capitalized identifiers for keys and relations and two- to four-letter upper-case code tokens for answers. Each occupies one leading-space token. The queried keys K and J are the same length and differ by exactly one letter. This is orthographic similarity. It provides no guarantee about embedding distance.

The allocation uses a deterministic global shuffle at seed 300003 without replacement. It excludes prior candidate and historical cue IDs via the inherited generators, all v2.5 and v2.6 key, relation and answer IDs, template literals and tokens in all current ordinary probes. Separated identities mean distinct token IDs in this tokenizer. Case folding, substrings, coincidental meanings of short codes and pretraining exposure are uncontrolled. The tokenizer metadata, original authored prose and authored templates are the only new data sources. No external corpus is needed.

Each group has two same-length alternatives A and B, a separate length-changing pair C and E, unrelated values U and D, and second-relation values X and Y. Three base groups per panel have each length from one through four. Some alternatives share prefixes or repeat internal tokens. C and E have length five minus the length of A. A case can store J as an intermediate value and then query J at a second relation. In a composed test the next key must come from the actual first emission.

Each book includes a common pool of 61 singleton distractor facts. A group samples 32 distinct distractor indices in order. Repeat measurements on the same group include paired answers and variants. Resample independent base groups within a panel and model seed. The shared distractor pool conditions this inference. The nested capacity sweep has one background per panel, so its many queries are dependent. The calibration and development books contain the same fields as evaluation to keep the data contract fixed, even when only a subset is used.

## Forms and negative inputs

The first four books preserve the two v2.6 marked record vocabularies. The final two use four ordinary sentence layouts for updates and four question forms. For example, the relation can precede the key in “The R label for K now reads V.” or follow it in “Please use V as the R label for K.” A question can begin with the key, category or a request. Each semantic item is inserted as a token span in the current sentence. All literals are disclosed to the parser. This measures controlled syntactic variation and binding with new identities. It does not measure extraction from arbitrary prose or transfer to undisclosed grammar.

The ambiguous input asks about two keys via concatenated marked prompts or a single English alternative question. The irrelevant near-match prefixes a valid request with an instruction to ignore it. The malformed update supplies five answer tokens at the correct key and relation, exceeding the four-token limit while leaving the intended binding identifiable. A distinct absent identifier allows a grammatical request for unavailable knowledge. None of these negatives requires guessing a hidden answer. Role annotations and desired answers belong to the scorer. Only rendered IDs of the current chunk and shared grammar enter the proposed parser.

The 160 ordinary probes use newly written sentences, with each last token reserved for loss measurement. Complete tokenized prompts are unique and different from the prior v2.6 prose. They are a small diagnostic sample of ordinary text.

## Regeneration

From the repository root use Python 3.11 or later. Set the variables to the licensed local copies of the pinned GGUF and tokenizer, and choose a destination that does not exist.

```powershell
$p = 'research/qualification-v3-0'
python -B "$p/books30.py" --model $gguf --tokenizer $llamaTokenize --out $freshDirectory
Get-ChildItem -LiteralPath $freshDirectory -Filter '*.json' | Get-FileHash -Algorithm SHA256
python -B -m unittest discover -s $p -p 'test_books30.py'
```

The GGUF digest is `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7`. The Windows tokenizer executable digest is `49ac76768cc968b55096c3a2e97e7d5a5f1078c76f8ab06e1f79461eb9543fbb`. A second generation in an empty temporary directory reproduced all seven files byte for byte, including the manifest digest `5419edb4eda5291d4d6f5476da0899d24dd7f4aa9d667b18541d98e2c64e5cdb`. Structural tests require the public inherited panels and no checkpoint.
