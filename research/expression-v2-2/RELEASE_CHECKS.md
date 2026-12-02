# v2.2 evidence release checks

The native procedure ran from the [public preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/f0eee522d1a513cd785ca71734d39dc3fb2e002c). No holdout predictions entered the [development selection](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/480249a17240e26b7aace15fc9b672e83cd746d5). Both commits were published on main and the v2.2 review branch before their respective model stages. The achieved scientific decision is [HOLD](RESULTS.md).

The registered regression suites passed 28 v2.2 tests. The v2.1, v2.0, v1.8, v1.8.1 and v1.9 suites passed 22, 30, 32, 11 and 37 tests respectively. The tokenizer regenerated the entire train, development, A and B books and SHA-256 manifest byte for byte. All historical Qwen and interface checkpoint files remained local. The archive publishes their digests and permits replay of the supported measurements without the weights. [Evidence manifest](evidence_sha256.json) · [Launch and independent replay commands](REPLAY.md) · [Resource receipts](COSTS.md)

The public development provenance verifier independently checked all 96 geometry rows and 3,072 uses of the 52 admitted train-only witnesses, and the training recount reconstructed 2,304 updates and 13,824 native factual training decisions. The geometry replay checked 221 numerical bounds and fully rescanned two projected-vocabulary tables. The qualification verifier recovered the native HOLD in both panels and both seeds from the archived rows. It also reconstructed both-query accuracy, donor identity, candidate predictions and pointwise group intervals. [Geometry receipt](results/geometry_recount.json) · [Fit receipt](results/fit_recount.json) · [Sealed receipt](results/seal_recount.json)

Two additional descriptive outputs can be regenerated from the completed archive, using new output filenames. The plot uses Matplotlib. The error-transition analysis uses the Python standard library.

```powershell
$pkg = "research/expression-v2-2"
python -B "$pkg/transitions22.py" --raw "$pkg/results/seal/qualification.jsonl.gz" --out paired-replay.json
python -B "$pkg/plot_expression22.py" --summary "$pkg/results/seal/summary.json" --out paired-recall.png
```

The varied-grammar and two-token extension recorded zero trials under the registered gate. Any new intervention requires human review, fresh data and a separate budget. [Extension decision](results/seal/extension.json)
