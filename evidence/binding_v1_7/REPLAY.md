# Reproduction

Use the same local Q4_K_M GGUF, quantization library, historical splice adapter and offline surgery loader that produced v1.6. The frozen loader verifies their digests. Fact and query texts, native token IDs, the four input manifests, source code, raw numerical observations and candidate hashes are public. The local model and private fitted tensors are required only for full inference replay. [Input generation and tokenizer replay](PANELS.md) · [Model and prior study](../native_v1_6/REPLAY.md)

From the repository root, a CPU installation of Python 3.12, PyTorch and NumPy can run the tests and replay archived scores without a model. Use fresh destinations.

```sh
python -B -m unittest discover -s evidence/binding_v1_7 -p "test_*.py"
python -B evidence/binding_v1_7/analyze17.py --out fresh-native-summary.json
python -B evidence/binding_v1_7/verify17.py --archive evidence/binding_v1_7/audit --out fresh-historical-audit.json
```

Full model replay is a separate serial campaign. The Windows supervisor needs psutil. Its worker interpreter needs CPU PyTorch and the dependencies of the local loader. The development command must finish and its immutable selection receipt must be committed before final evaluation. These commands describe reproduction on a separately authorized run. The archived campaign ends at human review.

```powershell
$study = 'evidence/binding_v1_7'
$campaign = 'fresh-binding-v17'
$assets = @('--surgery-dir',$env:QWEN_SURGERY_DIR,'--model',$env:QWEN_MODEL,
            '--adapter',$env:PACKET_ADAPTER,'--decoder',$env:PACKET_RIDGE,'--ggml-lib',$env:GGML_LIB)
python -B "$study/guard17.py" --campaign $campaign --python $env:QWEN_PYTHON --stage development -- @assets
$receipt = Join-Path $campaign 'development/selection.json'
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $receipt).Hash.ToLowerInvariant()
python -B "$study/guard17.py" --campaign $campaign --python $env:QWEN_PYTHON --stage native -- @assets --selection $receipt --selection-sha256 $hash
python -B "$study/guard17.py" --campaign $campaign --python $env:QWEN_PYTHON --stage audit -- @assets
python -B "$study/analyze17.py" --campaign $campaign --out fresh-binding-summary.json
```

Each guard refuses an existing destination, measures local CPU time and peak memory, and counts elapsed time against the shared campaign budget. Prompt positions processed per worker-task second include packed counterfactuals, development and diagnostic overhead. They do not measure generation speed in a serving deployment.
