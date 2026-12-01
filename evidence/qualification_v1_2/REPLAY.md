# Replaying qualification v1.2.0

Run commands from the repository root. The offline analysis needs Python 3.12 and NumPy. It reads the frozen manifest, lane scores, benchmark predictions and language timings. The JSON result lists all primitive and dependent gates and the first unqualified writer observation. Each metric has a mean, a paired context-bootstrap 95% interval and a five-number distribution. Separate replications A and B determine the decisions. The stratified pooled results are descriptive.

```sh
python -B evidence/qualification_v1_2/analyze.py
python -B -m unittest discover -s evidence/qualification_v1_2 -p test_analysis.py
```

The form `analyze.py --folder fresh-campaign` scores local raw receipts against the sealed `panels.json`. Use `--allow-partial` to retain available complete suites after a resource stop. For input generation, provenance and tokenizer verification see the [input record](INPUTS.md). Run all fixture tests using the local CPU torch environment with `python -B -m unittest discover -s evidence/qualification_v1_2 -p "test_*.py"`. Writer and forward-path fixtures use small fabricated tensors.

## Locally reproducing inference

The scorer uses the v1.1.0 pinned loader chain for the local Q4_K_M GGUF, ggml CPU library, surgery source, adapter and affine ridge. A public copy of the raw numerical archive is sufficient to replay the analysis. Full inference additionally requires those exact local artifacts. No tokenization or model downloads are performed during inference. The Windows supervisor requires psutil, and the worker uses Python, PyTorch and NumPy. [Asset hashes](../matched/run_panel.py) · [Protocol](PROTOCOL.md)

For a separately authorized reproduction set the variables to the corresponding local paths. Supply a fresh destination. The helper appends the output directory to the worker command and enforces the resource limits from process start through teardown.

```powershell
$study = 'evidence/qualification_v1_2'
$workerArgs = @(
    "$study/campaign.py", '--surgery-dir', $env:QWEN_SURGERY_DIR,
    '--model', $env:QWEN_MODEL, '--ggml-lib', $env:GGML_LIB,
    '--adapter', $env:PACKET_ADAPTER, '--decoder', $env:PACKET_RIDGE,
    '--panels', "$study/panels.json"
)
python -B "$study/guard_windows.py" --python $env:QWEN_PYTHON --run-dir fresh-campaign -- @workerArgs
python -B "$study/analyze.py" --folder fresh-campaign
```

The worker records separate writer, original-grammar positive-control, MQAR and natural-language files. In writer score rows `a,b` always refer to the same two candidate IDs in lane order, `c` is the winner in the allowed 32-token alphabet, and `v` is the unrestricted native winner where defined. MQAR positions refer to the upstream query-logit index. Language positions refer to the target token. Latency and resident-memory readings are machine and load dependent.
