# Reproducing the unseen-cue study v1.0.0

Run commands from the repository root. The initial checkpoint for the study is `70fb9e23d465371839fad41360a1afafa160b63d`. [Frozen design](PROTOCOL.md) · [Input provenance](inputs-receipt.json)

## Replay without model weights

With Python 3.12 and NumPy available, these commands run the analysis tests and recompute the results from the archived predictions. No network connection is required.

```sh
python -B -m unittest discover -s evidence/unseen_v1 -p test_analysis.py
python -B evidence/unseen_v1/analyze.py --inputs evidence/unseen_v1/inputs.jsonl --predictions evidence/unseen_v1/predictions.jsonl
```

For a resource-aborted run, the analyzer accepts `--allow-partial` to describe completed twin pairs. Qualifications apply only to a complete prespecified suite. The same pair is kept together when computing every paired interval.

## Recreate the synthetic inputs

The input list is already provided. To regenerate it in an empty directory from the two fixed seeds, supply the original closed-set probe's train/test input manifest. The generator checks earlier public native and matched inputs in the repository, and records the additional manifest's digest in its receipt.

```powershell
python -B evidence/unseen_v1/prepare.py --probe-manifest $env:OLD_PROBE_MANIFEST --out fresh-input-replay
Get-FileHash fresh-input-replay/inputs.jsonl -Algorithm SHA256
```

The expected digest is `0b568e1746db3e27143ca55038a9e7e55551607de17bfe6aa8fbee42f04f694c`. Both cue sets and all neutral tokens are disjoint from the prior study's input IDs. Keys 100 and 101 are common to the two replications.

## Reproduce frozen inference locally

The original run uses Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, the local Q4_K_M GGUF and a compatible ggml CPU library. The runner checks the frozen model, ggml library, prior-write-gradient adapter, original ridge coefficients, local surgery modules and manifest against their expected hashes. Weight files and the local surgery checkout are separate prerequisites. Exact original source digests are in the [frozen runner dependencies](../matched/run_panel.py). The score archive can be analyzed without any of these private local assets.

For an authorized reproduction on Windows, set the following environment variables to the corresponding existing local paths: `QWEN_PYTHON` (the Python environment with torch and NumPy), `QWEN_SURGERY_DIR`, `QWEN_MODEL`, `GGML_LIB`, `PACKET_ADAPTER` and `PACKET_RIDGE`. Use a fresh output directory. The supervising Python environment needs psutil.

```powershell
$study = 'evidence/unseen_v1'
$digest = '0b568e1746db3e27143ca55038a9e7e55551607de17bfe6aa8fbee42f04f694c'
$scoreArgs = @(
    "$study/run.py", '--surgery-dir', $env:QWEN_SURGERY_DIR,
    '--model', $env:QWEN_MODEL, '--ggml-lib', $env:GGML_LIB,
    '--adapter', $env:PACKET_ADAPTER, '--decoder', $env:PACKET_RIDGE,
    '--manifest', "$study/inputs.jsonl", '--manifest-sha256', $digest,
    '--pairs-per-batch', '10'
)
python -B "$study/guard_windows.py" --python $env:QWEN_PYTHON --run-dir fresh-inference-replay -- @scoreArgs
python -B "$study/analyze.py" --inputs "$study/inputs.jsonl" --predictions fresh-inference-replay/predictions.jsonl
```

The guard enforces eight eligible logical CPUs and checks the 30-minute wall-clock, 48-GiB process working-set and 1-GiB output ceilings. Its resource receipt includes peak working set and sampled CPU seconds. Per-stage timings come from the scorer's log. Numerical and timing behavior can vary across compute backends. Record any differences against the pinned inputs and predictions.
