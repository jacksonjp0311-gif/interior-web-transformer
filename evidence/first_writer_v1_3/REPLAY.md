# Replay the first-writer diagnostic

From the repository root, use Python 3.12 with NumPy to regenerate the analysis. The reader fixtures additionally use CPU PyTorch. All score analysis uses saved observations. The input generator instructions and fixed alphabets are in the [input record](INPUTS.md). The [protocol](PROTOCOL.md) defines the score directions, pairing and thresholds.

```sh
python -B evidence/first_writer_v1_3/analyze.py
python -B -m unittest discover -s evidence/first_writer_v1_3 -p "test_*.py"
python -B evidence/qualification_v1_2/verify_archive.py
```

The local scorer uses the v1.2 capture utilities and the frozen v1.1/v1.0 loader. The latter checks the digests of the Q4_K_M checkpoint, ggml CPU library, local surgery source, trained adapter and historical external ridge before inference. Full model replay requires these assets. The released score rows, references and numerical summaries contain synthetic identities, scores, measurements and winners. Full stage tensors are regenerated from the model and inputs. [Frozen asset checks](../matched/run_panel.py) · [Reference reader](../diagnostic_v1_1/run.py)

For a separately reviewed model replay on Windows, use a new output directory. Set the environment variables to the corresponding paths on that machine. The guard sets CPU affinity and offline flags, monitors all worker processes and adds `--outdir` to the worker invocation. Python, PyTorch, NumPy and psutil are required.

```powershell
$study = 'evidence/first_writer_v1_3'
$workerArgs = @(
    "$study/run.py", '--surgery-dir', $env:QWEN_SURGERY_DIR,
    '--model', $env:QWEN_MODEL, '--ggml-lib', $env:GGML_LIB,
    '--adapter', $env:PACKET_ADAPTER, '--decoder', $env:PACKET_RIDGE,
    '--panels', "$study/panels.json"
)
python -B evidence/qualification_v1_2/guard_windows.py --python $env:QWEN_PYTHON --run-dir fresh-diagnostic -- @workerArgs
python -B "$study/analyze.py" --folder fresh-diagnostic
```

Each keyed row retains the manifest fields, measured twin distance and own, swapped and zero scores at each stage. `a` and `b` index the cue IDs in twin order, and `c` is the 32-way winning ID. The `checks` field contains all 64 address scores, selected slot IDs and weights, cap divisors, directional comparisons and recurrence error. Positive-control scores come from the original familiar-only ridge. Replications use independent contexts and share one frozen model fit. Numerical runtime, RSS and bytewise floating-point reproducibility depend on the software and CPU.
