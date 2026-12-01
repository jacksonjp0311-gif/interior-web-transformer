# Reproduction

Use Python 3.12 with NumPy for offline analysis. The runner fixtures use CPU PyTorch. These commands run from the repository root and use a fresh destination for regenerated inputs.

```sh
python -B evidence/read_v1_5/prepare.py --out fresh-v15-panels.json
python -B -m unittest discover -s evidence/read_v1_5 -p "test_*.py"
python -B evidence/read_v1_5/analyze.py
python -B evidence/transport_v1_4/verify_archive.py
```

The local model replay uses the v1.4 pinned GGUF, ggml library, three surgery loader sources, frozen adapter and frozen ridge. SHA-256s are enforced by the inherited loader. A fresh output directory is required. The supervisor interpreter needs psutil. The worker uses the same CPU PyTorch environment as the prior study. Direct testing of another checkpoint requires a separate study. [Historical loader verification](../matched/run_panel.py) · [Study protocol](PROTOCOL.md)

```powershell
$study = 'evidence/read_v1_5'
$workerArgs = @(
    "$study/run.py", '--surgery-dir', $env:QWEN_SURGERY_DIR,
    '--model', $env:QWEN_MODEL, '--ggml-lib', $env:GGML_LIB,
    '--adapter', $env:PACKET_ADAPTER, '--decoder', $env:PACKET_RIDGE,
    '--panels', "$study/panels.json"
)
python -B evidence/qualification_v1_2/guard_windows.py --python $env:QWEN_PYTHON --run-dir fresh-read-channel -- @workerArgs
```

Use the public numerical archive for routine replication. A fresh full scoring campaign requires a separate human decision. The archive contains synthetic observations, reference digests, counterfactual scores and environment-independent code. The original local model, adapter and ridge are prerequisites for reconstructing hidden states or carrying out interventions again.
