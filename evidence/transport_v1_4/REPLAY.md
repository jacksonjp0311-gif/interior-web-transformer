# Replaying the v1.4.0 transport study

Offline analysis uses Python 3.12, NumPy and the published synthetic observations. Tensor fixture tests also need CPU PyTorch. Run from the repository root.

```sh
python -B evidence/transport_v1_4/prepare.py --out fresh-v14-panels.json
python -B -m unittest discover -s evidence/transport_v1_4 -p "test_*.py"
python -B evidence/transport_v1_4/analyze.py
python -B evidence/first_writer_v1_3/verify_archive.py
```

The generator requires a fresh output file and prints the SHA-256. An isolated instance of the earlier panel sampler uses the new seeds, cue bands, neutral pools and exclusions. [Digest](panels.sha256) · [Frozen protocol](PROTOCOL.md) · [Generator](prepare.py)

Each keyed row includes a target and donor, twin scores, bank interventions, candidate and unrestricted winners where defined, all 32 candidate logits for output-based methods, write receipts and three sets of 32 predicted and measured counterfactual deltas. Enrolled readers rank only 32 candidates. The calibration receipt records stage-reader and transport-factor fingerprints, factor shapes, reference energy, step sizes and held-out validation deltas. Raw hidden states, packet banks and diagnostic factors can be regenerated with the hash-matched local assets. [Derivation and reference implementation](LENS.md)

For a separately reviewed full model reproduction on Windows, provide the original local Q4_K_M GGUF, ggml library, surgery source, adapter and historical affine ridge. The loader checks their hashes. The supervisor interpreter requires psutil, the worker requires the pinned CPU PyTorch environment, and the run directory must be fresh. CPU kernel selection, quantization library and batching can affect numerical reproducibility. The run archives checks on singleton/batch and reciprocal-swap agreement. [Loader digests](../matched/run_panel.py) · [Supervisor](../qualification_v1_2/guard_windows.py)

```powershell
$study = 'evidence/transport_v1_4'
$workerArgs = @(
    "$study/run.py", '--surgery-dir', $env:QWEN_SURGERY_DIR,
    '--model', $env:QWEN_MODEL, '--ggml-lib', $env:GGML_LIB,
    '--adapter', $env:PACKET_ADAPTER, '--decoder', $env:PACKET_RIDGE,
    '--panels', "$study/panels.json"
)
python -B evidence/qualification_v1_2/guard_windows.py --python $env:QWEN_PYTHON --run-dir fresh-transport -- @workerArgs
python -B "$study/analyze.py" --folder fresh-transport
```

All learned model parameters stay frozen. The six rank-four diagnostic maps use the independent reference streams only. The local estimator and the reference implementation use different position distributions and handle final normalization at different points. [Anthropic reference revision](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e)
