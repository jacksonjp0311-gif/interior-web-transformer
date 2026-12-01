# Reproduction and review boundary

Use Python 3.12, NumPy, CPU PyTorch and psutil, the prior study's local CPU GGUF loader and its pinned weights. Use one development stage and one final stage in a fresh campaign directory. No external inference service or download is required. A model-free reconstruction of the numerical records uses the public observations. Run from the repository root.

```sh
python -B evidence/native_v1_6/panels.py --fresh-directory fresh-v16-inputs
python -B -m unittest discover -s evidence/native_v1_6 -p "test_*.py"
python -B evidence/read_v1_5/verify_archive.py
python -B evidence/native_v1_6/phase_a.py --verify-dir evidence/native_v1_6/development
python -B evidence/native_v1_6/analyze.py --out fresh-v16-summary.json
```

The public receipt binds selection to the development losses, base checkpoint and private fitted-candidate hashes. Replaying inference with a fitted winner requires reproducing the development stage locally. The candidate basis tensors and updates to the base model are excluded from this package. The original GGUF and local inputs retain their earlier hashes. The public package includes the named synthetic tasks and short human-written sentences. [Local loader and hashes](../matched/run_panel.py) · [Protocol](PROTOCOL.md)

```powershell
$study = 'evidence/native_v1_6'
$campaign = 'fresh-v16-campaign'
$assets = @('--surgery-dir',$env:QWEN_SURGERY_DIR,'--model',$env:QWEN_MODEL,
            '--ggml-lib',$env:GGML_LIB,'--adapter',$env:PACKET_ADAPTER,'--decoder',$env:PACKET_RIDGE)
python -B "$study/guard.py" --python $env:QWEN_PYTHON --campaign $campaign --phase development -- @assets
$receipt = Join-Path $campaign 'development/phase_b_selection.json'
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $receipt).Hash.ToLowerInvariant()
python -B "$study/guard.py" --python $env:QWEN_PYTHON --campaign $campaign --phase qualification -- @assets --selection $receipt --selection-sha256 $digest
python -B "$study/analyze.py" --development "$campaign/development" --qualification "$campaign/qualification" --out fresh-local-summary.json
```

The qualification command belongs after the prequalification selection commitment. Model runs stop at the two resource caps. Offline checks can be rerun without scoring the sealed suite again.
