# Reproducing write-time alignment

Run from the repository root. Use a clean clone of the review branch, with the final commit pinned. No model, Internet access, tensor checkpoint, tokenizer or GPU is needed for the statistical and geometry recount. The portable checks use Python 3.11+ and NumPy. The synthetic test suite additionally uses CPU PyTorch. Use separate interpreter processes to avoid colliding earlier module names.

```powershell
$p = 'research/alignment-v2-4'
$r = "$p/results"
python -B "$p/archive24.py"  # Primary task only
python -B "$p/release24.py"  # Overall decision and token-position breakdown
python -B "$p/verify_fit24.py" --archive "$r/fit"
python -B "$p/verify_geometry24.py" --archive "$r/fit"
python -B "$p/verify_geometry24.py" --archive "$r/seal"
python -B "$p/verify24.py" --archive "$r/seal"
$o = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $o | Out-Null
python -B "$p/verify_alignment24.py" --archive "$r/seal" --out "$o/alignment.json"
python -B "$p/transitions24.py" --results $r --output "$o/transitions.md"
python -B "$p/plot_alignment24.py" --summary "$r/seal/summary.json" --recount "$r/seal_recount.json" --out "$o/recall.png"
python -B -m unittest discover -s $p -p 'test*.py'
```

The optional figure uses Matplotlib. The archive manifest binds every file under results. For machine-readable comparisons, pass a new file with `--out` to the fit or geometry verifier and `--output` to the seal verifier. Compare parsed JSON with [fit](results/fit_recount.json), [fit geometry](results/fit_geometry_recount.json), [seal geometry](results/seal_geometry_recount.json), [seal](results/seal_recount.json) and [alignment](results/alignment_recount.json). The native recount pairs the actual reciprocal scores before evaluating the bootstrap gates. The numerical audit reconstructs solver bounds from recorded extrema and Gram matrices. The alignment audit checks decomposition and sufficiency from stored scalar products. Neither audit reconstructs the frozen head from those summaries. The fit replay reconstructs updates from archived gradients. Forward logits, gradient generation, feature equality and physical resets depend on the native run.

## Original native environment

The guarded runs use private local assets. The exact model, adapter, GGML and loader digests appear in [runtime provenance](results/fit/runtime_resource.json), the earlier historical tensor digests in [environment](results/fit/environment.json), and the selected and comparator digests in the [freeze](results/freeze.json). Supply only legitimately held local copies. The old fit directories must contain the v2.1 ridge and v2.2 D checkpoints. Full native reproduction is conditional on those assets. Identical native predictions and tensor serialization across other hardware or library builds are not guaranteed.

To regenerate just the books with the same tokenizer and verify against [panel hashes](panels/sha256.json), use an unused directory outside the checkout.

```powershell
python -B "$p/panels24.py" --model $gguf --tokenizer $llamaTokenize --out $newPanelDirectory
Get-ChildItem -LiteralPath $newPanelDirectory -Filter '*.json' | Get-FileHash -Algorithm SHA256
```

The native commands below describe historical reproduction, separately from the portable audit. Use a dedicated clean clone with Git, the Windows supervisor Python with psutil, and the pinned PyTorch worker interpreter. Set all path variables locally. Use a new private campaign directory that does not yet exist. Confirm the workstation is idle. For fit reproduction, point $newCampaign to an unused private path. For seal reproduction, prepare a second unused location $sealCampaign by copying the original private fit subdirectory, including the tensors and guard receipt. The public books are now open and cannot be used as a new confirmatory split.

```powershell
$p = 'research/alignment-v2-4'
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit)
$fit = '0593aa7a391bc4830c967b1071ad97f629bce3d6'
$seal = '2ec0c66fb6034fdbf2371476480046ec76ee463b'
git switch --detach $fit
python -B "$p/guard24.py" --python $workerPython --campaign $newCampaign --stage fit -- --published-commit $fit @inputs
# A native seal replay requires the original private fit artifacts.
New-Item -ItemType Directory -Path $sealCampaign -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath $originalFit -Destination (Join-Path $sealCampaign 'fit') -Recurse -ErrorAction Stop
git switch --detach $seal
python -B "$p/guard24.py" --python $workerPython --campaign $sealCampaign --stage seal -- --published-commit $seal @inputs
```

The original guard verifies the exact published selection receipt, including its timing-dependent fields. For an exact seal replay use the private original fit directory with its original supervisor receipt and matching tensor hashes in a fresh campaign location. A fresh fit can have different timing or serialization and be correctly refused by this guard. Preserve that divergence. Never edit the old receipt to force acceptance.

[Protocol](PREREGISTRATION.md) · [Resource accounting](COSTS.md) · [Mathematics](MATH.md) · [Decision](RESULTS.md)
