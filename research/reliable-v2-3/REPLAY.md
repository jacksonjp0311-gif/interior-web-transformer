# Reproduce v2.3

From the repository root, keep the preregistration, selection freeze and final evidence revisions separate. Use local CPU Python with NumPy, SciPy and PyTorch. The native fit and qualification additionally require the pinned Q4 GGUF, the original graft/loader, GGML library and historical fitted tensors. The public evidence and its recount can be inspected without redistributing those files.

```powershell
$pkg = 'research/reliable-v2-3'
python -B -m unittest discover -s $pkg -p 'test*.py'
python -B "$pkg/archive23.py"
python -B "$pkg/oracle23.py" --replay "$pkg/results/fit"
python -B "$pkg/oracle23.py" --report "$pkg/results/fit"
python -B "$pkg/verify_fit23.py" --archive "$pkg/results/fit" --panels "$pkg/panels"
# When sealed scoring was completed:
python -B "$pkg/verify23.py" --archive "$pkg/results/seal"
```

To regenerate token books without native inference, point the tokenizer at the pinned local model. Compare every byte against the public manifest.

```powershell
python -B "$pkg/panels23.py" --model $gguf --tokenizer $llamaTokenize --out $newPanelDirectory
```

For a native replay use separate clean checkouts or switch the clean checkout between the published stage commits. Use a new private campaign directory. The fit verifies both historical checkpoint pairs and writes its own outputs once. Worker pins include the exact model, loader, adapter and GGML binary. A sealed replay requires locally reproduced tensors whose hashes match the published candidate freeze. Independently recounting portable predictions does not reconstruct all vocabulary scores or optimizer states.

```powershell
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit)
# At the published preregistration revision
$rev = git rev-parse HEAD
python -B "$pkg/guard23.py" --python $workerPython --campaign $newCampaign --stage fit -- --published-commit $rev @inputs
# At the published selection revision, only if ready_for_seal is true
$rev = git rev-parse HEAD
python -B "$pkg/guard23.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $rev @inputs
```

The Windows supervisor enforces the registered CPU, process-tree memory, output and wall-time limits. Actual stage commits and costs are recorded with each completed stage. [Preregistration](PREREGISTRATION.md)
