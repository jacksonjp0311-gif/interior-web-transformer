# Reproducing v2.5

The public archive contains numerical predictions, native winner and runner receipts, stop scores, confidence, address diagnostics, role predictions, controls and hashes. No model or private tensor is distributed. Use a full Git checkout for ancestry checks. The portable replay uses Python 3.11+ and NumPy. The tests require CPU PyTorch. Run from the repository root in separate interpreter processes.

```powershell
$p = 'research/ordered-v2-5'
python -B "$p/archive25.py" --history
python -B "$p/replay25.py" --history
python -B -m unittest discover -s $p -p 'test*.py'
```

The second command reconstructs the development choice, structural gates, exact and paired primary metrics, resource checks, history controls, eligibility, conditional outcomes and written diagnostic tables in a temporary directory. It compares them against the archive. For a source ZIP omit `--history`. To regenerate the chart with Matplotlib, use a fresh file outside the tree.

```powershell
python -B "$p/plot25.py" "$p/results" $newFigure
```

[Development replay](verify_dev25.py) · [Role audit](audit_selector25.py) · [Primary replay](verify25.py) · [Controls](controls25.py) · [Replacement](revision25.py) · [Integrity manifest](evidence_sha256.json)

The audits verify winners against recorded step decisions, targets against the books, reciprocal pairing, greedy stopping, ordinary NLL arithmetic, and clustered statistics. They cannot reconstruct the entire native vocabulary, current embeddings, gradients or wall-clock telemetry from those receipts. The compressed predictions contain the physical output for each assignment. Its reciprocal donor is the other assignment with all other identifiers fixed. The zero prediction is also linked to [disabled queries](results/seal/disabled.jsonl).

## Historical native replay

Native execution requires the pinned local Q4 GGUF, GGML library, loader directory, original adapter and v2.1, v2.2 and v2.4 private checkpoint directories. See the [asset digests](results/seal/runtime_resource.json), [environment](results/seal/environment.json) and [selector freeze](results/freeze.json). Use local Windows Python with psutil for the supervisor and the recorded CPU PyTorch environment for the worker. Assign all variables to legitimate local copies. The six public splits are now open and ineligible for fresh confirmatory testing.

To regenerate the token books with the matching tokenizer in a new directory and compare each digest with [the panel manifest](panels/sha256.json), run

```powershell
python -B "$p/panels25.py" --model $gguf --tokenizer $llamaTokenize --out $freshDirectory
Get-ChildItem -LiteralPath $freshDirectory -Filter '*.json' | Get-FileHash -Algorithm SHA256
```

The following are historical execution commands. Use a dedicated clean clone, unused campaign paths outside it, and an idle workstation. Use only the exact staged revisions. Keep reproduction separate from the original evidence.

```powershell
$fit = '841d53b58d00e355a1c073529fc13ec1c56105f0'
$seal = '0ff3de99c81d865281bdcd5e13caad925dc81399'
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit,'--v24-fit',$alignedFit)
git switch --detach $fit
python -B "$p/guard25.py" --python $workerPython --campaign $newCampaign --stage fit -- --published-commit $fit @inputs
# Compare the selection and reset receipts and both selector hashes before advancing.
git switch --detach $seal
python -B "$p/guard25.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $seal @inputs
```

The seal verifies the published freeze, tensors, reset and selection bytes. A changed runtime or serialization can trigger a mismatch. Preserve the difference. For a seal-only replay, copy the original private fit directory including its supervisor receipt into a new campaign as the fit subdirectory, then use the seal revision and command. Never overwrite earlier data. [Supervisor](guard25.py) · [Worker](run25.py) · [Protocol](PREREGISTRATION.md)
