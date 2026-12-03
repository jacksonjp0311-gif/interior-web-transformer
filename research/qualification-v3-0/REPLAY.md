# Reproduce the decision

## Portable audit

From a full checkout with Python 3.11+ and NumPy, run the following. Use the CPU PyTorch interpreter for the last line.

```powershell
$p = 'research/qualification-v3-0'
python -B "$p/replay30.py" --history
python -B "$p/ledger30.py"
python -B "$p/independent30.py" --directory "$p/results/resume/fresh" --panels "$p/panels"
python -B "$p/independent30.py" --directory "$p/results/resume/historical" --panels "research/mutable-v2-6/panels"
python -B -m unittest discover -s $p -p 'test*.py'
```

Omit `--history` for a source archive. Replay checks ancestry, frozen registration and continuation, disjoint split identities, ordinary prompt uniqueness, selection from development receipts, the two-part resource budget, state dimensions, all reached gates and the absence of downstream scores. The independent scorer derives current answers from the marked questions and histories, verifies physical donor pairing, recomputes emission and termination decisions, and checks the paired bootstrap by a separate calculation. The ledger command recomputes the published tables. For historical tests invoke unittest discovery once per research directory in its own process. See [test totals](results/fixture_totals.json).

The [fresh predictions](results/resume/fresh/predictions.jsonl.gz) have SHA-256 `5a2233919457684ffa1ee87853b67b5d3715078fb3414c0f97e99673c52cc8f6`. The [historical predictions](results/resume/historical/predictions.jsonl.gz) have SHA-256 `529075af469f27c9eb07e0888b14f587a77cec9e61b5745911d349c22d4c2935`. Each of 6,400 rows contains the current question, actual targets, outputs and matched controls. The physical swapped prediction is the alternative assignment for the same split, seed, group, task and question. There are also 3,000 role receipts counting seeds, 256 ordinary prompt checks and 288 rejection and repair observations. [Manifest](evidence_sha256.json)

## Native historical replay

This section documents the original execution, including the [pre-scoring interruption](CONTINUATION.md). Use a separate, clean Windows checkout, an unused campaign directory outside it and an idle host. The public panels are no longer blind. Historical replay does not qualify a new candidate. Do not reuse or overwrite an original campaign directory.

Match the [software versions and checkpoint hashes](results/resume/environment.json), [local Q4 GGUF, loader, adapter and GGML library](results/resume/runtime_resource.json) and [data generator](DATA.md). The supervisor needs psutil. Assign all variables to legitimate local assets. No network model loading is needed. Both commands take the same local model arguments.

```powershell
$p = 'research/qualification-v3-0'
$reg = 'a0f853f32014096c25d43df5a60aa01c967d102b'
$continuation = '8ef231fa91700812c1cf9ccb0da5e15c1ca4a6cf'
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit,'--v24-fit',$alignedFit,'--v25-fit',$selectorFit)
git switch --detach $reg
python -B "$p/guard30.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $reg @inputs
# Expected exit 1 at the legacy class collision, after calibration and before any panel scoring.
git switch --detach $continuation
python -B "$p/continue30.py" --python $workerPython --campaign $newCampaign --stage resume -- --published-commit $continuation @inputs
```

For a no-refit replay, start at the second checkout with an exact private copy of the original seal directory under a new campaign root, including the selected controllers, progress and guard receipts. The continuation requires the exact pre-scoring boundary and matching freeze bytes. Different numerical libraries, serialization or hardware can change hashes. Stop and report mismatches rather than substituting another checkpoint. Compare decoded rows and decisions, since compressed headers and timings can vary. No full native rerun is required for the portable checks. They verify archived decisions and cannot reconstruct omitted vocabulary logits, activation tensors or private weights.
