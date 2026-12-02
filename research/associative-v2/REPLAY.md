# Replay and local checkpoints

Start with a checkout of the published v2 review branch. Raw evidence lives in `results/`. The portable recount reads predicted IDs and archived logits. Recreating new predictions additionally requires the pinned local GGUF, the original private loader, and the frozen legacy adapter. Source and tensor hashes come from the v1.8 loader and each stage's runtime receipt.

## Offline verification

Run from the repository root with Python, NumPy and CPU PyTorch installed.

```powershell
python -B -m unittest discover -s research/associative-v2 -p 'test_*.py'
python -B research/associative-v2/archive20.py
```

The archive verifier hashes original bytes including line endings. The final results note gives the independent prediction recount command. A fixture pass concerns implementation behavior. Claim decisions must come from a completed study receipt.

## Rerunning the frozen source

Run the preregistration revision for development, using a new local campaign directory. Supply the same verified inputs as v1.9. On Windows a supervisor process with psutil enforces the stage caps. The worker interpreter needs the pinned CPU model dependencies. The parameters below are local variables you supply.

```powershell
$pkg = "research/associative-v2"
$rev = git rev-parse HEAD
$inputs = @("--model",$gguf,"--ggml-lib",$ggmlLibrary,"--adapter",$historicalAdapter,"--surgery-dir",$loaderDirectory)
python -B "$pkg/guard20.py" --python $workerPython --campaign $newCampaign --stage fit -- --published-commit $rev @inputs
```

Development writes its training traces and standalone CPU state dictionaries for each candidate. The file names include the arm and the seed. They contain only the new interface parameters and fixed address initializer. No Qwen weights are included. Install no external reader. To restore one locally, use `Memory.load(path)` and `StreamMemory(runtime, memory)` from the package. Call `store(ids)` for each new observation, then `recall(query_ids)` to obtain unrestricted native logits. Call `reset()` to erase the associative state.

The actual two-seed selection and its exact tensor hashes must be frozen before qualification. At the published selection revision, local tensors must match the registered bytes. The worker checks the clean revision, receipt, selected files and held-out panel digests before scoring. A numerical reimplementation with different bytes needs its own prospective freeze and must be reported separately.

```powershell
$rev = git rev-parse HEAD
python -B "$pkg/guard20.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $rev @inputs
```

To regenerate the panel bytes without inference, give the tokenizer executable for the same GGUF and a new output directory.

```powershell
python -B "$pkg/panels20.py" --model $gguf --tokenizer $llamaTokenize --out $freshPanelDirectory
```

Runtime CPU speed and the cost of full-history comparators can vary. The measured limits and observed stop reasons apply to the recorded workstation.
