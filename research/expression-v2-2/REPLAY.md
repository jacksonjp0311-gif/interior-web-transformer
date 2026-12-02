# Reproduction

From the repository root, the portable evidence checks run on archived predictions. Install compatible local CPU Python, NumPy and SciPy for the geometry optimization. Software fixtures also need CPU PyTorch. Summary replay requires no native forward pass. A public results archive and decision are added after the supervised stages.

```powershell
$pkg = "research/expression-v2-2"
python -B -m unittest discover -s $pkg -p 'test*.py'
python -B "$pkg/archive22.py"
python -B "$pkg/oracle22.py" --replay "$pkg/results/fit"
python -B "$pkg/verify22.py" --provenance --archive "$pkg/results/fit"
python -B "$pkg/verify_fit22.py" --panels "$pkg/panels" --archive "$pkg/results/fit"
python -B "$pkg/verify22.py" --archive "$pkg/results/seal"
```

For native reproduction supply the same local Q4 GGUF, CPU GGML library, local surgery loader, original graft adapter and the v2.1 pair of winners. The inherited model, loader, library and adapter have digests fixed by the v2.0 runtime. The fitted ridge checkpoint names and digests are in [the v2.1 freeze](../interference-v2-1/results/freeze.json). The base model, original adapter, winning read parameters and all newly trained weights remain local. A matching native environment is required to regenerate model-wide logits and training state. The public archive contains numerical observations and tensor hashes.

```powershell
$inputs = @("--model",$gguf,"--surgery-dir",$loader,"--ggml-lib",$ggml,"--adapter",$graft,"--v21-fit",$oldFit)
# Check out the published preregistration revision in a clean worktree.
$rev = git rev-parse HEAD
python -B "$pkg/guard22.py" --python $workerPython --campaign $newCampaign --stage fit -- --published-commit $rev @inputs
# Use the matching published selection revision with the same local campaign.
$rev = git rev-parse HEAD
python -B "$pkg/guard22.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $rev @inputs
```

Run from a new campaign directory. Existing artifacts are write-once. Different seeds, environments or learned checkpoint hashes require a new prospective freeze and new holdouts. To reproduce the public panel bytes alone, use the pinned llama.cpp tokenizer.

```powershell
python -B "$pkg/panels22.py" --model $gguf --tokenizer $llamaTokenize --out $newPanelDirectory
```

[Protocol](PREREGISTRATION.md) · [Reader definitions](READERS.md) · [Development loss and selection](DEVELOPMENT.md) · [Geometry](MATH.md)
