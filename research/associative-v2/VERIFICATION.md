# v2.0 verification and replay

The independent qualification program reproduced the PARTIAL decision from 2,048 matrix trials, 128 reference observations and 64 ordinary-language observations. It verified all 36 measured panel/seed/task cells. An independent development recount recovered all 40 development cells and the same additive-gated model selection. No model predictions were regenerated for these checks. [Qualification receipt](results/seal_recount.json) · [Development receipt](results/fit_recount.json)

**Regression scope.** On CPU, 30 v2 tests passed for matrix algebra and interference, finite bounds, literal donor comparisons, current-chunk encoding, cross-stream isolation, reset traces, deployment, training, qualification, and replay fixtures. The 32 v1.8 tests, 11 archive-correction tests and 37 v1.9 tests also passed. Regenerating the four panel files with the pinned local tokenizer reproduced both the original bytes and their manifest. The public evidence manifest verifies 41 result files. The 27 preregistered protocol/package files match their original commit. A local historical check verified the original 48 inventoried files (1,349,280,084 bytes), the 558/768 external decoder result and the prior native nulls. The branch diff leaves all historical evidence directories intact.

Development and qualification each ran once from their public freeze. The qualification process validated both selected tensor hashes before reading the held-out panels. There was no model rerun after qualification. Full reproduction requires the local loader and original pinned assets from the v1.9 setup. Public numerical replay requires no private assets. A portable interface checkpoint can be loaded from the local fit directory using the exact filenames in the freeze receipt. The public repository contains the training code and tensor digests. [Input and execution instructions](REPLAY.md) · [Checkpoint identities](results/freeze.json) · [Worker package versions](results/worker_environment.json)

## Commands from the repository root

```powershell
$pkg = "research/associative-v2"
python -B -m unittest discover -s $pkg -p 'test*.py'
python -B "$pkg/archive20.py"
python -B "$pkg/verify20.py" --panels "$pkg/panels" --stage fit --archive "$pkg/results/fit"
python -B "$pkg/verify20.py" --panels "$pkg/panels" --stage seal --archive "$pkg/results/seal"
python -B "$pkg/training_reconciliation.py" --archive "$pkg/results/fit" --tensor-demo
```

The additional frozen training CE check fails at its original tolerance on 206 updates. The supplementary command keeps those failures visible while continuing the other numerical checks. The separately recomputed supplemental receipt was byte-identical to the archived result, including the CPU arithmetic fixture. [Discrepancy report](TRAINING_RECONCILIATION.md) · [Every observed discrepancy](results/training_recount.json)
