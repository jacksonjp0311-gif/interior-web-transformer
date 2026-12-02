# Reproduction

Run the portable numerical verifiers from the v2.1 review checkout. The archived fit and seal directories hold the original numerical receipts. Native candidate scores, ranks, strongest rivals, full-vocabulary winners and normalization constants are forward-time receipts. Reranking every omitted irrelevant vocabulary logit requires the local runtime.

```powershell
$pkg = "research/interference-v2-1"
python -B -m unittest discover -s $pkg -p 'test*.py'
python -B "$pkg/verify_fit21.py" --archive "$pkg/results/fit"
python -B "$pkg/verify21.py" --panels "$pkg/panels" --archive "$pkg/results/seal"
python -B "$pkg/archive21.py"
```

Full forward reproduction requires the pinned private Qwen Q4 GGUF, GGML library and loader used in v2.0, its original packet adapter, and the two v2.0 additive-gated state dictionaries named and hashed in its freeze receipt. The genuine recurrent/attention reset check runs at every stage. A separate supervisor interpreter needs psutil. The worker requires CPU PyTorch and NumPy. Neither command downloads weights. [v2.0 prerequisites](../associative-v2/REPLAY.md) · [Checkpoint identities](../associative-v2/results/freeze.json)

Use a new local campaign directory, the preregistration commit to reproduce development, and the published selection commit for qualification. Set the paths to your own verified assets.

```powershell
$pkg = "research/interference-v2-1"
$inputs = @("--model",$gguf,"--surgery-dir",$loader,"--ggml-lib",$ggml,"--adapter",$legacySplices,"--v20-fit",$oldFit)
$rev = git rev-parse HEAD
python -B "$pkg/guard21.py" --stage fit --python $workerPython --campaign $newCampaign -- --published-commit $rev @inputs
# With the selection revision checked out and matching local candidate files
$rev = git rev-parse HEAD
python -B "$pkg/guard21.py" --stage seal --python $workerPython --campaign $newCampaign -- --published-commit $rev @inputs
```

The second stage validates the local selection, reset receipt and both winning tensor hashes against the published freeze. Differences in PyTorch/BLAS versions or hardware may change numerical predictions and serialized tensors. A changed fit requires a new prospective selection before any qualification. The existing holdouts already have published outcomes. [Protocol](PREREGISTRATION.md)

Regenerate the exact panel JSON in a fresh directory with the pinned local tokenizer.

```powershell
python -B "$pkg/panels21.py" --model $gguf --tokenizer $llamaTokenize --out $newPanelDirectory
```

For deployment, load the selected `Memory` from `memory21.py`, wrap it in `StreamMemory(runtime, model)`, call `store(current_token_ids)` once per chunk and `recall(current_query_ids)` for native logits. Reset the numerical stream with `reset()`. Timings from the development cache and timed one-stream deployed calls have different scopes.
