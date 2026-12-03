# Reproducing IWT v2.6.0

## Portable checks

From a full Git checkout with Python 3.11+ and NumPy, run the following. The final command requires CPU PyTorch. Run separate processes for inherited suites to avoid module-name collisions.

```powershell
$p = 'research/mutable-v2-6'
python -B "$p/replay26.py" --history
python -B "$p/ledger26.py"
python -B "$p/audit26.py"
python -B -m unittest discover -s $p -p 'test*.py'
```

For a source archive omit `--history`. [Replay](replay26.py) checks the [SHA-256 manifest](evidence_sha256.json), inherited asset receipts, reset, resource limits, transaction counts, geometry bounds, and the recorded decision. [Independent audit](audit26.py) derives winners and end decisions from step traces, checks target and role coverage and the dictionary control, then independently recomputes clustered comparisons from decoded winners. [Additional checks](additional26.py) cover permutation pairs, saturated policies, reference prompts and conditional eligibility. [Tables](ledger26.py) are reconstructed in memory. Replay cannot recreate full vocabulary tensors from top-two winners, prove each original forward or recreate process telemetry. The numerical fixtures independently exercise the primal and dual solves on model-free inputs.

The archive contains 3,152 matched records, 1,500 role decisions, 256 ordinary-language records across two arms, 192 order-only questions, 40 paired text references, four saturated policy records and 128 conditional cases. One record can encode several arms or hops. The primary compressed file has SHA-256 `8eece6703dffa9092d35b7f15499e05ec94086fc033f1307b1940224f675417b`. [Raw evidence](results/seal/) · [Source identities](results/seal/environment.json) · [Token regeneration](DATA.md)

## Historical native reproduction only

The [registration commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/81963504eb2af36985c11a2ed7b75311bfccc12b) was public before scoring. All panels are now open. A replay is not a fresh qualification. Use an idle Windows workstation, a clean detached checkout and an unused campaign path outside it. Never write to an old campaign. Use the recorded Python, CPU PyTorch and NumPy versions and a supervisor Python with psutil. Assign variables to licensed local copies of the [pinned Q4 GGUF, GGML library, loader and graft](results/seal/runtime_resource.json). The four private fit directories must contain the exact [historical checkpoint files](results/seal/environment.json), including both v2.5 selectors. No tensors or local paths are published.

```powershell
$reg = '81963504eb2af36985c11a2ed7b75311bfccc12b'
git switch --detach $reg
$p = 'research/mutable-v2-6'
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit,'--v24-fit',$alignedFit,'--v25-fit',$selectorFit)
python -B "$p/guard26.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $reg @inputs
python -B "$p/audit26.py" --archive (Join-Path $newCampaign 'seal')
```

Compare decoded rows, grouped estimates and decisions with the reviewed archive in a separate checkout. Gzip headers and measured timings can differ. The source verification and eight-CPU supervisor apply to the historical worker. The original software checks used 25 v2.6 fixtures before native evaluation. The post-run regression pass covered those and 238 inherited tests in nine other research packages. Keep the historical [v2.5 replay](../ordered-v2-5/REPLAY.md) at its own revision for version-specific ancestry checks.
