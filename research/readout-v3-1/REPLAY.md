# Reproducing v3.1.0

## Portable recount

Use a full clone of the review branch with Git, Python and NumPy. No model or GPU is required. Run from the repository root.

```sh
git clone --branch research/readout-v3-1 --single-branch https://github.com/jacksonjp0311-gif/interior-web-transformer.git
cd interior-web-transformer
python -B research/readout-v3-1/replay31.py --history
python -B research/readout-v3-1/ledger31.py --check
```

The first command after changing directory checks ancestry, registered files, the exact [evidence manifest](evidence_sha256.json), assets, frozen panel hashes and limits. It recounts historical agreement, cause categories, supporting rival intersections, paired strength sweeps, actual-question targets, control assignment, matched transactions and every qualification decision. A verified HOLD means the negative decision reproduced. Omit `--history` for an unpacked archive with no Git history.

The [independent scorer](verify31.py) uses the v3.0 and v2.6 scoring contracts. The primary readout is called `active` inside each directory. The `frozen` field always denotes accumulated v2.5. Both v3.1 readers are frozen. Empty versus disabled parity is asserted during generation and attested per question. Reset output IDs are also saved. The sampled intervals are pointwise. Nested capacity rows share one pool per panel. Review [inputs](DATA.md), [math](MATH.md) and [decision](results/decision.json).

For CPU software fixtures install PyTorch in addition to NumPy and use separate interpreters for each historical package to avoid name collisions. Use the exact [worker versions](results/seal/environment.json) where possible.

```powershell
$dirs = @((Get-Item evidence)) + @(Get-ChildItem evidence,research -Directory)
$dirs | ForEach-Object {
  if (Get-ChildItem $_.FullName -Filter 'test*.py') {
    python -B -m unittest discover -s $_.FullName -p 'test*.py'
    if ($LASTEXITCODE) { throw $_.Name }
  }
}
```

## Native historical reproduction

The study is closed. New execution on these public panels is historical reproduction only. Use a clean, separate Windows clone, an idle machine, a fresh directory outside the checkout and a supervisor Python with psutil. Use local assets matching [the runtime provenance](results/seal/runtime_resource.json), [inherited fits](results/seal/environment.json) and [controller archive](results/seal/freeze.json). The last directory must contain the original `controller.201.pt` and `controller.202.pt`. Neither private weights nor machine paths are included. Missing assets block full inference replay.

```powershell
$p = 'research/readout-v3-1'
$reg = 'cec213b297fd56f6a4b825a281bf90c4e875c046'
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit,'--v24-fit',$alignedFit,'--v25-fit',$selectorFit,'--v30-fit',$controllers)
git switch --detach $reg
python -B "$p/guard31.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $reg @inputs
if ($LASTEXITCODE) { throw 'Check the resource receipt' }
git switch research/readout-v3-1
python -B -c "import sys,pathlib;sys.path.insert(0,'research/readout-v3-1');import replay31 as r;print(r.decisions(pathlib.Path(sys.argv[1])/'seal')['decision'])" $newCampaign
```

Compare decoded outputs, checks and decisions. Timing, gzip timestamps, floating-point reductions and borderline ties may differ. No historical STORE input is available to the current Qwen query. Offline scratch shares exact current computations across repeated observations. Cached arm timings cannot estimate standalone deployment latency. The portable recount cannot independently reconstruct omitted logits or the original Qwen residuals. Full-vocabulary calculations require local native reproduction.
