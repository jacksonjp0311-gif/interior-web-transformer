# Reproducing v3.3.0

## Portable recount

Use a full clone of the review branch with Git, Python and NumPy. No model or GPU is required. Run from the repository root.

```sh
git clone --branch research/alignment-v3-3 --single-branch https://github.com/jacksonjp0311-gif/interior-web-transformer.git
cd interior-web-transformer
python -B research/alignment-v3-3/replay33.py --history
python -B research/alignment-v3-3/ledger33.py --check
python -B research/alignment-v3-3/contrast33.py --check
```

The first command after changing directory checks ancestry, registered files, the exact [evidence manifest](evidence_sha256.json), assets, frozen panel hashes and limits. It reconstructs the historical reference counts, intact-reference eligibility, cross-context shuffle, three fitted coefficients, conditional errors, candidate choice, actual-question targets, donor and transaction matches, stress and every primary gate. A verified HOLD means the negative decision reproduced. Omit `--history` for an unpacked archive with no Git history.

The [independent scorer](verify33.py) uses the v3.1, v3.0 and v2.6 scoring contracts. The primary readout is called `active` inside each directory. The `frozen` field always denotes accumulated v2.5. All comparison readers and the selected policy are frozen. The two development files include the nonselected alternative. Empty versus disabled parity is asserted during generation and attested per question. Reset output IDs are also saved. The sampled intervals are pointwise. Nested capacity rows share one pool per panel. Review [inputs](DATA.md), [math](MATH.md) and [decision](results/seal/primary.json).

The third command verifies the post hoc first-error comparison and the prespecified joint improvement rule. It stops at the first error on either path. The archived [software fixture totals](results/fixture_totals.json) and [earlier totals](results/older.json) count code tests separately from native outcomes.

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
$p = 'research/alignment-v3-3'
$reg = 'e6ca0c715634d21a5b65001ca98ab57f1d37e1c3'
$inputs = @('--model',$gguf,'--surgery-dir',$loader,'--ggml-lib',$ggml,'--adapter',$graft,'--v21-fit',$ridgeFit,'--v22-fit',$readerFit,'--v24-fit',$alignedFit,'--v25-fit',$selectorFit,'--v30-fit',$controllers)
git switch --detach $reg
python -B "$p/guard33.py" --python $workerPython --campaign $newCampaign --stage seal -- --published-commit $reg @inputs
if ($LASTEXITCODE) { throw 'Check the resource receipt' }
git switch research/alignment-v3-3
python -B -c "import sys,pathlib;sys.path.insert(0,'research/alignment-v3-3');import verify33 as r;print(r.audit(pathlib.Path(sys.argv[1])/'seal')['stage1'])" $newCampaign
```

Compare decoded outputs, checks and decisions. Timing, gzip timestamps, floating-point reductions and borderline ties may differ. No historical STORE input is available to the reset Qwen query. Offline scratch shares exact current computations across repeated observations. Cached arm timings cannot estimate standalone deployment latency. The portable recount cannot independently reconstruct omitted logits or the original Qwen residuals. Full-vocabulary calculations require local native reproduction.

## What can be verified without private assets

The evidence includes per-step winners and scores, signed and structural stops, intact greedy continuations, feature and reference Gram statistics for development, forced donor displacement hashes, gate receipts, current-prefix timing and version hashes. The portable checker reconstructs the coefficients and error summaries from recorded inner products, verifies matched initial displacement norms and checks forced application against donor hashes. Only a full native replay can independently verify every omitted competitor and actual residual vector. The archived signed channel is a scalar ridge observation, while ordering the new values uses next-ordinal membership. The archived and fresh books differ in identity and lexical filters. No post-selection cross-book comparison is interpreted as a matched treatment effect.
