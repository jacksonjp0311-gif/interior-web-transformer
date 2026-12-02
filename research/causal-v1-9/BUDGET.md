# Serial resource budget

The full campaign may use **7,800 seconds** of guarded wall time. The diagnostic has up to 3,600 seconds, bridge development 1,800 seconds, and sealed scoring 2,400 seconds. Each stage also draws on the unspent aggregate. A stage needing the bridge or holdout must first satisfy the scientific decision in the preregistration. A completed guard receipt records process completion; it confers no scientific eligibility.

One local supervisor and its worker tree share at most eight logical CPUs on the Windows workstation. The guard restricts the CPU affinity before worker code starts. It also sets CPU-thread and local-only Hugging Face flags. The campaign uses disk-resident model assets. Resource receipts report wall time, worker-tree plus supervisor CPU time, and peak measured memory. The Windows Job Object contains descendants and closes them if the guard exits. Job accounting includes CPU time for children that exit between samples.

The guard samples combined resident memory and shared campaign output about every 0.20 seconds. Reaching 48 GiB in summed working sets or any sampled process peak ends the stage. The shared 1 GiB output allowance includes logs, checkpoints and previous stages, with 64 KiB reserved for the final receipt. A short-lived peak or transient output between samples can escape measurement. Guard setup, model loading and instrumentation after the stage clock starts count against the deadline. Worker code receives an earlier soft deadline through `V19_SOFT_SECONDS`, leaving 45 seconds to close artifacts. A stop preserves the stage directory and records the reason. Outputs can transiently exceed a sampled ceiling before termination.

From the repository root run the default local Python with psutil as supervisor. The separate worker Python needs the frozen local model loader and PyTorch. Forward worker-specific local asset options after the double dash. The diagnostic requires a fresh or empty campaign directory. Each later stage requires completed predecessor resource receipts and a previously unused destination. The supervisory lock excludes concurrent guard instances on this workstation under the same account and temporary directory. A second exclusive lock covers the campaign. The study's process and queue preflight runs before the launcher starts the guard.

```powershell
$study = 'research/causal-v1-9'
$campaign = 'fresh-v19-campaign'
python -B "$study/guard19.py" --python $env:QWEN_PYTHON --campaign $campaign --stage diagnostic -- @assets
```

Use `--stage bridge` and `--stage seal` only when the preregistered predecessor has licensed progression. The launcher pins the public protocol and local assets. Model-free regression tests and archival score replay run outside the model budget. The guard tests exercise its limits using temporary standard-library workers. [Supervisor](guard19.py) · [Regression fixtures](test_guard19.py)
