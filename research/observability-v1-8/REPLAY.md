# v1.8 replay

The preregistration is this directory at the commit that added it. Panel generation tokenizes the pinned GGUF and does not score a forward. The development worker is a later command. It refuses to run sealed panels unless `decision.json` says `SEAL`.

From `research/observability-v1-8`, with the WeightCrack CPU environment that has PyTorch:

```powershell
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B -m unittest test_observability.py
```

Generate the four panels. This hashes the local GGUF and calls `llama-tokenize`. It writes `panels/` only when that directory's json files are absent.

```powershell
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B panels.py `
  --model 'C:\Users\jacks\PEGASUS\models\Qwen3.6-35B-A3B-Q4_K_M.gguf' `
  --tokenizer 'C:\Users\jacks\PEGASUS\runtime\llama\llama-tokenize.exe' `
  --out panels
```

Check the loader partition against the published block widths. This loads the checkpoint and does not score a panel.

```powershell
$env:HF_HUB_OFFLINE = '1'
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B campaign.py --stage check --panels panels `
  --surgery-dir 'C:\Users\jacks\Documents\Codex\2026-11-30\you-are-implementing-the-surgery-protocol\outputs\interior-web-transformer' `
  --model 'C:\Users\jacks\PEGASUS\models\Qwen3.6-35B-A3B-Q4_K_M.gguf' `
  --ggml-lib 'C:\Users\jacks\PEGASUS\runtime\llama\ggml-base.dll' `
  --adapter 'C:\Users\jacks\Documents\Codex\2026-11-30\you-are-implementing-the-surgery-protocol\outputs\packet-recall-100-crossgrad\adapter.pt'
```

Development uses a fresh destination. The clock is 3600 seconds with a 90 second reserve.

```powershell
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B campaign.py --stage development --panels panels `
  --dest ..\..\fresh-observability-v18 `
  --surgery-dir 'C:\Users\jacks\Documents\Codex\2026-11-30\you-are-implementing-the-surgery-protocol\outputs\interior-web-transformer' `
  --model 'C:\Users\jacks\PEGASUS\models\Qwen3.6-35B-A3B-Q4_K_M.gguf' `
  --ggml-lib 'C:\Users\jacks\PEGASUS\runtime\llama\ggml-base.dll' `
  --adapter 'C:\Users\jacks\Documents\Codex\2026-11-30\you-are-implementing-the-surgery-protocol\outputs\packet-recall-100-crossgrad\adapter.pt'
```

Seal is a second process. It reads qualification A and B only when the development decision status is `SEAL`.

```powershell
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B campaign.py --stage seal --panels panels `
  --dest ..\..\fresh-observability-v18-seal `
  --decision ..\..\fresh-observability-v18\decision.json `
  --surgery-dir 'C:\Users\jacks\Documents\Codex\2026-11-30\you-are-implementing-the-surgery-protocol\outputs\interior-web-transformer' `
  --model 'C:\Users\jacks\PEGASUS\models\Qwen3.6-35B-A3B-Q4_K_M.gguf' `
  --ggml-lib 'C:\Users\jacks\PEGASUS\runtime\llama\ggml-base.dll' `
  --adapter 'C:\Users\jacks\Documents\Codex\2026-11-30\you-are-implementing-the-surgery-protocol\outputs\packet-recall-100-crossgrad\adapter.pt'
```

Replay the saved causal rows and panel hashes without the checkpoint:

```powershell
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B verify_obs.py --panels panels --causal ..\..\fresh-observability-v18\causal.jsonl --decision ..\..\fresh-observability-v18\decision.json
```

The ggml path in these commands is the historical library. The worker checks its SHA-256 before scoring. If the file is elsewhere, pass that path. The hash in `preregistered.py` does not change.

The scored development run is archived in `development/`. Its decision is `HOLD` / `no_qualifying_causal_site`. Seal was not started. Replaying the archive does not load Qwen:

```powershell
& 'C:\Users\jacks\Projects\WeightCrack\.venv-real\Scripts\python.exe' -B verify_obs.py --panels panels --causal development\causal.jsonl --decision development\decision.json
```
