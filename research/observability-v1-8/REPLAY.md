# v1.8 replay

The preregistration is this directory at the commit that added it. Panel generation tokenizes the pinned GGUF and does not score a forward. The development worker is a later command. It refuses to run sealed panels unless `decision.json` says `SEAL`.

From `research/observability-v1-8`, set `QWEN_PYTHON` to a local CPU PyTorch interpreter. For model-dependent reproduction, also set `QWEN_MODEL` to the pinned GGUF, `QWEN_TOKENIZER` to the local tokenizer executable, `GGML_LIB` to the pinned library, `PACKET_ADAPTER` to the frozen graft and `QWEN_SURGERY_DIR` to the pinned loader directory. The corrected archived recount needs only Python and NumPy. [v1.8.1 offline replay](../correction-v1-8-1/REPLAY.md)

```powershell
& $env:QWEN_PYTHON -B -m unittest test_observability.py
```

Generate the four panels. This hashes the local GGUF and calls `llama-tokenize`. It writes `panels/` only when that directory's json files are absent.

```powershell
& $env:QWEN_PYTHON -B panels.py `
  --model $env:QWEN_MODEL `
  --tokenizer $env:QWEN_TOKENIZER `
  --out panels
```

Check the loader partition against the published block widths. This loads the checkpoint and does not score a panel.

```powershell
$env:HF_HUB_OFFLINE = '1'
& $env:QWEN_PYTHON -B campaign.py --stage check --panels panels `
  --surgery-dir $env:QWEN_SURGERY_DIR `
  --model $env:QWEN_MODEL `
  --ggml-lib $env:GGML_LIB `
  --adapter $env:PACKET_ADAPTER
```

Development uses a fresh destination. The clock is 3600 seconds with a 90 second reserve.

```powershell
& $env:QWEN_PYTHON -B campaign.py --stage development --panels panels `
  --dest ..\..\fresh-observability-v18 `
  --surgery-dir $env:QWEN_SURGERY_DIR `
  --model $env:QWEN_MODEL `
  --ggml-lib $env:GGML_LIB `
  --adapter $env:PACKET_ADAPTER
```

Seal is a second process. It reads qualification A and B only when the development decision status is `SEAL`.

```powershell
& $env:QWEN_PYTHON -B campaign.py --stage seal --panels panels `
  --dest ..\..\fresh-observability-v18-seal `
  --decision ..\..\fresh-observability-v18\decision.json `
  --surgery-dir $env:QWEN_SURGERY_DIR `
  --model $env:QWEN_MODEL `
  --ggml-lib $env:GGML_LIB `
  --adapter $env:PACKET_ADAPTER
```

Replay the saved causal rows and panel hashes without the checkpoint:

```powershell
& $env:QWEN_PYTHON -B verify_obs.py --panels panels --causal ..\..\fresh-observability-v18\causal.jsonl --decision ..\..\fresh-observability-v18\decision.json
```

The worker checks the supplied historical ggml library’s SHA-256 before scoring. The hash in `preregistered.py` does not change.

The scored development run is archived in `development/`. Its decision is `HOLD` / `no_qualifying_causal_site`. Seal was not started. Replaying the archive does not load Qwen:

```powershell
& $env:QWEN_PYTHON -B verify_obs.py --panels panels --causal development\causal.jsonl --decision development\decision.json
```
