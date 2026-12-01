# Replay the v1.1.0 component diagnostic

Run commands from the repository root. To regenerate descriptive statistics and decision rules from the released score archive, use Python 3.12 and NumPy. This replay does not require model weights or reference banks.

```sh
python -B -m unittest discover -s evidence/diagnostic_v1_1 -p test_design.py
python -B -m unittest discover -s evidence/diagnostic_v1_1 -p test_analysis.py
python -B evidence/diagnostic_v1_1/analyze.py --inputs evidence/diagnostic_v1_1/inputs.jsonl --predictions evidence/diagnostic_v1_1/predictions.jsonl
python -B evidence/diagnostic_v1_1/pairs.py evidence/diagnostic_v1_1/predictions.jsonl
```

A row is one lane of a twin. Recover the twin using `donor_trial_id`; `context_id` groups both twins and both domains sharing the same neutral context. In every score record, `a` is the score for the lane-0 cue and `b` the score for the lane-1 cue. These names retain their meaning on donor, zero and context controls. `c` is the 32-way winning ID; `v`, where defined, is the unrestricted winner. Complete paired raw measurements can therefore be recovered from two adjacent lanes. The analyzer uses the committed inputs to verify their identities. [Preregistered metrics](PROTOCOL.md)

To recreate the evaluation and reference manifests and their receipt, run `python -B evidence/diagnostic_v1_1/prepare.py --out fresh-diagnostic-inputs` with a new destination. The generator verifies historical input digests and token exclusions. Compare all three generated files to their released counterparts. The full-vocabulary embedding reader and native outputs have unrestricted winners. The enrolled template and familiar-only original ridge each rank their 32 defined candidates.

## Reproducing inference with local prerequisites

The study uses the same local Q4_K_M GGUF, CPU ggml library, frozen adapter, frozen original ridge decoder and local surgery implementation as v1.0.0. The published runner checks their hashes. The matched loader pins the exact filenames and digests. Published score analysis works independently of these local prerequisites. [Existing loader and asset hashes](../matched/run_panel.py)

The original CPU environment has Python 3.12, torch and NumPy. With those dependencies, run all fixture tests, including the five-boundary read-only control, using `python -B -m unittest discover -s evidence/diagnostic_v1_1 -p "test_*.py"`. Set the environment variables below to the corresponding existing, hash-matched local paths. The supervising Python also needs psutil. Use a new output directory for a separately authorized reproduction. The frozen guard limits the single run to eight eligible logical CPUs and checks the time, working set and output budgets. Reference construction and calibration occur inside that budget before any evaluation rows are scored. Repeating a published inference pass is a separate study decision.

```powershell
$study = 'evidence/diagnostic_v1_1'
$scoreArgs = @(
    "$study/run.py", '--surgery-dir', $env:QWEN_SURGERY_DIR,
    '--model', $env:QWEN_MODEL, '--ggml-lib', $env:GGML_LIB,
    '--adapter', $env:PACKET_ADAPTER, '--decoder', $env:PACKET_RIDGE,
    '--manifest', "$study/inputs.jsonl", '--references', "$study/references.jsonl"
)
python -B "$study/guard_windows.py" --python $env:QWEN_PYTHON --run-dir fresh-diagnostic-replay -- @scoreArgs
python -B "$study/analyze.py" --inputs "$study/inputs.jsonl" --predictions fresh-diagnostic-replay/predictions.jsonl
```

Compare the generated numerical calibration receipt, raw scores and resource log with the released versions. The two reported replication blocks share a frozen checkpoint, adapter and diagnostic method. Hardware, kernels and library versions can affect tiny floating-point differences.
