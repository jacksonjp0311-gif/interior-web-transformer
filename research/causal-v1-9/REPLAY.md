# Reproducing the v1.9 review

The v1.8.1 correction at `2465a65995f13c0018ff2d5d96410ff063c688d3` precedes this campaign. Its independent archive recount and corrected score definitions are available on the separate correction branch. [Correction snapshot](https://github.com/jacksonjp0311-gif/interior-web-transformer/tree/2465a65995f13c0018ff2d5d96410ff063c688d3/research/correction-v1-8-1) · [v1.8.1 replay](../correction-v1-8-1/REPLAY.md) · [v1.9 preregistration](PROTOCOL.md)

## Public numerical replay

From the repository root, run the following commands with a local Python environment containing NumPy. Set `$archive` to the published diagnostic folder containing `resource.json`. Use a fresh output filename.

```powershell
$study = 'research/causal-v1-9'
$archive = "$study/diagnostic"
python -B "$study/verify19.py" --package $study --archive $archive --out fresh-v19-recount.json
python -B -m unittest discover -s $study -p 'test_verify19.py'
```

The verifier parses each literal statement, matches its person number to the question, and resolves the word through the public token-ID table. It checks all prompt labels, candidate ranks, foil margins, and registered whole-group intervals. When the intervention sweep ran, it checks the archived reciprocal control identity, full-head wiring receipts, group-level restoration and control gates, selection and joint interaction. The geometric audit reconstructs the dual objective, primal norm and gap from each saved coefficient vector and Gram matrix. Shared oracle costs are counted once per batch. The observed unrestricted winner, full-vocabulary rank, maximal constraint violation and norm of each measured displacement originate from the checkpoint worker. The published candidate columns and witness check the parts recoverable without the local residual tensors or vocabulary head. [Offline verifier](verify19.py) · [Mathematical derivation](MATH.md)

Model-free unit and integration fixtures for the solver, interventions, guards and conditional workers use CPU PyTorch and NumPy. The Windows supervisor uses psutil. The guard tests use a small fixture process.

```powershell
& $env:QWEN_PYTHON -B -m unittest discover -s $study -p 'test_*.py'
```

## Tokenizer and model-dependent reproduction

The tokenizer-only command requires the pinned local Q4 GGUF and a compatible llama.cpp vocabulary executable. It hashes the GGUF before regenerating the four registered manifests and their checksum index. Set the destination to an unused directory and compare the resulting SHA-256 files against the committed ones. [Manifest index](panels/sha256.json)

```powershell
& $env:QWEN_PYTHON -B "$study/panels19.py" --repo . --model $env:QWEN_MODEL --tokenizer $env:QWEN_TOKENIZER --out fresh-v19-panels
```

A full inference reproduction is a separate authorized campaign on the pinned private assets. The public model guard admits one worker at a time, uses a fresh campaign directory and retains a resource receipt for each stage. Its clock includes asset loading and instrumented forwards. The diagnostic worker runs the four fixed geometric oracle cases, then the two intact competence tests and, if both pass, the development causal interventions. A deadline or a failed prerequisite closes dependent endpoints. [Budget and supervisor](BUDGET.md) · [Diagnostic worker](teacher19.py) · [Causal interventions](patches19.py)

```powershell
$campaign = 'fresh-v19-campaign'
$assets = @('--surgery-dir',$env:QWEN_SURGERY_DIR,'--model',$env:QWEN_MODEL,
            '--ggml-lib',$env:GGML_LIB,'--adapter',$env:PACKET_ADAPTER,'--panels',"$study/panels")
python -B "$study/guard19.py" --python $env:QWEN_PYTHON --campaign $campaign --stage diagnostic -- @assets
```

The bridge stage additionally requires a completed, frozen development causal interface. Its worker fits the preregistered arms on the training split and assesses their independent development scores. Sealed A and B and the 0/2/8/32-chunk endpoints require the corresponding public candidate freeze and positive development gates. Use the same guard, campaign path and worker interpreter. Both conditional stages require `--teacher-dir` and `--teacher-commit`. The sealed stage additionally requires `--selection-dir` and `--selection-commit`. The retired study ends at human review. [Conditional worker](bridge19.py) · [Stop rules](PROTOCOL.md)

For a separately authorized reproduction that reached these gates, set `TEACHER_DIR` to the committed diagnostic evidence directory and `TEACHER_COMMIT` to its freeze. Set `SELECTION_DIR` and `SELECTION_COMMIT` to the saved bridge selection and its public freeze if qualification is licensed.

```powershell
$teacher = @('--teacher-dir',$env:TEACHER_DIR,'--teacher-commit',$env:TEACHER_COMMIT)
python -B "$study/guard19.py" --python $env:QWEN_PYTHON --campaign $campaign --stage bridge -- @assets @teacher
$selection = @('--selection-dir',$env:SELECTION_DIR,'--selection-commit',$env:SELECTION_COMMIT)
python -B "$study/guard19.py" --python $env:QWEN_PYTHON --campaign $campaign --stage seal -- @assets @teacher @selection
```
