# Replaying the v2.1 evidence

The [preregistration commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/717f91323d842cc6a8041fad8a2541522c8e9088) fixes the scorer, panels, state limits and all decision thresholds. The [selection commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/70efa70510f4a42b53b93287fb6c4eee80a544aa) records both checkpoint hashes before either sealed panel was opened. The underlying v2.0 release remains available at its [original commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/a1d81273d68ecc4a0ad5ed2ce1139f2095c18879). The same v2.1 publication was directed to the repository’s main and review branches.

## Replay without Qwen

From the repository root, use Python 3.11 or later with NumPy. The software tests also need CPU PyTorch. These commands verify existing numerical evidence and perform zero new native evaluations.

```powershell
$pkg = "research/interference-v2-1"
python -B "$pkg/archive21.py"
python -B "$pkg/verify_fit21.py" --archive "$pkg/results/fit" --panels "$pkg/panels"
python -B "$pkg/verify21.py" --development --archive "$pkg/results/fit" --panels "$pkg/panels"
python -B "$pkg/verify21.py" --archive "$pkg/results/seal" --panels "$pkg/panels"
python -B -m unittest discover -s $pkg -p 'test*.py'
```

The development recount reproduced 1,792 optimizer updates, the logged full-vocabulary margin and cross-entropy arithmetic and the checkpoint selection. The qualification recount recovered HOLD from 20,160 trial rows, 120 reference rows and 1,280 ordinary-language rows. The public archive retains all candidate logits, target ranks, full-vocabulary winners, strongest rivals and the log partition. Most of the 248,320 native logits per forward and the original teacher vectors were not saved. The global winner and rank are forward-time receipts. The verifier can independently rerank the 32 candidates, check both assignments, reconstruct signed contrasts and recompute paired intervals. [Training recount](results/fit_recount.json) · [Factorial recount](results/validation_recount.json) · [Qualification recount](results/seal_recount.json) · [All public result hashes](evidence_sha256.json)

For an independent descriptive check of which actual fact key each query asks about, run the following in an empty output directory or choose fresh output names. This check also verifies that the donor’s correct logits equal the recipient’s swapped-bank logits. The plot requires Matplotlib. Report generation does not select any new checkpoints.

```powershell
python -B "$pkg/joint_recount21.py" --archive "$pkg/results/fit" --panels "$pkg/panels" --output joint-dev.json --report joint-dev.md
python -B "$pkg/joint_recount21.py" --archive "$pkg/results/seal" --panels "$pkg/panels" --output joint-seal.json --report joint-seal.md
python -B "$pkg/report_mechanisms21.py" --archive "$pkg/results" --mechanisms mechanisms.md --numeric mechanisms.json --costs costs.md
python -B "$pkg/report_seal21.py" --seal "$pkg/results/seal" --recount "$pkg/results/seal_recount.json" --output qualification.md --gates-output gates.md
python -B "$pkg/plot21.py" --archive "$pkg/results/seal" --out retention-replay.png
```

## Numerical and native reproducibility

The preregistered fixtures compare the fp32 recursive map and covariance to 1,808 direct fp64 solves across three test families, including a long near-collinear stream. The original 64-dimensional writer and readout were compared to v2.0 from fresh and historically trained weights for both seeds. These checks use synthetic features and quantify finite-precision behavior over the tested cases. A native study also requires the local decoder, tokenizer, packet adapter and historically selected v2.0 tensor files. Run the numerical check against your own matching old tensor files with a fresh output path. [Fixtures](fixtures.json) · [Derivation](MATH.md) · [Native stages and runtime prerequisites](REPLAY.md) · [Costs and environment](COSTS.md)

```powershell
python -B "$pkg/audit_math21.py" --checkpoint-201 $oldSeed201 --checkpoint-202 $oldSeed202 --out local-fixtures.json
```

Release checks ran 22 v2.1 software tests and 110 earlier tests across the v2.0, v1.9, v1.8.1 and v1.8 packages. Regeneration with the local Qwen tokenizer matched all four panel files and their manifest byte for byte. Source, training panels, held-out panels, raw archived predictions and model identity digests are public. Full native numerical reproduction depends on the private inputs and compatible CPU kernels. A new training or qualification cycle requires human review and fresh contexts.
