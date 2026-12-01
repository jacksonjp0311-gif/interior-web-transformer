# Replay the release from raw evidence

The preregistration fixes the original scoring and decision code. The commands below operate on the archived streams without loading Qwen. Use a fresh output directory so an earlier result cannot be overwritten. Python 3.12, NumPy and CPU PyTorch cover the verification and tests. Run from the repository root. [Protocol commitment](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/05bbfbb226f08ab55066fa49ac5f0366805c0621) · [Development selection commitment](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/7fffb3806063e170cf3eec014b07dbece4318db1)

```sh
python -B -m unittest discover -s evidence/native_v1_6 -p "test_*.py"
python -B evidence/native_v1_6/panels.py --fresh-directory replay-inputs
python -B evidence/native_v1_6/analyze.py --out replay-summary.json
python -B evidence/native_v1_6/phase_a.py --verify-dir evidence/native_v1_6/development
python -B evidence/native_v1_6/verify_geometry16.py --development evidence/native_v1_6/development --prior evidence/read_v1_5 --out replay-geometry.json
python -B evidence/native_v1_6/verify_read_development.py --markdown
python -B evidence/native_v1_6/verify_native16.py --development evidence/native_v1_6/development --qualification evidence/native_v1_6/qualification --package evidence/native_v1_6 --summary replay-summary.json --out replay-independent.json
python -B evidence/native_v1_6/render_retention.py --package evidence/native_v1_6 --out replay-retention.md
python -B evidence/read_v1_5/verify_archive.py
```

Reproducing native logits requires the original local Q4 checkpoint, compatible loader, the pinned historical splice weights and the private candidate reproduced by the registered development process. Public score files include all 32 candidate logits, the unrestricted winning token ID, the full log partition, and true and foil scores. These are sufficient to recount hits, recompute cross-entropy and test control assignments. Reconstructing an entire unrestricted logit vector or the singular vectors of the frozen projection requires local model access. The branch contains numerical scores and digests. [Model replay commands](REPLAY.md) · [Development readout audit](READ_RESULTS.md) · [Geometry audit](PHASE_A_RESULTS.md)

The stage directories retain the raw worker bytes. Their Git attributes preserve each file's original line endings on checkout. Numerical comparisons should read JSON records. Integrity checks should hash raw bytes before any line-ending conversion.
