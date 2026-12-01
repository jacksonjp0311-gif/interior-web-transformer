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

## Checked release

A fresh local clone of the [evidence commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/2303fa9e0d7981ec324a672690ef20255dd1d193) passed **165 tests**. The v1.6 suite contributed 31. The historical suites contributed 30 for v1.5, 25 for v1.4, 23 for v1.3, 21 for v1.2, 17 for v1.1, six for unseen-cue analysis, and twelve for archived mathematics. This release check used Python 3.12.10, NumPy 2.5.4 and CPU PyTorch 2.15.0. The supervisor used psutil 7.2.2 in a separate Python environment.

The clone reproduced both input manifests and the registered summary byte for byte, verified all 23 raw and summary digests in the archive index, and replayed the geometry, development selection, closed-loop analysis and retention report. The historical v1.5 checker matched its eight hashes and all 249 decisions. Git object comparisons confirmed that all 185 inherited paths outside the three top-level research documents kept their original blobs, as did all 22 preregistered v1.6 inputs, programs, tests and methods files. All 48 privately retained historical artifacts in the earlier inventory matched their digests. A final on-disk check of the 20,419,565,568-byte Q4 GGUF returned its original SHA-256, `671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7`.

The qualification prediction file has SHA-256 `7f8efcb0cdade7e173320d7551743f9a9b2a41cc132d05d914b3bf03ba9c86d6`. The registered summary has SHA-256 `1701e549ca52ea0caedc8208eb080dd4d4ac7f35c04b58b9db522c646b455797`. The independent checker recounted 10,752 arm records and compared 19,208 paired statistical estimates, their 38,416 interval endpoints and all 17 gate decisions. It also checked retention geometry in 56 isolated and 336 closed-loop records. The public optimizer audit reconstructed the signed probe objectives, selection and coefficient norms. A separate local check bound the two private fitted candidates to their recorded digests. [Verification receipt](independent_verification.json) · [Geometry receipt](phase_a_verification16.json) · [Optimizer receipt](read_development_verification.json) · [Data digests](archive_sha256.json)
