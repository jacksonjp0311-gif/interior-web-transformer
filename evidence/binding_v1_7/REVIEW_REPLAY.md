# Recounting the v1.7 evidence

The public branch has two independently inspectable freezes. The first commits the four panels, measurements, worker code and decision criteria before scored model forwards. The second commits the development selection before the two held-out panels were opened. [Protocol freeze](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/bd3ff500404c226d8c9c61a452850a3f465a4cd3) · [Candidate freeze](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/d30e64df0fb6586137e074d9ffddb5c3fd117bde)

The commands below use Python, NumPy and CPU PyTorch from the repository root. Create an empty directory in which to write the recomputed statistics. The two statistical verifiers and the report generators have no model dependency. The development verifier also uses CPU PyTorch to replay the optimizer updates. Access to the private fitted coefficient files is optional for a local tensor-by-tensor comparison. [Development verifier](verify17_development.py) · [Raw observations and digests](archive_sha256.json)

```sh
mkdir binding-recount
python -B -m unittest discover -s evidence/binding_v1_7 -p "test_*.py"
python -B evidence/binding_v1_7/analyze17.py --out binding-recount/summary.json
python -B evidence/binding_v1_7/verify_native17.py --summary binding-recount/summary.json --out binding-recount/native.json
python -B evidence/binding_v1_7/verify17.py --archive evidence/binding_v1_7/audit --out binding-recount/audit.json
python -B evidence/binding_v1_7/verify17_development.py > binding-recount/development.json
python -B evidence/binding_v1_7/report_binding17_audit.py --archive evidence/binding_v1_7/audit --output-dir binding-recount
python -B evidence/binding_v1_7/render_native17.py --package evidence/binding_v1_7 --campaign evidence/binding_v1_7 --summary binding-recount/summary.json --out binding-recount/NATIVE_RESULTS.md
```

Compare the generated JSON documents as parsed objects against the public [registered summary](summary.json), [independent native recount](independent_native.json), [independent crossed recount](independent_audit.json) and [development recount](bridge_development_verification.json). The public candidate scores determine 32-way predictions directly. Full-vocabulary winners and log partitions are recorded at forward time. Full model replay requires the locally held GGUF, the original splice tensors, the compatible GGUF loader and the pinned training configuration. The data-generation command checks the quantized file’s SHA-256 and all tokenizer decisions before writing fresh manifests. [Model replay](REPLAY.md) · [Manifest regeneration](PANELS.md) · [Resource receipts](RESOURCES.md)

## Clean-checkout verification

The evidence snapshot at `c2d92ccd832d601660e453d2b091fa55622e6172` passed all **195 model-free regression tests** in nine suites. The current package contributed 30. The archived v1.6 through v1.1 suites contributed 31, 30, 25, 23, 21 and 17, followed by six unseen-panel analysis tests and 12 archived-math tests. Twenty-seven of the v1.7 tests had already passed before model scoring. The three additional tests exercise the independent development recount. [Evidence snapshot](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/c2d92ccd832d601660e453d2b091fa55622e6172)

In the fresh checkout the registered summary matched byte for byte. All 31 archived digests, three numerical verification receipts and the three generated native and historical reports matched (Markdown compared after line-ending normalization). Independent replay checked all 97 native gate decisions and 2,184 historical estimates with their intervals. It also reconstructed 1,088 analytic-control score vectors and verified 300 site-geometry records. The public development recount matched the private optimizer check on the original machine, where all three fitted vectors had been compared bit for bit. [Native receipt](independent_native.json) · [Historical receipt](independent_audit.json) · [Development receipt](bridge_development_verification.json)

A separate vocabulary-only replay hashed the entire 20,419,565,568-byte GGUF and regenerated all four manifests and their checksum file byte for byte, including 2,592 tokenization and composition checks. No additional scored Qwen forward was used for these verifications. The history audit compared 245 inherited Git paths outside the three updated top-level documents, the 27 files in the preregistration, and the byte hashes of 48 private baseline artifacts. The private baseline artifacts totaled 1,349,280,084 bytes. All public worker outputs match their original allowlisted numerical observations. This review branch stops here for human review.
