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
