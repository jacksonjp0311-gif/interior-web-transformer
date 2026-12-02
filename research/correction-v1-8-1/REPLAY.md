# Offline replay of the v1.8.1 corrections

Use Python 3.10 or later and NumPy from the repository root. These commands read the published development predictions. They do not fit a model, score a prompt, or read qualification labels for evaluation. Qualification manifests are opened as raw bytes solely for SHA-256.

```sh
python -B -m unittest discover -s research/correction-v1-8-1 -p "test_verify_archive.py"
python -B research/correction-v1-8-1/verify_archive.py
```

The second command checks the input hashes and compares an independent numerical rebuild with the published [corrected summary](corrected_summary.json). Add `--out fresh-summary.json` to produce a new copy in an unused path. The verifier recomputes the campaign decision from the original answer margins, global winner receipts, causal controls and recorded wiring checks before comparing it with the historical decision. It uses NumPy’s PCG64 generator for 10,000 whole-group bootstrap samples of eight groups with replacement, seed 180001. [Verifier](verify_archive.py) · [Registered criteria](../observability-v1-8/PROTOCOL.md)

## Byte provenance

All 14 archived panel and development JSON/JSONL files in this branch match the Git blobs at the historical evidence commit. The new path attributes force LF for these files on checkout, including Windows checkouts using automatic CRLF conversion. The [canonical manifest](canonical_sha256.json) gives each canonical size and SHA-256. The original [development size and digest receipt](../observability-v1-8/development/sha256.json) records the eight numerical result files as they were written before Git normalization. Four had LF and four had CRLF. The verifier checks the original digest by reconstructing the recorded convention in memory. It never rewrites an input file. The four original panel file hashes already match their canonical LF blobs. [Original evidence commit](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/b708cb27920f93c6c38b7fcccdb9126a7b50831f)

An existing working copy that retains CRLF for the numerical files can use a fresh checkout of this correction branch. The verifier treats an unexpected byte sequence as a provenance error. The original v1.8 replay, when run at its original commit, groups the archived causal receipts and echoes the stored decision string. This correction reconstructs the causal restoration values from the candidate logits and derives the campaign outcome independently.

Full-vocabulary winners are stored as native argmax IDs. The missing off-candidate vocabulary columns preclude an independent argmax over the entire vocabulary. All 32 candidate columns, the two true/foil columns, changes in recipient margins, and the key–value assignments are independently readable. The all-vocabulary same-history equality and final-normalization wiring checks have forward-time flags. The public archive lacks the full tensors needed to remeasure either maximum-logit difference. [Results and limits](RESULTS.md)
