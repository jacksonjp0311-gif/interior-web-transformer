# v2.3 release checks and replay scope

The two native stages ran once from distinct published revisions. The [preregistration](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/9d46340f236e3a7076c5dd7d6a269568d450a570) fixed the data, eligible controllers, stopping rule, gates and budgets. The [development freeze](https://github.com/jacksonjp0311-gif/interior-web-transformer/commit/39daf965bee0b430c64c74a2b309ef1d2e023cfe) fixed both selected and opposite-supervision checkpoint pairs before sealed scoring. The independent recount returned HOLD for both seeds in both panels.

| Check | Observed scope |
|---|---|
| Software fixtures | All 22 v2.3 tests passed. The six previous research packages passed 160 tests in separate Python processes. Counts were 32 (v1.8), 11 (v1.8.1), 37 (v1.9), 30 (v2.0), 22 (v2.1), and 28 (v2.2). |
| Panel reproduction | The pinned tokenizer regenerated all four token books and the SHA-256 manifest byte for byte. |
| Native geometry | 512 width-specific rows, 200 certified training regions, 8 full-vocabulary example rescans. The rest have worst-rival and runtime receipts. |
| Matched optimization | 10,240 updates across 16 fits, 61,440 native training decisions. Numeric replay reproduced the chosen pair, its matched comparator and the lack of convergence. |
| Qualification | 16,128 native trial rows, 224 complete reader cells, 120 reference observations, 1,024 ordinary-language observations and 4,032 matched storage lanes. |
| State controls | Both native stage starts passed the attention, recurrent/convolution and unrestricted reset probes with measured logit difference zero. Qualification also checked repeated feature fills and exact disabled-versus-zero residual equality. |
| Endpoint scope | Whole-vocabulary winners, strongest rivals, ranks and log partitions are recorded native measurements. The candidate lists and paired summary statistics can be independently replayed. Whole-vocabulary score vectors are archived for the two geometry examples at each width. Native reruns require local model and checkpoint assets. |

[Geometry recount](results/geometry_recount.json) · [Training recount](results/fit_recount.json) · [Sealed recount](results/seal_recount.json) · [Artifact hashes](evidence_sha256.json)

The saved graphic and descriptive error transitions can be regenerated from the released archive. Use fresh output filenames.

```powershell
$pkg = 'research/reliable-v2-3'
python -B "$pkg/transitions23.py" --raw "$pkg/results/seal/qualification.jsonl.gz" --out paired-transitions.json
python -B "$pkg/plot_reliable23.py" --summary "$pkg/results/seal/summary.json" --out crossed-recall.png
```

The preregistered extension decision recorded zero trials. The research branch ends at human review. [Reproduction commands](REPLAY.md) · [Resource receipts](COSTS.md) · [Study decision](RESULTS.md)
