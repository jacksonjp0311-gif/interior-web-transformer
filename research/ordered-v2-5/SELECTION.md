# Development freeze · shared

Both seeds use **shared**. The experiment selected the same address family for the entire primary test. Selection used only the 16 development twins. The competition excludes oracle spans, fixed roles and historical v2.4. [Selection record](results/fit/selection.json) · [Recount](results/development.json) · [Frozen digests](results/freeze.json)

| Address | Both language checks | Lower of the two delayed joint accuracies | Overall exact | Simplicity tie-break |
|---|---|---:|---:|---|
| shared | Pass | 93.75% | 95.83% | First |
| partitioned | Pass | 43.75% | 78.91% | Second |

The ranking is lexicographic, from left to right. The last column is used only for a tie. An unsuccessful development cell does not remove a measurement from qualification. Each group uses a single rotated variant during development. Only the primary factorial can compare all variants on the same twin.

## Selector and reader controls

| Seed | Arm | One fact now /32 | One fact +32 /32 | Two facts now /64 | Two facts +32 /64 | Both now /32 | Both +32 /32 |
|---|---|---:|---:|---:|---:|---:|---:|
| 201 | oracle_shared | 32 | 32 | 64 | 64 | 32 | 32 |
| 201 | fixed_shared | 8 | 8 | 16 | 16 | 8 | 8 |
| 201 | shared | 30 | 30 | 62 | 62 | 30 | 30 |
| 201 | oracle_partitioned | 32 | 26 | 64 | 46 | 32 | 20 |
| 201 | fixed_partitioned | 8 | 1 | 16 | 1 | 8 | 0 |
| 201 | partitioned | 30 | 24 | 62 | 44 | 30 | 18 |
| 201 | v24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 202 | oracle_shared | 32 | 32 | 64 | 64 | 32 | 32 |
| 202 | fixed_shared | 8 | 8 | 16 | 16 | 8 | 8 |
| 202 | shared | 30 | 30 | 62 | 62 | 30 | 30 |
| 202 | oracle_partitioned | 32 | 20 | 64 | 31 | 32 | 14 |
| 202 | fixed_partitioned | 8 | 4 | 16 | 4 | 8 | 0 |
| 202 | partitioned | 30 | 20 | 62 | 31 | 30 | 14 |
| 202 | v24 | 0 | 0 | 0 | 0 | 0 | 0 |

All values count complete, free-running answers. Both columns for joint accuracy require both keys in a single assignment. Historical v2.4 has no end channel and emits four tokens. Shorter targets cannot receive an exact hit under that control. Oracle indices are confined to development diagnostics.

Role audit covered 1,376 unique split/seed/input records. [Role counts by factor](results/roles_fit.json) · [Training receipts](results/fit/fit.json) · [Raw development predictions](results/fit/predictions.jsonl.gz)

## Frozen checkpoints

Protocol revision `841d53b58d00e355a1c073529fc13ec1c56105f0`. The worker verified both [v2.4 B_gate hashes](../alignment-v2-4/results/freeze.json) and historical ancestors. The two new files below are private weights. Only their hashes and training receipts are published.

* Seed 201 · `99be5e0044f80540637382958341094cd44e3a35d1722da00a4916a983f47e4b`
* Seed 202 · `b6dda7add0da70e4f36d9705b801624750eccde07e7c568cb09b41a452e2fd11`

No sealed results entered this decision. [Preregistration](PREREGISTRATION.md)
