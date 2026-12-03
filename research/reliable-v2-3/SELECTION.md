# v2.3 development freeze

The registered ranking selected **w4_region** at the common **640** updates for deployment in both seeds. The matched opposite-supervision arm is **w4_plain**. Development stopping rule was `640_step_ceiling`. The combined development gates were missed.

| Seed | Selected checkpoint SHA-256 | Matched checkpoint SHA-256 |
|---|---|---|
| 201 | `9691f32dde7d73abc9169bd934bc012d03c6b788808fe4933057332c41803974` | `7a98dc4b39da323767704dbd922a2501c6cf09731b6052e92be83ce124a46346` |
| 202 | `769e169425331ba8ab6c5927dfc64c404e61f2ad68229f047582ef9e2ff46ff9` | `ee69c68b249f6df44241a4de088fa14e5842fd98b1b98ca596a5686e0c28aeae` |

All four are shared controller checkpoints, retained locally. The same historical D reader supplies their initialization. Only the training context groups supplied region supervision. The full native qualification uses the independent A and B books after this freeze. [Development recount](results/fit_recount.json) · [Geometry measurements](GEOMETRY_RESULTS.md) · [Published hashes](results/freeze.json)
