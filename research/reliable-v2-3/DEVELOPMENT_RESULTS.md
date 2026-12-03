# Development results

The development fitter used training streams for optimization and separate streams for monitoring and candidate selection. All results on this page describe development data.

The fit completed 640 common updates per arm. Across logged arms the independent recount found 10,240 optimizer updates and 61,440 native training decisions. The stopping reason was `640_step_ceiling`. The worker recorded 6102.0 seconds for this stage of its execution.

The selection rule chose **w4_region**. Its matched comparison is **w4_plain** at the same width and update count. The independent replay reproduced both identities. The selected candidate failed the complete set of development thresholds.

| Selection rank | Controller | Eligible | Language gate | Memory gates | Lowest joint | Lowest native recall | Mean native recall | Mean NLL, nats |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | w4_region | yes | yes | no | 16.67% | 41.67% | 47.22% | 4.1488 |
| 2 | w16_region | yes | yes | no | 16.67% | 37.50% | 46.18% | 4.2072 |
| 3 | w8_plain | yes | yes | no | 16.67% | 37.50% | 42.88% | 3.8590 |
| 4 | w32_plain | yes | yes | no | 12.50% | 39.58% | 46.88% | 4.2687 |
| 5 | w4_plain | yes | yes | no | 12.50% | 37.50% | 42.88% | 3.8628 |
| 6 | w8_region | yes | yes | no | 12.50% | 37.50% | 42.01% | 4.0107 |
| 7 | w16_plain | yes | no | no | 16.67% | 41.67% | 44.62% | 3.9523 |
| 8 | w32_region | yes | no | no | 12.50% | 37.50% | 45.66% | 3.9544 |

The table pools the predefined selection cells and both seeds for ranking. Mean accuracy and NLL weight cells equally. Lowest values cover the two seeds and the applicable cells. Both seeds score the same 12 selection groups within each cell. These extrema and means answer different questions from a single held-out panel's accuracy.

| Width | Qualified training regions, seed 201 | Qualified training regions, seed 202 |
|---:|---:|---:|
| 4 | 17 | 13 |
| 8 | 24 | 26 |
| 16 | 28 | 28 |
| 32 | 32 | 32 |

Each count is a distinct training question and assignment with a verified full-head witness and a second successful native check before optimization. A controller can receive supervision repeatedly from that finite set. The auxiliary objective evaluates its predicted coefficient against the archived cuts. Feasibility of an oracle coefficient alone establishes the existence of a solution in the tested basis.

| End of monitor interval | Largest unrestricted accuracy change | Largest joint change | Largest NLL change, nats |
|---:|---:|---:|---:|
| 160 | 12.50% | 20.83% | 0.4669 |
| 320 | 12.50% | 20.83% | 0.3800 |
| 480 | 16.67% | 20.83% | 0.3768 |
| 640 | 14.58% | 16.67% | 0.4008 |

The changes are maxima over all widths, controller conditions, seeds and applicable monitor cells. The registered stopping rule requires two successive intervals within 4 percentage points of accuracy, 4 points of joint accuracy and 0.025 nats of mean NLL.

The independent development audit covered 4,224 selection predictions, 1,024 ordinary-language observations and 2,160 warm-start comparisons. The largest forward-time log-softmax versus log-partition cross-entropy discrepancy was 0.0001159 nats.

[Full development receipts](results/fit/) · [Protocol and loss](DEVELOPMENT.md) · [Independent verifier](verify_fit23.py)
