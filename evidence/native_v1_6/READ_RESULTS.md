# Phase B · Native reader development

The dev selection rule chose **identity** on eight independent twin contexts (16 lanes). All three systems received the same native reset queries. Each pair differs only in the stored cue. A smaller full-vocabulary cross-entropy qualified the system for the sealed study.

| Reader | Own CE (nats) | Donor CE (nats) | CE gain over original (nats) | Margin (logits) | Two-choice hits | 32-way own / donor hits | Full-vocabulary own / donor hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 15.4379309 | 15.4355518 | +0.0000000 | -0.002379 | 8/16 | 0 / 0 | 0 / 0 |
| regularized | 15.4384798 | 15.4405188 | -0.0005489 | +0.002039 | 8/16 | 0 / 0 | 0 / 0 |
| identity | 15.2275000 | 15.2222063 | +0.2104308 | -0.005294 | 9/16 | 0 / 0 | 0 / 0 |

For the selected reader, the paired mean gain in correct-bank log loss was +0.2104308 nats per token against original. 7/8 selection contexts had lower mean loss. The individual context gains ranged from -0.0343562 to +0.6368771 nats. These contexts participated in selection. Independent qualification carries the recall claim.

## Optimization and reproducibility

The input and output training-only contrast bases had active ranks 4 and 4. The verifier recovered all 16 signed probe objectives from 64 training observations and independently checked the 48 native selection records. The largest difference in saved coefficient norms between the float64 arithmetic replay and the float32 worker was 6.62e-08.

| Reader | θ norm after fourth update | Language KL range across signed probes (nats) |
|---|---:|---:|
| regularized | 1.01825 | 0.00425887 to 0.0115089 |
| identity | 1.52725 | 0.00411564 to 0.0132585 |

Phase B took 143.406 seconds within its 690-second budget. The training and selection alphabets comprised 256 and 256 distinct candidate IDs with zero overlap. Each split also used distinct cue-erased native contexts.

The selection receipt has SHA-256 `ef442bca9c5325766c1174adca57690db3f4040897023852d1b68ef484c6a173`. The selected tensor digest is `71313bff1b2ef5e77eaae121b38ba327df722384d9d60e0fb4e6687eb68df42b`.

Full-vocabulary CE subtracts the target logit from the supplied global log partition. The scorer retained the 32 candidate logits, global winner and log partition. Language KL enters the replay from recorded scalar receipts. The underlying language probability vectors were not retained. Candidate tensors stay in local storage. Native output scores were produced by the actual frozen Qwen suffix.

Replay from the package directory with `python verify_read_development.py --markdown`. The optional `--private PATH` checks canonical tensor digests against a local development run. [Protocol](READ_INTERFACE.md) · [Selection receipt](development/phase_b_selection.json) · [Development raw predictions](development/phase_b_dev_predictions.jsonl)
