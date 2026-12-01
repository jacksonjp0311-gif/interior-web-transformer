# Native bridge development

**The single-fact development gate failed.** On four development contexts with two value assignments each, untouched Qwen recovered the answer on all eight intact single-fact prompts. After the ordinary context reset, each of the seven packet configurations recovered 0/8 with its correct bank and 0/8 with the alternate-value bank, both among 32 candidates and across the full vocabulary. The projection-only interface had the lowest mean correct-bank log loss. The registered selection rule froze this interface for one sealed single-fact diagnostic. Crossed-fact and delay training remained blocked. [Selection and gates](development/selection.json) · [Raw development scores](development/bridge_dev.jsonl)

| Model | Own-bank full-vocabulary CE (nats) | Symmetric true-over-foil margin (logits) | Correct · donor 32-way hits | Correct · donor unrestricted hits |
|---|---:|---:|---:|---:|
| Historical | 12.24902932 | −0.00019936 | 0 · 0 | 0 · 0 |
| Novelty | 12.32151805 | −0.00403729 | 0 · 0 | 0 · 0 |
| Plain recurrent | 16.19867815 | +0.00092844 | 0 · 0 | 0 · 0 |
| Fixed delta | 12.30455672 | −0.00035730 | 0 · 0 | 0 · 0 |
| Projection only | 12.24900918 | −0.00019759 | 0 · 0 | 0 · 0 |
| Writer only | 12.31588496 | −0.01567274 | 0 · 0 | 0 · 0 |
| Combined | 12.31496189 | −0.01627901 | 0 · 0 | 0 · 0 |

Each entry in the hit columns shows two counts, with eight queries per count. Swapping exchanges the stored value while the query remains the same. Projection only lowered mean CE by **0.00002014 nats per target** against the historical projection. Its cue margin had the wrong sign for the registered criterion. The plain recurrent arm's positive mean margin came with zero exact hits. These are selection-panel results. The development competence test on both crossed facts gave **2/16** intact unrestricted hits (12.5%), below the 80% prerequisite for unrestricted crossed recall. [Objective, thresholds and model configurations](BRIDGE.md)

## What the addresses did

The first-site geometry used one stored assignment from each of four distinct development contexts. Every sparse writer selected four slots per input. The plain recurrent control used its fixed 64-slot rate profile and produced numerical effective rank 1. The following quantities describe the Gram matrix of four L2-normalized write addresses. Coherence is the largest off-diagonal cosine. [Raw geometry at all five sites](development/bridge_geometry.jsonl)

| First-site address | Maximum coherence | Entropy effective rank |
|---|---:|---:|
| Historical | 0.7502 | 2.9393 |
| Fixed delta | 0.7604 | 2.8611 |
| Writer only, after fitting | 0.9904 | 2.0867 |
| Combined, after fitting | 0.9334 | 2.0222 |

Both fitted delta variants had more closely aligned addresses on this panel than the fixed delta. The training coherence penalty gave no guarantee against that behavior on different contexts. Across all three delta variants at five sites and four development inputs, capping changed no recorded update. The maximum Euclidean discrepancy from the ideal 0.9 addressed-error contraction was $5.69\times10^{-8}$. This verifies the local update algebra for these proposals. The native head still had zero exact development hits. [Update records](development/bridge_updates.jsonl) · [Derivation and tensor fixtures](test_bridge17.py)

## Evidence and replay

Each of the three fitted variants received two SPSA updates with the same contexts and perturbations. All original parameters stayed frozen. The audit reconstructed 12 signed objectives, 48 signed training rows, 56 selection rows, 35 geometry receipts and every saved coefficient digest. Replaying the two optimizer steps reproduced all three privately retained 16-parameter vectors bit for bit. Correct and swapped native cue scores and margins can be recalculated from the candidate logits. The recorded unrestricted log partitions provide full-vocabulary CE. Replaying the objective uses scalar receipts for full-vocabulary language KL and training-address coherence. [Training scores](development/bridge_train.jsonl) · [Independent verification](bridge_development_verification.json)

Development fitting and selection took 282.859 seconds. The supervised worker, including asset verification, took 313.625 seconds on eight logical CPU cores. The selected configuration hash is `bf8676a09411a93fe65caa07da46f6649127b9f278f173bc5f672e718d671284`. The selection receipt hash is `0349ae6bf7bda19663a7c9d4a1d9747526ef4047afe51b4fb033ad4c1d7557bd`. [Supervisor receipt](development/resource.json)

From the repository root, run `python -B evidence/binding_v1_7/verify17_development.py` with CPU PyTorch and NumPy. The verifier uses the training and development records only. Its optional `--private LOCAL_DIRECTORY` argument additionally compares the local coefficient files against the independent optimizer replay.
