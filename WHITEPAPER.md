# Interior Web Transformers: Sparse Packet Memory as a First-Class Substrate

**James Jackson**  
November 2026

## Abstract

We propose an architecture in which six boundary transformers share a persistent interior of sparse packet slots. The interior is not a routing graph and not an attention shortcut; it is learned content that persists across steps with exponential decay. Information deposited by any boundary remains available, attenuated, to all others. We derive the governing recurrence, state the three balance conditions required for stability, and outline a surgery protocol that grafts the web onto a frozen pretrained transformer (Qwen-style) by training only two small projections. An ablation against mean-pooling is the falsifier.

## 1. Geometry

Six independent transformer residual streams form the boundary. Between them sits a fixed set of packet vectors $p \in \mathbb{R}^{P \times D}$. Each boundary may write sparsely into the packets and read from them via attention. There is no central processor and no hard-coded adjacency. The only coupling is the shared state.

This differs from cube-adjacent neighbor gating (six-face-web-transformer) and from mixture-of-experts routing. In both of those systems interconnection is a control-flow decision. Here interconnection is content.

## 2. Recurrence

Let $d_t$ be the sparse deposit produced by the six boundaries at step $t$. The packet state evolves as

$$p_t = \lambda p_{t-1} + (1-\lambda) \, \mathrm{norm}(d_t)$$

with $\lambda \approx 0.9$. This is a leaky integrator. After $n$ steps a deposit retains energy $\lambda^n$:

| steps | remaining |
|-------|-----------|
| 7     | 47.8%     |
| 10    | 34.9%     |
| 15    | 20.6%     |

A deposit from ten steps earlier still holds more than one-third of its energy and can outvote a single fresh write. The past has a seat at the table.

## 3. Balance Conditions

Three conditions must hold or the system fails.

**Rank.** The write projects $D$-dimensional boundary summaries into $P$ packets. If the useful signal has rank $R$, then $P \ge R$ or information is discarded before the read. At Qwen scale ($D=3584$) a packet count in the low hundreds remains cheap; packet operations are linear in $P$, not quadratic.

**Norm.** Without a bound, deposits accumulate when their mean exceeds $1-\lambda$. Cap each deposit by its norm (or apply LayerNorm) before the residual update.

**Gradient.** Top-$k$ selection is non-differentiable. A straight-through estimator (soft scores in the backward pass, hard mask in the forward) is required. Temperature near 5 keeps sparsity without starving dead packets of gradient.

## 4. Compute

At each of five splice points between six blocks the web performs one write and one read, each $O(n P D)$. Against full transformer blocks this is negligible. With $n=2048$, $D=3584$, $P=64$ the web adds roughly one million operations per token — noise next to quadratic attention. The web is free at the sizes that matter. It only ceases to be free if layers are removed rather than bridged.

## 5. Surgery Protocol (Qwen)

1. Load a frozen Qwen (or any decoder-only stack).
2. Partition the layers into six contiguous blocks (e.g., 32 layers → six blocks of ~5).
3. At each of the five boundaries between blocks, insert:
   - a write projection (boundary summary → packet deposit)
   - a read projection (packets → residual addition)
4. Train only those projections. All original weights remain frozen.
5. Initialize packets near zero. Let the run fill them.

The method applies to any plain residual transformer. It does not map to non-transformer backbones (Mamba, RWKV, diffusion).

## 6. Ablation and Falsification

Replace the learned interior with mean-pooling of the six boundary states. Same blocks, same data, same number of steps. Measure:

- packet-norm trajectory (does the web accumulate structure?)
- task performance on any long-horizon probe
- whether read attention collapses to a single packet

If the web version does not outperform the mean baseline, the interconnection-as-content claim is false for that task. Publish the null.

## 7. What This Is Not

It is not an organism. It has no metabolism, growth, or repair. It is a fortress of six towers whose interior roads are a learned, decaying field. The only biological echo worth retaining is the IIR spiral of the decay term.

It is not a claim of greater intelligence. It is a claim that a persistent, inspectable, low-cost coupling between frozen blocks can be measured. The measurement decides.

## Appendix A — Origin (Open)

The six-boundary geometry was first noticed in a remote-viewing session. That session is recorded here as history, not as evidence. The architecture stands or falls on the ablation.

## References

- jacksonjp0311-gif/six-face-web-transformer (lateral cube gating)
- This repository (interior as content)
