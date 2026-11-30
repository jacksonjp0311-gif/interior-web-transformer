# Interior Web Transformer

Six independent transformers form the boundary.
The interior is not empty space and not a routing graph — it is the medium the information travels through and the content that entangles them.
Packets persist across steps so the web holds memory.

This is deliberately different from [six-face-web-transformer](https://github.com/jacksonjp0311-gif/six-face-web-transformer), which uses cube-adjacent lateral gating between residual streams.

## Core claim

- **Boundary**: six full transformer residual streams (attention + FFN).
- **Interior**: a shared set of sparse packet slots. Each boundary transformer can deposit packets into the interior and read entangled packets back. The interior itself is learned content, not a fixed adjacency list.
- **Persistence**: packet state carries forward across batches (with decay). The web is a memory medium, not just a per-step mixer.
- **Entanglement**: packets are not routed to specific neighbors. They mix inside the interior so that what one boundary writes becomes available, transformed, to the others.
- **Inspectable**: you can read any boundary face or dump the current interior packets at any step.

## Minimal geometry

```
Boundary_i  --write-->  Interior packets  --read-->  Boundary_j  (for all i, j)
```

The write is sparse (only top-k packets updated per step). The read is attention over the interior. No hard-coded cube edges. State persists.

## Why this is out of the box

Standard transformers collapse everything into one residual highway.
MoE and multi-branch models select or average parallel paths.
Here the space between the transformers is the primary learned object that also remembers. Credit assignment flows through the interior packets themselves.

## Files

| File | Role |
|------|------|
| `interior_web.py` | Model: six boundaries + persistent InteriorWeb (packet slots) |
| `train.py` | Minimal training loop with interior occupancy logging |
| `requirements.txt` | torch |

## Run

```bash
pip install -r requirements.txt
python interior_web.py          # smoke test + inspect
python train.py --steps 200    # train and watch interior activity
```

## What to watch

- Boundary divergence: do the six transformers stay distinguishable?
- Interior occupancy / packet norm over time: is the web accumulating structure, or collapsing?
- Ablation: replace the learned interior with simple averaging and measure the difference.

## License

MIT
