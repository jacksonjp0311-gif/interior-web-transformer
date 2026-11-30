# Interior Web Transformer

Six boundary transformers.  
A persistent interior of sparse packet slots that is itself learned content.

**White paper:** [WHITEPAPER.md](WHITEPAPER.md)

## What this is

A fortress of six towers (boundary transformers) whose interior roads are a learned, decaying field of packet vectors. The packets persist across steps. Information deposited by any tower remains available, attenuated, to the others. Interconnection is content, not routing.

This is deliberately different from [six-face-web-transformer](https://github.com/jacksonjp0311-gif/six-face-web-transformer), which uses cube-adjacent lateral gating.

## Architecture (one sentence)

**Block** = a contiguous slice of frozen pretrained weights (Qwen-style).  
**Packet** = one of the sixteen (or more) learned vectors living in the interior.

The only new trainable parameters are the write and read projections. Everything else stays frozen.

## Governing recurrence

$$p_t = \lambda p_{t-1} + (1-\lambda)\,\mathrm{norm}(d_t)$$

With $\lambda=0.9$ a deposit from ten steps earlier still holds ~35% of its energy.

```bash
python simulate_decay.py
```

## Files

| File | Role |
|------|------|
| `WHITEPAPER.md` | The paper: recurrence, balance conditions, surgery protocol, ablation |
| `interior_web.py` | Working model: six boundaries + persistent InteriorWeb |
| `train.py` | Minimal training loop (face divergence + packet norm) |
| `simulate_decay.py` | Pure-Python decay numbers for the paper |
| `requirements.txt` | torch |

## Run the toy

```bash
pip install -r requirements.txt
python interior_web.py          # smoke test
python train.py --steps 200    # watch packet norm
python simulate_decay.py       # paper numbers
```

## Surgery (the actual experiment)

1. Load frozen Qwen (or any decoder-only stack).
2. Slice layers into six blocks.
3. Graft write + read projections at the five boundaries.
4. Train only the projections.
5. Ablate against mean-pooling. Publish whatever the numbers say.

Full protocol is in the white paper.

## License

MIT
