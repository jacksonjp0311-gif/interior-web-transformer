"""Minimal training loop for Interior Web Transformer."""

import argparse
import torch
import torch.nn.functional as F
from interior_web import InteriorWebTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=32)
    parser.add_argument("--vocab", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InteriorWebTransformer(vocab_size=args.vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for step in range(args.steps):
        tokens = torch.randint(0, args.vocab, (args.batch, args.seq), device=device)
        # next-token prediction target (shifted)
        targets = tokens[:, 1:]
        logits = model(tokens[:, :-1])

        loss = F.cross_entropy(
            logits.reshape(-1, args.vocab),
            targets.reshape(-1),
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 20 == 0 or step == args.steps - 1:
            with torch.no_grad():
                faces, packets = model.inspect(tokens[:1])
                # simple divergence proxy: mean pairwise L2 between faces
                stacked = torch.stack([f.mean(dim=(0, 1)) for f in faces])
                div = torch.pdist(stacked).mean().item()
                pkt_norm = packets.norm().item()
            print(f"step {step:4d}  loss {loss.item():.4f}  face_div {div:.4f}  pkt_norm {pkt_norm:.4f}")


if __name__ == "__main__":
    main()
