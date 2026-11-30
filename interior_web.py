"""
Interior Web Transformer

Six boundary transformers.
A shared interior of sparse packet slots that is itself learned content.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryTransformer(nn.Module):
    """One face of the boundary: a small residual transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x


class InteriorWeb(nn.Module):
    """
    Shared interior: a fixed number of packet slots.
    Boundaries write sparsely into it; everyone reads a gated mix back.
    The packets are content, not routing.
    """

    def __init__(self, n_packets: int, d_model: int):
        super().__init__()
        self.n_packets = n_packets
        self.packets = nn.Parameter(torch.randn(n_packets, d_model) * 0.02)

        # Write projection (boundary -> packet space)
        self.write_proj = nn.Linear(d_model, d_model)
        # Read projection (packet space -> boundary)
        self.read_proj = nn.Linear(d_model, d_model)

        # Per-boundary gate for how much interior to mix in
        self.read_gate = nn.Linear(d_model, 1)

    def write(self, boundary_states: list[torch.Tensor]) -> None:
        """
        Sparse write: each boundary contributes to a soft selection of packets.
        For the skeleton we do a simple mean deposit; later this becomes top-k or attention.
        """
        # boundary_states: list of 6 tensors [B, T, D]
        # Collapse sequence and batch for a crude global write
        stacked = torch.stack([s.mean(dim=(0, 1)) for s in boundary_states], dim=0)  # [6, D]
        deposit = self.write_proj(stacked.mean(0))  # [D]
        # Soft update all packets (placeholder for sparse)
        self.packets.data = 0.99 * self.packets.data + 0.01 * deposit.unsqueeze(0)

    def read(self, boundary_state: torch.Tensor) -> torch.Tensor:
        """
        Each boundary reads a gated mix of the interior packets.
        """
        # boundary_state: [B, T, D]
        packet_mix = self.packets.mean(0)  # [D] — later: attention over packets
        packet_mix = self.read_proj(packet_mix)  # [D]
        gate = torch.sigmoid(self.read_gate(boundary_state.mean(dim=1, keepdim=True)))  # [B, 1, 1]
        return boundary_state + gate * packet_mix


class InteriorWebTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        n_packets: int = 32,
        n_boundaries: int = 6,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.boundaries = nn.ModuleList(
            [BoundaryTransformer(d_model, n_heads, d_ff) for _ in range(n_boundaries)]
        )
        self.interior = InteriorWeb(n_packets, d_model)
        self.readout = nn.Linear(d_model * n_boundaries, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T]
        x = self.embed(tokens)  # [B, T, D]

        # Run all boundaries
        face_states = [boundary(x) for boundary in self.boundaries]

        # Write into interior (shared content)
        self.interior.write(face_states)

        # Read entangled interior back into each face
        face_states = [self.interior.read(fs) for fs in face_states]

        # Concatenate for readout
        concat = torch.cat(face_states, dim=-1)  # [B, T, 6*D]
        logits = self.readout(concat)
        return logits

    def inspect(self, tokens: torch.Tensor):
        """Return boundary states and current interior packets."""
        x = self.embed(tokens)
        faces = [boundary(x) for boundary in self.boundaries]
        return faces, self.interior.packets.detach()


if __name__ == "__main__":
    model = InteriorWebTransformer(vocab_size=1000)
    tokens = torch.randint(0, 1000, (2, 16))
    logits = model(tokens)
    faces, packets = model.inspect(tokens)
    print("logits:", logits.shape)
    print("faces:", len(faces), faces[0].shape)
    print("interior packets:", packets.shape)
    print("OK")
