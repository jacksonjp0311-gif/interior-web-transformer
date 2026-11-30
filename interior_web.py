"""
Interior Web Transformer

Six boundary transformers.
A shared interior of sparse packet slots that is itself learned content.
Writes are sparse (top-k attention); reads are full attention over packets.
Packets persist across forward passes so the interior holds memory.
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
    Shared interior: fixed packet slots that are learned content and persist.
    Sparse write via top-k attention deposit.
    Read via attention from boundary tokens to packets.
    """

    def __init__(self, n_packets: int, d_model: int, top_k: int = 4, decay: float = 0.95):
        super().__init__()
        self.n_packets = n_packets
        self.d_model = d_model
        self.top_k = top_k
        self.decay = decay

        # Learnable + persistent packet content
        self.packets = nn.Parameter(torch.randn(n_packets, d_model) * 0.02)

        # Projections for write (boundary summary -> query/key/value)
        self.write_q = nn.Linear(d_model, d_model)
        self.write_k = nn.Linear(d_model, d_model)
        self.write_v = nn.Linear(d_model, d_model)

        # Projections for read (boundary tokens attend to packets)
        self.read_q = nn.Linear(d_model, d_model)
        self.read_k = nn.Linear(d_model, d_model)
        self.read_v = nn.Linear(d_model, d_model)

        self.norm_packets = nn.LayerNorm(d_model)

    def write(self, boundary_states: list[torch.Tensor]) -> torch.Tensor:
        """
        Sparse write: each boundary summary attends to packets, only top-k get the deposit.
        Returns updated packets (functional, so gradients flow through the current step).
        """
        # Summarize each boundary: [n_boundaries, D]
        summaries = torch.stack([s.mean(dim=(0, 1)) for s in boundary_states], dim=0)

        # Queries from boundaries, keys/values from current packets
        q = self.write_q(summaries)          # [6, D]
        k = self.write_k(self.packets)       # [P, D]
        v = self.write_v(self.packets)       # [P, D]

        # Attention scores: boundaries -> packets
        scores = torch.matmul(q, k.T) / (self.d_model ** 0.5)  # [6, P]

        # Top-k sparse: keep only the highest scoring packets per boundary
        topk_vals, topk_idx = scores.topk(self.top_k, dim=-1)  # [6, top_k]
        sparse_scores = torch.full_like(scores, float("-inf"))
        sparse_scores.scatter_(1, topk_idx, topk_vals)
        attn = F.softmax(sparse_scores, dim=-1)  # [6, P]

        # Deposit: weighted update to packets
        deposit = torch.matmul(attn.T, self.write_v(summaries))  # [P, D]
        # Residual update with decay so packets stay stable and accumulate
        updated = self.decay * self.packets + (1.0 - self.decay) * self.norm_packets(deposit)
        return updated

    def commit(self, updated_packets: torch.Tensor) -> None:
        """Persist the updated packets for the next forward (memory)."""
        # Detach so the optimizer sees the parameter update separately;
        # gradients still flowed through the read that used this update.
        with torch.no_grad():
            self.packets.copy_(updated_packets)

    def read(self, boundary_state: torch.Tensor, packets: torch.Tensor) -> torch.Tensor:
        """
        Attention read: each token in the boundary attends to the interior packets.
        """
        # boundary_state: [B, T, D], packets: [P, D]
        B, T, D = boundary_state.shape
        q = self.read_q(boundary_state)                 # [B, T, D]
        k = self.read_k(packets).unsqueeze(0)           # [1, P, D]
        v = self.read_v(packets).unsqueeze(0)           # [1, P, D]

        # Expand keys/values for batch
        k = k.expand(B, -1, -1)
        v = v.expand(B, -1, -1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)  # [B, T, P]
        attn = F.softmax(scores, dim=-1)
        mixed = torch.matmul(attn, v)  # [B, T, D]

        # Residual mix
        return boundary_state + mixed


class InteriorWebTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        n_packets: int = 32,
        n_boundaries: int = 6,
        top_k: int = 4,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.boundaries = nn.ModuleList(
            [BoundaryTransformer(d_model, n_heads, d_ff) for _ in range(n_boundaries)]
        )
        self.interior = InteriorWeb(n_packets, d_model, top_k=top_k)
        self.readout = nn.Linear(d_model * n_boundaries, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T]
        x = self.embed(tokens)  # [B, T, D]

        # Run all boundaries independently
        face_states = [boundary(x) for boundary in self.boundaries]

        # Sparse write into interior (functional update that gradients can flow through)
        updated_packets = self.interior.write(face_states)

        # Attention read from the updated interior back into each face
        face_states = [
            self.interior.read(fs, updated_packets) for fs in face_states
        ]

        # Persist the new packet state for the next step (true memory)
        self.interior.commit(updated_packets)

        # Concatenate for readout
        concat = torch.cat(face_states, dim=-1)  # [B, T, 6*D]
        logits = self.readout(concat)
        return logits

    def inspect(self, tokens: torch.Tensor):
        """Return boundary states and current (persisted) interior packets."""
        x = self.embed(tokens)
        faces = [boundary(x) for boundary in self.boundaries]
        return faces, self.interior.packets.detach()

    def reset_interior(self):
        """Clear memory (useful between independent sequences)."""
        with torch.no_grad():
            self.interior.packets.normal_(0, 0.02)


if __name__ == "__main__":
    model = InteriorWebTransformer(vocab_size=1000)
    tokens = torch.randint(0, 1000, (2, 16))
    logits = model(tokens)
    faces, packets = model.inspect(tokens)
    print("logits:", logits.shape)
    print("faces:", len(faces), faces[0].shape)
    print("interior packets:", packets.shape)
    print("OK")
