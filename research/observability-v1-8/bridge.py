"""A small packet-to-native map. It runs only after a qualifying causal site passes.

Teacher activations may be training targets. They are not inputs at evaluation.
The four arms share the same rank, step count, and learning rate.
"""

from __future__ import annotations

import torch
from torch import nn


def objective(log_packet, target, log_intact, margin_correct, margin_swapped, language_excess, lam, mu, nu, delta):
    """CE + λ KL(intact || packet) + μ hinge + ν language excess above the tolerance."""
    ce = -log_packet[target]
    intact = log_intact.exp()
    kl = torch.sum(intact * (log_intact - log_packet))
    hinge = torch.clamp(delta - (margin_correct - margin_swapped), min=0.0)
    return ce + lam * kl + mu * hinge + nu * language_excess


class Bridge(nn.Module):
    """Maps a bank summary and a query vector to a residual update of rank `rank`."""

    def __init__(self, bank_dim, query_dim, hidden, rank):
        super().__init__()
        if not 1 <= rank <= min(bank_dim, hidden):
            raise ValueError("Bridge rank must fit the bank and the hidden width.")
        self.down = nn.Linear(bank_dim + query_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)

    def forward(self, bank, query):
        if bank.shape[0] != query.shape[0]:
            raise ValueError("The bridge sees one bank row and one query row per stream.")
        return self.up(torch.tanh(self.down(torch.cat((bank, query), dim=-1))))


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


def train_steps(module, loss_fn, steps, lr, seed):
    """Equal-budget Adam. loss_fn closes over the current weights and returns a scalar."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        value = loss_fn()
        value.backward()
        opt.step()
        losses.append(float(value.detach()))
    return losses
