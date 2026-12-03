"""Nested, memory-conditioned native read directions with a frozen v2.1 writer."""
from pathlib import Path
import sys

import torch
from torch import nn

V22 = Path(__file__).resolve().parents[1] / "expression-v2-2"
if str(V22) not in sys.path:
    sys.path.insert(0, str(V22))
from reader22 import (COEFFICIENT_LIMIT, CONTROLLER_RANK, Memory, Reader as Reader22,
                      apply_matrix, bounded_sum, memory20, state_digest)

DIRECTIONS = (4, 8, 16, 32)
V22_FILE_SHA256 = {
    201: "644ec7de7479bfcd9b34444234f1751a1f4e2f7af3a411f7b12a9dc9cc3f0278",
    202: "7a6f10d5b4e63998f5a4f5c599b5c8e8811fe847c9d2cc59880d97ad6218c302",
}


def walsh_signs(width, count):
    """Real +/-1 contrasts in the frozen residual-channel order, excluding the constant."""
    coordinate = torch.arange(width)
    masks = []
    for frequency in range(1, count + 1):
        bits = coordinate & frequency
        parity = torch.zeros_like(bits)
        for shift in range(frequency.bit_length()):
            parity ^= (bits >> shift) & 1
        masks.append(1 - 2 * parity)
    return torch.stack(masks, dim=-1).float() if masks else torch.empty(width, 0)


class Reader(Reader22):
    """Same packed per-stream state. Only the shared coefficient controller can train."""

    def __init__(self, source, directions):
        if type(source) is not Reader22 or source.arm != "D" or directions not in DIRECTIONS:
            raise ValueError("Expected a deployed v2.2 D reader and a registered direction count")
        super().__init__(source.frozen, "D")
        self.load_state_dict(source.state_dict(), strict=True)
        self.source_v22_digest = state_digest(source)
        self.directions = directions
        self.register_buffer("signs", walsh_signs(self.width, directions - 4), persistent=False)
        if directions > 4:
            with torch.random.fork_rng(devices=[]):
                self.extra_coefficients = nn.Linear(CONTROLLER_RANK, directions - 4)
                nn.init.zeros_(self.extra_coefficients.weight)
                nn.init.zeros_(self.extra_coefficients.bias)

    @classmethod
    def from_v22(cls, source, directions):
        return cls(source, directions)

    @torch.no_grad()
    def basis_from_read(self, r, h, z0):
        inherited = super().basis_from_read(r, h, z0)
        if self.directions == 4:
            return inherited
        scale = h.norm(dim=1, keepdim=True) * self.confidence(r)
        extra = (scale * memory20.unit(r)).unsqueeze(-1) * self.signs
        return torch.cat((inherited, extra), dim=-1)

    def predict_coefficients(self, r, key, h):
        # Keep the ordered four-coordinate matmul identical for initialized parity.
        hidden = self.latent(r, key, h)
        learned = self.coefficients(hidden)
        origin = learned.new_tensor([1., 0., 0., 0.])
        first = (origin + COEFFICIENT_LIMIT * learned.tanh()).clamp(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT)
        if self.directions == 4:
            return first
        extra = COEFFICIENT_LIMIT * self.extra_coefficients(hidden).tanh()
        return torch.cat((first, extra), dim=1)

    def query_from_read(self, r, key, h, z0=None):
        if z0 is None:
            z0 = self.reference_from_read(r, h)
        weights = self.predict_coefficients(r, key, h)
        basis = self.basis_from_read(r, h, z0)
        origin = weights.new_tensor([1., 0., 0., 0.])
        displacement = apply_matrix(basis[:, :, :4].contiguous(), weights[:, :4].contiguous() - origin)
        if self.directions > 4:
            displacement = displacement + apply_matrix(basis[:, :, 4:], weights[:, 4:])
        return bounded_sum(h, z0, displacement)

    def save(self, path):
        config = dict(width=self.width, writer=self.writer, readout=self.frozen.readout,
                      seed=self.seed, rank=self.rank)
        payload = {"format": "iwt-reader-2.3", "directions": self.directions, "base_config": config,
                   "source_v22_digest": self.source_v22_digest, "frozen_state_sha256": state_digest(self.frozen),
                   "state": self.state_dict()}
        with Path(path).open("xb") as stream:
            torch.save(payload, stream)

    @classmethod
    def load(cls, path, source=None):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if payload["format"] != "iwt-reader-2.3":
            raise ValueError("Unexpected v2.3 reader format")
        if source is None:
            source = Reader22(Memory(**payload["base_config"]), "D")
        elif state_digest(source) != payload["source_v22_digest"] or state_digest(source.frozen) != payload["frozen_state_sha256"]:
            raise ValueError("Checkpoint references a different v2.2 reader or v2.1 writer")
        model = cls(source, payload["directions"])
        model.load_state_dict(payload["state"], strict=True)
        if state_digest(model.frozen) != payload["frozen_state_sha256"]:
            raise ValueError("Stored frozen substrate changed")
        model.source_v22_digest = payload["source_v22_digest"]
        return model.eval()
