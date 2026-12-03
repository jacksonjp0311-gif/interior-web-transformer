"""STORE-aligned ridge values and label-free, bounded native readout."""
import copy
import math
from pathlib import Path
import sys

import torch
from torch import nn

V22 = Path(__file__).resolve().parents[1] / "expression-v2-2"
if str(V22) not in sys.path:
    sys.path.insert(0, str(V22))
from reader22 import Reader as Reader22, NATIVE_RADIUS, state_digest
from memory21 import Memory, apply_matrix, memory20, ridge_update

ARMS = ("A", "B_direct", "B_gate", "C_direct", "C_gate")
TRAINED = ("B_gate", "C_gate")


def direct(r, h, value_norm):
    """A bounded blend with no learned parameters, also used for the A-value control."""
    radius = NATIVE_RADIUS * h.norm(dim=1, keepdim=True)
    alpha = radius / r.norm(dim=1, keepdim=True).clamp_min(value_norm)
    return h + alpha * r, alpha, torch.ones_like(alpha)


class Reader(nn.Module):
    """An immutable historical source plus, for gated arms, two shared scalars."""

    def __init__(self, source, arm):
        super().__init__()
        if arm not in ARMS or source.arm != "D" or source.writer != "ridge62":
            raise ValueError("Expected a registered v2.4 arm and a v2.2 D source")
        if source.base_key.dtype != torch.float32 or source.bytes_per_stream > 524288:
            raise ValueError("Expected a bounded fp32 ridge state")
        self.source = copy.deepcopy(source).eval().requires_grad_(False)
        self.arm = self.readout = arm
        self.seed, self.width, self.rank = source.seed, source.width, source.rank
        self.writer, self.key_dim, self.value_norm = source.writer, source.key_dim, source.value_norm
        if arm in TRAINED:
            self.gate = nn.Parameter(torch.tensor([math.log(.30), 1.], dtype=torch.float32))

    @property
    def base_key(self):
        return self.source.base_key

    @property
    def bytes_per_stream(self):
        return self.source.bytes_per_stream

    def parameter_counts(self):
        return {"trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "frozen": sum(p.numel() for p in self.parameters() if not p.requires_grad),
                "bytes_per_stream": self.bytes_per_stream}

    def initial(self, batch):
        return self.source.initial(batch)

    def matrix(self, state):
        return self.source.matrix(state)

    def address(self, key, *, read=False):
        return self.source.address(key, read=read)

    @torch.no_grad()
    def stored_direction(self, key, value):
        """A consumes lexical features. B and C consume the observed unit vector at STORE."""
        if self.arm == "A":
            v = memory20.unit(value) * self.value_norm
            x = torch.cat((v, memory20.unit(key) * self.value_norm), dim=1)
            return memory20.unit(v + self.source.frozen.wv(x))
        if value.shape != key.shape or not torch.isfinite(value).all():
            raise ValueError("Invalid aligned STORE value")
        # Geometry may return exactly zero for a degenerate, unresolved target row.
        norms = value.norm(dim=1)
        if ((norms != 0) & ((norms - 1).abs() > 1e-4)).any():
            raise ValueError("Expected a unit STORE direction, not a lexical feature")
        return value

    @torch.no_grad()
    def write_traced(self, state, key, value, context):
        if self.arm == "A":
            return self.source.write_traced(state, key, value, context)
        k = self.address(key)
        v = self.stored_direction(key, value) * self.value_norm
        # The write confidence still uses the original first-block contextual feature.
        ctx = memory20.unit(context) * self.value_norm
        beta = self.source.frozen.write_gate(ctx).sigmoid().flatten()
        state = ridge_update(state, k, v, beta)
        one = torch.ones_like(beta)
        return state, {"key": k, "beta": beta, "alpha": one, "local_scale": one}

    def write(self, state, key, value, context):
        return self.write_traced(state, key, value, context)[0]

    @torch.no_grad()
    def retrieve(self, state, key):
        return apply_matrix(self.matrix(state), self.address(key, read=True))

    def blend(self, r, h):
        """Return actual z, alpha and b with z = b h + alpha r. No token IDs enter READ."""
        if self.arm == "A":
            raise ValueError("Inherited v2.2 D has no two-scalar representation")
        z, alpha, background = direct(r, h, self.value_norm)
        if self.arm not in TRAINED:
            return z, alpha, background
        log_tau, suppression = self.gate.unbind()
        fourth = (r.norm(dim=1, keepdim=True) / self.value_norm).pow(4)
        confidence = fourth / (fourth + (4 * log_tau).exp())
        attenuation = confidence * suppression.sigmoid()
        alpha = alpha * confidence
        # Scale the full displacement, so attenuation cannot bypass the same radius.
        radius = NATIVE_RADIUS * h.norm(dim=1, keepdim=True)
        displacement = alpha * r - attenuation * h
        clip = (radius / displacement.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
        alpha = alpha * clip
        background = background - attenuation * clip
        return background * h + alpha * r, alpha, background

    def query(self, state, key, h):
        if self.arm == "A":
            return self.source.query(state, key, h)
        return self.blend(self.retrieve(state, key), h)[0]

    def save(self, path):
        payload = {"format": "iwt-alignment-2.4", "arm": self.arm, "seed": self.seed,
                   "source_digest": state_digest(self.source), "state": self.state_dict()}
        with Path(path).open("xb") as stream:
            torch.save(payload, stream)

    @classmethod
    def load(cls, path, source):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        if (payload["format"] != "iwt-alignment-2.4" or source.seed != payload["seed"]
                or state_digest(source) != payload["source_digest"]):
            raise ValueError("Reader does not match the frozen v2.2 source")
        model = cls(source, payload["arm"])
        model.load_state_dict(payload["state"], strict=True)
        if state_digest(model.source) != payload["source_digest"]:
            raise ValueError("A frozen historical parameter changed")
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite checkpoint")
        return model.eval()
