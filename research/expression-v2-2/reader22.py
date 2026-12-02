"""Frozen v2.1 ridge storage and label-free native readouts for v2.2."""
import copy
import hashlib
import math
from pathlib import Path
import sys

import torch
from torch import nn

V21 = Path(__file__).resolve().parent.parent / "interference-v2-1"
if str(V21) not in sys.path:
    sys.path.insert(0, str(V21))
from memory21 import Memory, StreamMemory, apply_matrix, memory20

ARMS = ("A", "B", "C", "D")
NATIVE_RADIUS = 4.0
COEFFICIENT_LIMIT = 8.0
CONTROLLER_RANK = 16


def state_digest(module):
    """Portable identity of the named parameters and fixed address buffer."""
    checksum = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        checksum.update(str((name, str(value.dtype), tuple(value.shape))).encode("ascii"))
        checksum.update(value.numpy().tobytes())
    return checksum.hexdigest()


def bounded_sum(h, z0, extra):
    """Return the actual inherited sum bit-for-bit whenever no change is proposed."""
    proposed = z0 + extra
    displacement = proposed - h
    radius = NATIVE_RADIUS * h.norm(dim=-1, keepdim=True)
    length = displacement.norm(dim=-1, keepdim=True)
    return torch.where(length > radius,
                       h + displacement * (radius / length.clamp_min(1e-20)),
                       proposed)


class Reader(nn.Module):
    """The only stream state is the packed v2.1 matrix and inverse covariance."""

    def __init__(self, frozen, arm):
        super().__init__()
        if arm not in ARMS or (frozen.writer, frozen.readout) != ("ridge62", "corrected"):
            raise ValueError("Expected a registered arm and the corrected v2.1 ridge checkpoint")
        self.frozen = copy.deepcopy(frozen).eval().requires_grad_(False)
        self.arm = self.readout = arm
        self.writer = frozen.writer
        self.seed, self.width, self.rank, self.key_dim = frozen.seed, frozen.width, frozen.rank, frozen.key_dim
        self.value_norm = frozen.value_norm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(22019 + self.seed)
            if arm == "B":
                self.scalar = nn.Linear(3, 1)
                nn.init.zeros_(self.scalar.weight)
                nn.init.zeros_(self.scalar.bias)
            elif arm in ("C", "D"):
                self.encoder = nn.Linear(3 * self.width + 1, CONTROLLER_RANK)
                self.coefficients = nn.Linear(CONTROLLER_RANK, 4 if arm == "D" else 3)
                nn.init.zeros_(self.coefficients.weight)
                nn.init.zeros_(self.coefficients.bias)
                if arm == "C":
                    self.direction = nn.Linear(CONTROLLER_RANK, self.width, bias=False)
                    nn.init.zeros_(self.direction.weight)

    @classmethod
    def from_v21(cls, source, arm):
        return cls(source, arm)

    @property
    def base_key(self):
        return self.frozen.base_key

    @property
    def bytes_per_stream(self):
        return self.frozen.bytes_per_stream

    def parameter_counts(self):
        return {"trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "frozen": sum(p.numel() for p in self.parameters() if not p.requires_grad),
                "frozen_buffers": sum(b.numel() for b in self.frozen.buffers()),
                "bytes_per_stream": self.bytes_per_stream}

    def initial(self, batch):
        return self.frozen.initial(batch)

    def matrix(self, state):
        return self.frozen.matrix(state)

    @torch.no_grad()
    def address(self, feature, *, read=False):
        return self.frozen.address(feature, read=read)

    @torch.no_grad()
    def write(self, state, key, value, context):
        return self.frozen.write(state, key, value, context)

    @torch.no_grad()
    def write_traced(self, state, key, value, context):
        return self.frozen.write_traced(state, key, value, context)

    @torch.no_grad()
    def frozen_read(self, state, key, h):
        r = apply_matrix(self.matrix(state), self.address(key, read=True))
        return r, self.reference_from_read(r, h)

    @torch.no_grad()
    def reference_from_read(self, r, h):
        # Match the ordering in memory20.Memory.query and memory21.Memory.query.
        f = self.frozen
        bridged = r + f.bridge(r)
        direction = bridged / f.value_norm
        magnitude = r.norm(dim=1, keepdim=True) / f.value_norm
        gate = torch.sigmoid(f.read_gate(memory20.unit(h) * f.value_norm) + 4 * (magnitude - .5))
        strength = (2 * f.gain.sigmoid()) * gate
        direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1)
        base = h + h.norm(dim=1, keepdim=True) * strength * direction
        delta = (f.lexical_gain.tanh() * memory20.unit(bridged)
                 - f.background_gain.tanh() * memory20.unit(h) + f.correction(r / f.value_norm))
        delta = delta / delta.norm(dim=1, keepdim=True).clamp_min(1)
        return base + 2 * h.norm(dim=1, keepdim=True) * (magnitude / (.25 + magnitude)) * delta

    def confidence(self, r):
        magnitude = r.norm(dim=1, keepdim=True) / self.value_norm
        return magnitude / (.25 + magnitude)

    @torch.no_grad()
    def basis_from_read(self, r, h, z0):
        """Four physical displacement columns [batch, width, 4] for D and the oracle."""
        scale = h.norm(dim=1, keepdim=True) * self.confidence(r)
        return torch.stack((z0 - h, -scale * memory20.unit(h),
                            scale * memory20.unit(self.frozen.bridge(r)),
                            scale * memory20.unit(self.frozen.correction(r / self.value_norm))), dim=-1)

    @torch.no_grad()
    def oracle_basis(self, state, key, h):
        r, z0 = self.frozen_read(state, key, h)
        return self.basis_from_read(r, h, z0)

    def latent(self, r, key, h):
        # Shared across identities and vocabulary rows. The hidden dimension is fixed.
        inputs = torch.cat((self.value_norm * memory20.unit(r), self.value_norm * memory20.unit(key),
                            self.value_norm * memory20.unit(h), self.confidence(r)), dim=1)
        return self.encoder(inputs).tanh()

    def predict_coefficients(self, r, key, h):
        if self.arm != "D":
            raise ValueError("Only the distilled reader uses the four oracle coordinates")
        learned = self.coefficients(self.latent(r, key, h))
        origin = learned.new_tensor([1., 0., 0., 0.])
        return (origin + COEFFICIENT_LIMIT * learned.tanh()).clamp(-COEFFICIENT_LIMIT, COEFFICIENT_LIMIT)

    def query_from_read(self, r, key, h, z0=None):
        """Same current query, using its immutable read for exact training-cache reuse."""
        if z0 is None:
            z0 = self.reference_from_read(r, h)
        if self.arm == "A":
            return z0
        if self.arm == "B":
            stats = torch.cat((self.confidence(r), (memory20.unit(r) * memory20.unit(h)).sum(1, keepdim=True),
                               (memory20.unit(r) * memory20.unit(key)).sum(1, keepdim=True)), dim=1)
            gain = (1 + COEFFICIENT_LIMIT * self.scalar(stats).tanh()).clamp(0, COEFFICIENT_LIMIT)
            extra = (gain - 1) * (z0 - h)
        elif self.arm == "C":
            hidden = self.latent(r, key, h)
            scale = h.norm(dim=1, keepdim=True) * self.confidence(r)
            gain, background, lexical = (COEFFICIENT_LIMIT * self.coefficients(hidden).tanh()).split(1, dim=1)
            extra = (gain * (z0 - h) + scale * (-background * memory20.unit(h)
                     + lexical * memory20.unit(r) + self.direction(hidden) / math.sqrt(self.width)))
        else:
            weights = self.predict_coefficients(r, key, h)
            inherited = weights.new_tensor([1., 0., 0., 0.])
            extra = apply_matrix(self.basis_from_read(r, h, z0), weights - inherited)
        return bounded_sum(h, z0, extra)

    def query(self, state, key, h):
        r, z0 = self.frozen_read(state, key, h)
        return self.query_from_read(r, key, h, z0)

    def save(self, path):
        config = dict(width=self.width, writer=self.writer, readout=self.frozen.readout,
                      seed=self.seed, rank=self.rank)
        payload = {"format": "iwt-reader-2.2", "arm": self.arm, "base_config": config,
                   "frozen_state_sha256": state_digest(self.frozen), "state": self.state_dict()}
        with Path(path).open("xb") as out:
            torch.save(payload, out)

    @classmethod
    def load(cls, path, source=None):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["format"] != "iwt-reader-2.2":
            raise ValueError("Unexpected reader checkpoint format")
        if source is not None and state_digest(source) != data["frozen_state_sha256"]:
            raise ValueError("Checkpoint references a different frozen substrate")
        model = cls(Memory(**data["base_config"]), data["arm"])
        model.load_state_dict(data["state"], strict=True)
        if data["frozen_state_sha256"] != state_digest(model.frozen):
            raise ValueError("Stored writer or inherited readout changed")
        return model.eval()
