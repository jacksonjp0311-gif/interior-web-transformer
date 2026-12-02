"""Native current-chunk matrix memories. Only the returned state crosses a reset."""
from pathlib import Path
import sys

import torch
from torch import nn

LEGACY = Path(__file__).resolve().parent.parent / "associative-v2"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
import memory20

WRITERS = ("additive64", "additive62", "selective62", "ridge62")
READOUTS = ("original", "corrected")
RIDGE = 0.25


def apply_matrix(matrix, key):
    return torch.bmm(matrix, key.unsqueeze(2)).squeeze(2)


def ridge_update(state, key, value, beta):
    """Vectorized recursive weighted ridge. S is stacked above P in each lane."""
    width = value.shape[-1]
    matrix, covariance = state[:, :width], state[:, width:]
    if not torch.isfinite(beta).all() or (beta < 0).any():
        raise ValueError("Recursive ridge requires finite, nonnegative confidence")
    pk = apply_matrix(covariance, key)
    curvature = (key * pk).sum(1)
    denominator = 1 + beta * curvature
    if not torch.isfinite(denominator).all() or (denominator <= 0).any():
        raise FloatingPointError("Nonpositive or nonfinite ridge denominator")
    gain = pk * (beta / denominator).unsqueeze(1)
    residual = value - apply_matrix(matrix, key)
    fitted = matrix + residual.unsqueeze(2) * gain.unsqueeze(1)
    new_covariance = covariance - gain.unsqueeze(2) * pk.unsqueeze(1)
    # In exact arithmetic the inverse is symmetric. Average the two computed entries.
    new_covariance = (new_covariance + new_covariance.transpose(1, 2)) * 0.5
    updated = torch.cat((fitted, new_covariance), dim=1)
    if not torch.isfinite(updated).all():
        raise FloatingPointError("Nonfinite recursive ridge state")
    return updated


def selective_update(matrix, key, value, beta, cap):
    """Replace only the addressed action, under the Frobenius budget."""
    previous = apply_matrix(matrix, key)
    # With a unit key this removes exactly its one-dimensional input subspace.
    perpendicular = matrix - previous.unsqueeze(2) * key.unsqueeze(1)
    desired = previous + beta[:, None] * (value - previous)
    room_squared = (cap**2 - perpendicular.square().sum((1, 2))).clamp_min(0)
    # Clamp below sqrt to keep the derivative finite at a saturated cap.
    room = torch.where(room_squared > 0, room_squared.clamp_min(1e-16).sqrt(),
                       torch.zeros_like(room_squared))
    local = (room / desired.norm(dim=1).clamp_min(1e-8)).clamp_max(1)
    difference = desired * local[:, None] - previous
    updated = matrix + difference.unsqueeze(2) * key.unsqueeze(1)
    return torch.where((beta == 0)[:, None, None], matrix, updated), local


class Memory(memory20.Memory):
    """One immutable v2 source per seed, copied into each registered comparison."""

    def __init__(self, width, writer, readout, seed=201, rank=16):
        if writer not in WRITERS or readout not in READOUTS:
            raise ValueError("Unregistered writer or readout")
        dim = 64 if writer == "additive64" else 62
        super().__init__(width, "additive-gated", seed, key_dim=dim, rank=rank)
        self.writer, self.readout = writer, readout
        if readout == "corrected":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 21000)
                self.correction = memory20.LowRank(width, width, rank)
            self.lexical_gain = nn.Parameter(torch.tensor(0.0))
            self.background_gain = nn.Parameter(torch.tensor(0.0))

    @classmethod
    def from_v20(cls, source, writer, readout):
        if source.kind != "additive-gated" or source.key_dim != 64:
            raise ValueError("Expected the original 64-dimensional additive-gated model")
        result = cls(source.width, writer, readout, source.seed, source.rank)
        destination = result.state_dict()
        for name, tensor in source.state_dict().items():
            if name == "base_key":
                tensor = tensor[:, :result.key_dim]
            elif name in ("wk.up.weight", "wq.up.weight"):
                tensor = tensor[:result.key_dim]
            destination[name].copy_(tensor)
        return result

    @property
    def bytes_per_stream(self):
        rows = self.width + (self.key_dim if self.writer == "ridge62" else 0)
        return rows * self.key_dim * self.base_key.element_size()

    def initial(self, batch):
        matrix = super().initial(batch)
        if self.writer != "ridge62":
            return matrix
        covariance = torch.eye(self.key_dim, device=matrix.device, dtype=matrix.dtype) / RIDGE
        return torch.cat((matrix, covariance.expand(batch, -1, -1)), dim=1)

    def matrix(self, state):
        return state[:, :self.width]

    def _write(self, state, key, value, context, trace):
        k = self.address(key)
        lex = memory20.unit(value) * self.value_norm
        ctx = memory20.unit(context) * self.value_norm
        v = memory20.unit(lex + self.wv(torch.cat((lex, memory20.unit(key) * self.value_norm), dim=1))) * self.value_norm
        beta = self.write_gate(ctx).sigmoid().flatten()
        if self.writer.startswith("additive"):
            # Mirror the published operation order, including its denominator floor.
            proposed = state + (beta.reshape(-1, 1) * v).unsqueeze(2) * k.unsqueeze(1)
            alpha = (self.cap / proposed.flatten(1).norm(dim=1).clamp_min(1e-8)).clamp_max(1)
            output = proposed * alpha[:, None, None]
            local = None
        elif self.writer == "selective62":
            output, local = selective_update(state, k, v, beta, self.cap)
            alpha = None
        else:
            output = ridge_update(state, k, v, beta)
            alpha = local = None
        if not trace:
            return output
        one = torch.ones_like(beta)
        return output, {"key": k.detach(), "beta": beta.detach(),
                        "alpha": one if alpha is None else alpha.detach(),
                        "local_scale": one if local is None else local.detach()}

    def write(self, state, key, value, context):
        return self._write(state, key, value, context, False)

    def write_traced(self, state, key, value, context):
        return self._write(state, key, value, context, True)

    def query(self, state, key, residual):
        matrix = self.matrix(state)
        native = super().query(matrix, key, residual)
        if self.readout == "original":
            return native
        read = apply_matrix(matrix, self.address(key, read=True))
        lexical = memory20.unit(read + self.bridge(read))
        background = memory20.unit(residual)
        # Learn direction and background suppression exclusively through native training logits.
        magnitude = read.norm(dim=1, keepdim=True) / self.value_norm
        confidence = magnitude / (0.25 + magnitude)
        delta = (self.lexical_gain.tanh() * lexical
                 - self.background_gain.tanh() * background
                 + self.correction(read / self.value_norm))
        delta = delta / delta.norm(dim=1, keepdim=True).clamp_min(1)
        return native + 2 * residual.norm(dim=1, keepdim=True) * confidence * delta

    def save(self, path):
        config = {"width": self.width, "writer": self.writer, "readout": self.readout,
                  "seed": self.seed, "rank": self.rank}
        with Path(path).open("xb") as stream:
            torch.save({"config": config, "state": self.state_dict()}, stream)

    @classmethod
    def load(cls, path):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        model = cls(**payload["config"])
        model.load_state_dict(payload["state"], strict=True)
        return model.eval()


class StreamMemory:
    """A label-free deployed stream, with no trace or cross-chunk feature cache."""
    __slots__ = ("runtime", "model", "state")

    def __init__(self, runtime, model):
        if model.base_key.dtype != torch.float32 or model.bytes_per_stream > 524288:
            raise ValueError("Deployment requires an fp32 state within 512 KiB")
        self.runtime, self.model = runtime, model
        self.reset()

    @torch.no_grad()
    def reset(self):
        self.state = self.model.initial(1)

    @torch.no_grad()
    def store(self, current_tokens):
        f = memory20.write_features(self.runtime, [current_tokens])
        self.state = self.model.write(self.state, f.key, f.value, f.context)

    @torch.no_grad()
    def recall(self, query_tokens):
        f = memory20.features(self.runtime, [query_tokens])
        return self.runtime.head(self.model.query(self.state, f.key, f.context))[0]
