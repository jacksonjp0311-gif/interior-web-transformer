"""Exact residual capture and activation restoration for one frozen Qwen forward.

The layer arithmetic matches DecoderLayer.forward: pre-norm attention, residual add,
pre-norm MoE, residual add. A patch replaces hidden rows at named positions and then
the native modules continue. There is no Jacobian.
"""

from __future__ import annotations

import torch

from preregistered import HEAD_AGREE_ATOL, WIRING_ATOL


def rms(x, scale, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * scale


def patch_at(hidden, site, patch):
    if not patch or site not in patch:
        return hidden
    spec = patch[site]
    positions = spec["positions"]
    values = spec["values"]
    if hidden.ndim != 3 or values.shape[-1] != hidden.shape[-1]:
        raise ValueError("A patch must match [batch, position, hidden].")
    out = hidden.clone()
    out[:, positions, :] = values.to(device=out.device, dtype=out.dtype)
    return out


def take(hidden, positions):
    return hidden[:, positions, :].detach().to(dtype=torch.float32, device="cpu").clone()


def layer_forward(layer, hidden, angles, index0, patch=None, sink=None, keep=None):
    def name(kind):
        return f"L{index0 + 1}.{kind}"

    hidden = patch_at(hidden, name("pre"), patch)
    if sink is not None and keep is not None:
        sink[name("pre")] = take(hidden, keep)
    x = rms(hidden, layer.attn_norm_weight, layer.config.eps)
    mixed = layer.delta_net(x) if layer.is_delta else layer.attention(x, angles)
    post = hidden + mixed
    post = patch_at(post, name("post_attn"), patch)
    if sink is not None and keep is not None:
        sink[name("post_attn")] = take(post, keep)
    y = post + layer.moe(rms(post, layer.post_attention_norm_weight, layer.config.eps))
    y = patch_at(y, name("post_mlp"), patch)
    if sink is not None and keep is not None:
        sink[name("post_mlp")] = take(y, keep)
    return y


def reference_layer(layer, hidden, angles):
    """The uninstrumented residual update. Tests compare this with layer_forward."""
    x = rms(hidden, layer.attn_norm_weight, layer.config.eps)
    mixed = layer.delta_net(x) if layer.is_delta else layer.attention(x, angles)
    post = hidden + mixed
    return post + layer.moe(rms(post, layer.post_attention_norm_weight, layer.config.eps))


def query_alignment(donor_ids, recipient_ids, query_ids):
    """True when both sequences end in the same query at the same absolute index."""
    query = list(query_ids)
    if not query:
        return False

    def start(ids):
        ids = list(ids)
        if len(ids) < len(query) or ids[-len(query):] != query:
            return None
        return len(ids) - len(query)

    left, right = start(donor_ids), start(recipient_ids)
    return left is not None and left == right


def head_rows(model, token_ids):
    rows = model.store.tensor(model.head, list(token_ids), dtype=torch.float32)
    if rows.shape[0] != len(token_ids):
        raise ValueError("The vocabulary head did not return one row per token.")
    return rows


def logits_from_hidden(model, hidden):
    from qwen_gguf import _FrozenLinear

    vocab = model.config.vocab_size
    pieces = [
        _FrozenLinear.apply(hidden, model.store, model.head, slice(i, min(i + 4096, vocab)))
        for i in range(0, vocab, 4096)
    ]
    return torch.cat(pieces, dim=-1)


def forward_native(model, input_ids, patch=None, keep_positions=None, full_final=False, logit_index=None):
    """One full-chunk forward. Positions in `keep_positions` are captured after each patch point.

    `full_final` stores the whole final normalized residual. The wiring check replaces
    that tensor and must not be reduced to the answer position first.
    """
    if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= model.config.max_position_embeddings:
        raise ValueError("Expected unpadded token ids within the checkpoint context.")
    sink = {}
    hidden = model.embed(input_ids)
    hidden = patch_at(hidden, "embed", patch)
    if keep_positions is not None:
        sink["embed"] = take(hidden, keep_positions)
    positions = torch.arange(input_ids.size(1), device=hidden.device)
    phase = torch.outer(positions.to(model.inv_freq.dtype), model.inv_freq)[:, None, :]
    angles = phase.cos(), phase.sin()
    for index, layer in enumerate(model.model.layers):
        hidden = layer_forward(layer, hidden, angles, index, patch, sink, keep_positions)
    pre_norm = hidden
    if keep_positions is not None:
        sink["pre_final_norm"] = take(pre_norm, keep_positions)
    hidden = rms(hidden, model.output_norm, model.config.eps)
    hidden = patch_at(hidden, "final_norm", patch)
    if keep_positions is not None:
        sink["final_norm"] = take(hidden, keep_positions)
    if full_final:
        sink["final_norm.full"] = hidden.detach().to(dtype=torch.float32, device="cpu").clone()
    scored = select_scored_hidden(hidden, logit_index)
    logits = logits_from_hidden(model, scored)
    return logits, sink


def select_scored_hidden(hidden, logit_index):
    """Keep one sequence position for the native head.

    A negative index counts from the end. The slice `hidden[:, -1:0]` is empty,
    so the last-token scoring path must resolve `-1` before slicing.
    """
    if logit_index is None:
        return hidden
    index = int(logit_index)
    length = int(hidden.shape[1])
    if index < 0:
        index += length
    if not 0 <= index < length:
        raise IndexError(f"logit index {logit_index} is outside a sequence of length {length}")
    return hidden[:, index:index + 1]


def margin_matches_logits(h, u1, u2, logits, i, j, b1=0.0, b2=0.0):
    from margin import binary_margin, logit_gap

    predicted = binary_margin(h.double(), u1.double(), u2.double(), b1, b2)
    direct = logit_gap(logits.double().reshape(-1), i, j)
    return abs(float(predicted - direct)) <= HEAD_AGREE_ATOL


def wiring_ok(donor_logits, recomputed_logits):
    if donor_logits.shape != recomputed_logits.shape:
        return False
    return bool(torch.allclose(donor_logits, recomputed_logits, atol=WIRING_ATOL, rtol=0.0))


def same_norm_random(delta, generator):
    """A control vector with the donor difference's Euclidean norm and a random direction."""
    flat = delta.reshape(-1).float()
    draw = torch.randn(flat.shape, generator=generator, dtype=flat.dtype)
    norm = flat.norm()
    draw = draw / draw.norm().clamp_min(1e-12) * norm
    return draw.reshape_as(delta)
