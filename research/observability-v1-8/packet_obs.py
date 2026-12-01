"""Read the frozen splice while it runs. The hooks record tensors and do not replace outputs.

The write check is the published recurrence: committed = 0.9 * prior + 0.1 * deposit,
with a maximum absolute error of 2e-6 at the last position. A larger error aborts the
worker. It is an apparatus failure, not evidence about memory.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

TOLERANCE = 2e-6


def committed_bank(prior_last, deposit_last):
    return 0.9 * prior_last + 0.1 * deposit_last


def recurrence_ok(actual, prior_last, deposit_last, tolerance=TOLERANCE):
    error = (actual - committed_bank(prior_last, deposit_last)).abs()
    if not torch.isfinite(error).all():
        return False, float("inf")
    peak = float(error.amax())
    return peak <= tolerance, peak


@contextmanager
def last_position(base):
    """Score the final token only. Earlier splices still see the whole chunk."""

    def shorten(_module, _args, output):
        if isinstance(output, tuple):
            return (output[0][:, -1:], *output[1:])
        return output[:, -1:]

    handle = base.model.layers[-1].register_forward_hook(shorten)
    try:
        yield
    finally:
        handle.remove()


def observe(web, token_ids, bank, writing):
    """Run one graft forward.

    `token_ids` is a long tensor [batch, length]. `bank` is [batch, slots, hidden]
    or None, which uses the graft's initial packets. `writing` selects the deposit
    check. The read check is the query mixture closure.
    """
    if token_ids.ndim != 2 or token_ids.shape[0] == 0:
        raise ValueError("Expected a nonempty batch of token ids.")
    parts = {}
    receipts = {}
    handles = []

    def attach(layer, name):
        def hook(_module, args, output):
            key = (layer, name)
            if key in parts:
                raise RuntimeError("Repeated splice projection")
            parts[key] = output[:, -1].detach()
            if name == "address":
                parts[(layer, "input")] = args[0][:, -1].detach()
            if name == "projected":
                parts[(layer, "mixture")] = args[0][:, -1].detach()

        return hook

    def finish(site, module):
        def hook(_module, args, output):
            previous = args[1][:, -1]
            actual = output[1][:, -1].detach()
            if writing:
                address = parts.pop((site, "address"))
                value = parts.pop((site, "value"))
                summary = parts.pop((site, "input"))
                chosen, index = (address / module.temperature).topk(module.top_k, dim=-1)
                mass = torch.zeros_like(address).scatter(1, index, chosen.softmax(dim=-1))
                raw = mass[:, :, None] * value[:, None, :]
                deposit = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1.0)
                ok, peak = recurrence_ok(actual, previous, deposit)
                if not ok:
                    raise RuntimeError(f"Splice write recurrence failed at site {site}: {peak}")
                receipts[site] = {
                    "input": summary.cpu(),
                    "address": address.cpu(),
                    "value": value.cpu(),
                    "deposit": deposit.cpu(),
                    "commit": actual.cpu(),
                    "error": peak,
                }
            else:
                attention = output[2][:, -1, 0].detach()
                mixture = parts.pop((site, "mixture"))
                projected = parts.pop((site, "projected"))
                reconstructed = (attention[:, None, :] @ actual).squeeze(1)
                peak = float((mixture - reconstructed).abs().amax())
                if peak > TOLERANCE or not torch.isfinite(mixture).all():
                    raise RuntimeError(f"Query mixture closure failed at site {site}: {peak}")
                receipts[site] = {
                    "mixture": mixture.cpu(),
                    "projected": projected.cpu(),
                    "residual": output[0][:, -1].detach().cpu(),
                    "attention": attention.cpu(),
                    "commit": actual.cpu(),
                    "error": peak,
                }

        return hook

    saved_bank, saved_metrics = web.packet_state, web.last_metrics
    try:
        for site, module in enumerate(web.splices, 1):
            if writing:
                for name in ("address", "value"):
                    handles.append(module.write[name].register_forward_hook(attach(site, name)))
            else:
                handles.append(module.read["output"].register_forward_hook(attach(site, "projected")))
            handles.append(module.register_forward_hook(finish(site, module)))
        web.packet_state = None if bank is None else bank.detach()
        with last_position(web.base):
            logits = web(token_ids)
        if parts:
            raise RuntimeError("Splice capture left unused tensors")
        if logits.ndim != 3 or logits.shape[1] != 1:
            raise RuntimeError("The last-position head was not applied")
        carried = None if web.packet_state is None else web.packet_state.detach().cpu().clone()
        return logits[:, 0].detach(), carried, receipts
    finally:
        for handle in handles:
            handle.remove()
        web.packet_state, web.last_metrics = saved_bank, saved_metrics
