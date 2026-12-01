"""Frozen-writer retention diagnostics. No loader, gradient updates or model downloads."""
from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


DELAYS = (0, 2, 8, 32)
RULES = ("ordinary", "frozen", "gated")
DECAY = 0.9
ATOL = 2e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capped_deposit(address, value, module):
    scores, indices = (address / module.temperature).topk(module.top_k, dim=-1)
    weights = torch.zeros_like(address).scatter(-1, indices, scores.softmax(-1))
    deposit = weights.unsqueeze(-1) * value.unsqueeze(-2)
    return deposit / deposit.norm(dim=-1, keepdim=True).clamp_min(1.0)


def blending(bank, deposit, rule):
    """The mixing fraction is local to each slot, with no cue or time label."""
    shape = deposit.shape[:-1] + (1,)
    if torch.is_tensor(rule):
        require(rule.dtype == torch.bool and rule.shape == (len(bank),), "Invalid per-lane write policy")
        gated = blending(bank, deposit, "gated")
        return torch.where(rule.reshape((-1,) + (1,) * (gated.ndim - 1)), gated, 1.0 - DECAY)
    if rule == "ordinary":
        return deposit.new_full(shape, 1.0 - DECAY)
    if rule == "frozen":
        return deposit.new_zeros(shape)
    require(rule == "gated", "Unknown write rule")
    size = deposit.norm(dim=-1, keepdim=True)
    similarity = F.cosine_similarity(bank, deposit, dim=-1, eps=1e-12).unsqueeze(-1)
    return (1.0 - DECAY) * (1.0 - similarity).clamp(0, 1) * (size > 0)


def advance(bank, deposit, rule):
    beta = blending(bank, deposit, rule)
    if isinstance(rule, str) and rule == "ordinary":
        return DECAY * bank + (1.0 - DECAY) * deposit, beta
    if isinstance(rule, str) and rule == "frozen":
        return bank, beta
    return (1.0 - beta) * bank + beta * deposit, beta


@torch.inference_mode()
def capture_chunk(web, input_ids, incoming, rule="ordinary"):
    """Run the actual frozen model from a fresh ordinary context.

    A gated closed loop recalculates its read at every site and every prefix.
    A fixed-proposal assay instead asks for the five observed final-prefix
    deposits with an explicitly zero incoming bank and the ordinary rule.
    """
    require(input_ids.ndim == 2 and incoming.ndim == 3 and len(input_ids) == len(incoming),
            "Expected a bank per input stream")
    require((torch.is_tensor(rule) or rule in RULES) and len(web.splices) == 5, "Unsupported write rule or graft")
    previous = web.packet_state
    metrics = getattr(web, "last_metrics", None)
    fields, deposits, handles = {}, [], []

    def observe_value(i, name):
        def hook(module, args, value):
            require((i, name) not in fields, "Projection called twice")
            fields[i, name] = value
        return hook

    def after(i):
        def hook(module, args, output):
            hidden, prior = args
            _, actual, _ = output
            d = capped_deposit(fields.pop((i, "address")), fields.pop((i, "value")), module)
            require(len(deposits) == i and torch.allclose(actual, DECAY * prior + (1 - DECAY) * d,
                    atol=1e-7, rtol=1e-6), "Original recurrence disagrees with observed deposit")
            deposits.append(d[:, -1].clone())
            if isinstance(rule, str) and rule == "ordinary":
                return None
            corrected, _ = advance(prior, d, rule)
            corrected = corrected.expand_as(actual)
            query = module.read["query"](hidden.float()).unsqueeze(-2)
            attention = (query @ corrected.transpose(-1, -2) / math.sqrt(hidden.shape[-1])).softmax(-1)
            mixture = (attention @ corrected).squeeze(-2)
            gated_residual = hidden + module.read["output"](mixture).to(hidden.dtype)
            if torch.is_tensor(rule):
                # Original lanes retain all three native returned tensors. Recomputing
                # their reads in a differently sized GEMM could introduce rounding drift.
                choose = rule[:, None, None]
                return (torch.where(choose, gated_residual, output[0]),
                        torch.where(choose.unsqueeze(-1), corrected, actual),
                        torch.where(choose.unsqueeze(-1), attention, output[2]).detach())
            return gated_residual, corrected, attention.detach()
        return hook

    try:
        for site, splice in enumerate(web.splices):
            for name in ("address", "value"):
                handles.append(splice.write[name].register_forward_hook(observe_value(site, name)))
            handles.append(splice.register_forward_hook(after(site)))
        web.packet_state = incoming
        with last_position_head(web.base):
            web(input_ids)
        require(len(deposits) == 5 and not fields, "Incomplete five-site capture")
        result = web.packet_state.detach().clone()
        reconstructed = incoming
        for d in deposits:
            reconstructed, _ = advance(reconstructed, d, rule)
        require(torch.allclose(reconstructed, result, atol=ATOL, rtol=1e-6),
                "Observed final bank differs from the five last-prefix updates")
        return result, deposits
    finally:
        for handle in handles:
            handle.remove()
        web.packet_state = previous
        if metrics is not None:
            web.last_metrics = metrics


@torch.inference_mode()
def fixed_proposals(web, chunks, batch=32):
    """Cache only identical independently elicited token tuples, never cue labels."""
    require(batch > 0, "Invalid capture batch")
    by_length = defaultdict(list)
    for tokens in sorted(set(tuple(x) for x in chunks)):
        require(len(tokens) > 0, "Empty distractor chunk")
        by_length[len(tokens)].append(tokens)
    result = {}
    for items in by_length.values():
        for pos in range(0, len(items), batch):
            group = items[pos:pos + batch]
            zeros = torch.zeros_like(web.initial_packets).expand(len(group), -1, -1)
            ids = torch.tensor(group, dtype=torch.long, device=zeros.device)
            _, observed = capture_chunk(web, ids, zeros)
            for i, key in enumerate(group):
                result[key] = torch.stack([d[i] for d in observed]).contiguous()
    return result


def split_terms(banks, deposits, beta):
    """Exact midpoint decomposition for adjacent twin lanes of one update.

    Terms are ordered history, differential proposal and differential gate.
    Each holds its sign in the lane-0-minus-lane-1 orientation.
    """
    a, b = banks[::2], banks[1::2]
    da, db = deposits[::2], deposits[1::2]
    ba, bb = beta[::2], beta[1::2]
    mean_beta = 0.5 * (ba + bb)
    history = (1 - mean_beta) * (a - b)
    deposit = mean_beta * (da - db)
    gate = (ba - bb) * (0.5 * (da + db) - 0.5 * (a + b))
    return history, deposit, gate


@contextmanager
def last_position_head(base):
    """All sequence mixing is finished. The actual final norm and head are positionwise."""
    def last(module, args, output):
        if isinstance(output, tuple):
            return (output[0][:, -1:], *output[1:])
        return output[:, -1:]
    handle = base.model.layers[-1].register_forward_hook(last)
    try:
        yield
    finally:
        handle.remove()


def write_rows(stream, rows):
    for row in rows:
        stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def receipt_file(folder, name, value):
    with (Path(folder)/name).open("x", encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def validate_pairs(rows):
    require(bool(rows) and len(rows) % 2 == 0, "Expected adjacent twins")
    groups = set()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        key = (a["replicate"], a["context_id"])
        require(key == (b["replicate"], b["context_id"]) and key not in groups, "Duplicate or unmatched twins")
        groups.add(key)
        require(a["lane"] == 0 and b["lane"] == 1 and a["donor_trial_id"] == b["trial_id"]
                and b["donor_trial_id"] == a["trial_id"], "Unmatched donor IDs")
        require(all(a[k] == b[k] for k in ("candidates", "queries", "unrelated", "competing")),
                "Twin query or delay mismatch")
        require(len(a["unrelated"]) == 32 and set(a["competing"]) == {"2", "8", "32"}, "Incomplete delay schedule")
        for i, chunk in enumerate(a["unrelated"], 1):
            require(len(chunk) == (3 if i in DELAYS else 1), "Unexpected unrelated chunk length")
        for i, chunk in a["competing"].items():
            require(len(chunk) == len(a["unrelated"][int(i) - 1]), "Competing duration mismatch")
        for i in (0, 1):
            ids = a["candidates"][i]
            require(len(ids) == len(set(ids)) == 32 and a["cues"][i] in ids and b["cues"][i] in ids
                    and a["cues"][i] != b["cues"][i], "Candidate panel or twin cue mismatch")
            require(a["histories"][i][:-1] == b["histories"][i][:-1] and
                    all(x["histories"][i][-1] == x["cues"][i] for x in (a, b)), "Mismatched storage grammar")
        true = set(a["cues"] + b["cues"])
        require(len(true) == 4 and not any(true.intersection(x) for x in a["unrelated"] + list(a["competing"].values())),
                "Delay contains an actual stored cue or facts collide")


def norm(tensor):
    return tensor.flatten(1).norm(dim=1)


class TwinTrace:
    """Separate decay of the initial contrast from future differential writes and gates."""

    def __init__(self, initial):
        self.initial = initial
        self.survival = initial.new_ones(initial.shape[:-1] + (1,))
        self.history = initial[::2] - initial[1::2]
        self.proposals = torch.zeros_like(self.history)
        self.gates = torch.zeros_like(self.history)
        self.count = 0

    def fork(self):
        # push() rebinds tensors and never mutates them in place.
        result = object.__new__(TwinTrace)
        result.__dict__ = self.__dict__.copy()
        return result

    def push(self, old, deposits, rule):
        for d in deposits:
            new, beta = advance(old, d, rule)
            _, proposed, gated = split_terms(old, d, beta)
            carry = 1 - 0.5 * (beta[::2] + beta[1::2])
            self.history = carry * self.history
            self.proposals = carry * self.proposals + proposed
            self.gates = carry * self.gates + gated
            self.survival = (1 - beta) * self.survival
            self.count += 1
            old = new
        return old

    def records(self, current):
        observed = current[::2] - current[1::2]
        residual = observed - self.history - self.proposals - self.gates
        maximum = residual.flatten(1).abs().amax(1)
        require(maximum.max() <= ATOL, "Cumulative differential closure violated")
        relative = 0.5 * (norm(current[::2]) + norm(current[1::2]))
        original = self.initial[::2] - self.initial[1::2]
        isolated = DECAY**self.count * original
        old_part = self.survival * self.initial
        deposit_part = current - old_part
        common = 0.5 * (deposit_part[::2] + deposit_part[1::2])
        bounds = self.survival.squeeze(-1) * self.initial.norm(dim=-1) + (1 - self.survival.squeeze(-1))
        excess = (current.norm(dim=-1) - bounds).amax(1).clamp_min(0)
        require(excess.max() <= ATOL, "Convex per-slot bound violated")
        def paired_scalar(values):
            return 0.5 * (values[::2] + values[1::2])
        data = dict(distance=norm(observed), relative_distance=norm(observed)/relative.clamp_min(1e-30),
                    initial_distance=norm(original), old_contrast_norm=norm(self.history),
                    common_ordinary_contrast_norm=norm(isolated),
                    deviation_from_common_ordinary_max_abs=(observed-isolated).flatten(1).abs().amax(1),
                    zero_current_or_initial_direction=((norm(observed)==0) | (norm(original)==0)),
                    differential_deposit_norm=norm(self.proposals), differential_gate_norm=norm(self.gates),
                    common_deposit_norm=norm(common), alignment_to_initial=F.cosine_similarity(
                        observed.flatten(1), original.flatten(1), eps=1e-30),
                    closure_max_abs=maximum, bound_excess=excess.reshape(-1, 2).amax(1),
                    survival_mean=paired_scalar(self.survival.flatten(1).mean(1)),
                    survival_min=self.survival.reshape(len(observed), -1).amin(1),
                    survival_max=self.survival.reshape(len(observed), -1).amax(1),
                    mean_bank_norm=relative, old_absolute_component=paired_scalar(norm(old_part)))
        vals = {k: v.tolist() for k, v in data.items()}
        return [{k: val[i] for k, val in vals.items()} for i in range(len(observed))]


def factorial(banks):
    """Direct AA, BB and crossed AB, BA; one fact changes at a time within each pair."""
    direct, crossed = banks.chunk(2)
    aa, bb = direct[::2], direct[1::2]
    ab, ba = crossed[::2], crossed[1::2]
    first = 0.5 * ((aa - ba) + (ab - bb))
    second = 0.5 * ((aa - ab) + (ba - bb))
    data = dict(first_main_norm=norm(first), second_main_norm=norm(second), interaction_norm=norm(aa - ab - ba + bb),
                first_with_a=norm(aa - ba), first_with_b=norm(ab - bb),
                second_with_a=norm(aa - ab), second_with_b=norm(ba - bb),
                factorial_closure_max_abs=(aa - bb - first - second).flatten(1).abs().amax(1))
    return [{k: float(v[i]) for k, v in data.items()} for i in range(len(first))]


def geometry_rows(rows, banks, trace, delay, condition, rule, crossed=False):
    receipts = trace.records(banks)[:len(rows)//2]
    facts = factorial(banks) if crossed else [None] * len(receipts)
    return [dict(replicate=r["replicate"], context_id=r["context_id"], trial_ids=[r["trial_id"], r["donor_trial_id"]],
                 delay=delay, condition=condition, write=rule, splice_updates=trace.count,
                 ordinary_isolated_amplitude=DECAY**trace.count, geometry=info, factorial=term)
            for r, info, term in zip(rows[::2], receipts, facts, strict=True)]


@torch.inference_mode()
def run_development(base, web, rows, outdir):
    """Fixed-proposal isolation; no inference on qualification rows or adapter fitting."""
    validate_pairs(rows)
    ids = torch.tensor([r["histories"][0] for r in rows], dtype=torch.long)
    first, _ = capture_chunk(web, ids, web.initial_packets.expand(len(rows), -1, -1))
    chunks = [r["histories"][1] for r in rows]
    chunks += [c for r in rows for c in r["unrelated"] + list(r["competing"].values())]
    cache = fixed_proposals(web, chunks)
    n = len(rows)
    def proposals(keys):
        return torch.stack([cache[tuple(k)] for k in keys], dim=1)
    keys = [r["histories"][1] for r in rows]
    pair_keys = keys + [keys[i ^ 1] for i in range(n)]
    second = proposals(pair_keys)
    start = first.repeat(2, 1, 1)
    count = 0
    with (Path(outdir)/"retention_geometry.jsonl").open("x", encoding="utf-8") as sink:
        for rule in ("ordinary", "gated", "frozen_before_second", "frozen_after_both"):
            bank = start
            acquisition = {"frozen_before_second":"frozen", "frozen_after_both":"ordinary"}.get(rule, rule)
            for d in second:
                bank, _ = advance(bank, d, acquisition)
            trace = TwinTrace(bank)
            group = geometry_rows(rows, bank, trace, 0, "immediate", rule, crossed=True)
            write_rows(sink, group)
            count += len(group)
            policy = "frozen" if rule.startswith("frozen_") else rule
            for j in range(1, 33):
                for condition in (("competing", "unrelated") if j in DELAYS else ("unrelated",)):
                    tokens = [r["unrelated"][j-1] if condition == "unrelated" else r["competing"][str(j)]
                              for r in rows]
                    current = trace if condition == "unrelated" else trace.fork()
                    next_bank = current.push(bank, proposals(tokens + tokens), policy)
                    if j in DELAYS:
                        group = geometry_rows(rows, next_bank, current, j, condition, rule, crossed=True)
                        write_rows(sink, group)
                        count += len(group)
                    if condition == "unrelated":
                        bank = next_bank
    receipt = dict(rows=count, proposal_chunks=len(cache), trials=n, regime="fixed_zero_bank_proposals",
                   delays=list(DELAYS), crossed_facts=True, bound_atol=ATOL,
                   shared_deposit_inputs=[list(k) for k in sorted(cache)])
    receipt_file(outdir,"retention_execution.json",receipt)
    return receipt
