"""Measure the frozen writer at the final causal prefix of each history chunk.

The address/value hooks observe the actual projection inputs and outputs. A
separate calculation reconstructs the top-k capped deposit and checks it against
the incoming bank and the actual splice output. The fifth immediate bank is
also the bank committed by the original wrapper. All enrolled readers are
diagnostics with access to a reference example for each candidate class.
"""

from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter

SOURCE = Path(__file__).resolve().parents[1] / "diagnostic_v1_1" / "run.py"
V11_SHA_LF = "dbdf8730007d9f5c563d026f58b652ae9d52bca62e7c8de8a1bd3316f15a324b"
if hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != V11_SHA_LF:
    raise ValueError("Unexpected frozen v1.1 diagnostic source")
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("qualification_frozen_v11", SOURCE)
v11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)
v1 = v11.v1
torch = v11.torch
require = v11.require
REPRESENTATIONS = ("input", "deposit", "bank")


def capped_deposit(address, value, temperature, top_k):
    active_logits, ids = (address / temperature).topk(top_k, dim=-1)
    mass = torch.zeros_like(address).scatter(-1, ids, active_logits.softmax(dim=-1))
    raw = mass.unsqueeze(-1) * value.unsqueeze(1)
    return raw / raw.norm(dim=-1, keepdim=True).clamp_min(1.0)


def observe_history(web, tokens):
    """One ordinary frozen forward with temporary observation hooks, removed even on error."""
    require(len(web.splices) == 5, "Expected five frozen splices")
    observed, partial, errors, handles = {}, {}, [], []

    def address_hook(site):
        def hook(_projection, args, output):
            require(site not in partial, "Repeated address projection at one splice")
            partial[site] = {"input": args[0][:, -1].detach().clone(), "address": output[:, -1].detach().clone()}
        return hook

    def value_hook(site):
        def hook(_projection, args, output):
            row = partial[site]
            require(torch.equal(args[0][:, -1], row["input"]), "Address and value summary differ")
            row["value"] = output[:, -1].detach().clone()
        return hook

    def finish_hook(site):
        def hook(splice, args, output):
            hidden, prior = args
            _, all_banks, _ = output
            row = partial.pop(site)
            lengths = torch.arange(1, hidden.shape[1] + 1, device=hidden.device)[None, :, None]
            summary = (hidden.float().cumsum(1) / lengths)[:, -1]
            require(torch.equal(summary, row["input"]), "Projected input differs from the causal prefix mean")
            deposit = capped_deposit(row["address"], row["value"], splice.temperature, splice.top_k)
            actual = all_banks[:, -1]
            expected = 0.9 * prior[:, -1] + 0.1 * deposit
            require(torch.isfinite(actual).all() and torch.isfinite(row["input"]).all() and
                    torch.allclose(expected, actual, rtol=1e-6, atol=1e-7), "Write recurrence failed")
            slot_norms = deposit.norm(dim=-1)
            require((slot_norms <= 1 + 2e-6).all() and ((slot_norms > 0).sum(1) <= splice.top_k).all(),
                    "Invalid reconstructed row cap or sparse support")
            errors.append((actual - expected).abs().max().item())
            observed[site, "input"] = row["input"]
            observed[site, "deposit"] = deposit.flatten(1).contiguous()
            observed[site, "bank"] = actual.flatten(1).detach().clone()
        return hook

    try:
        for site, splice in enumerate(web.splices, start=1):
            handles.append(splice.write["address"].register_forward_hook(address_hook(site)))
            handles.append(splice.write["value"].register_forward_hook(value_hook(site)))
            handles.append(splice.register_forward_hook(finish_hook(site)))
        web.reset_state()
        web(tokens)
    finally:
        for handle in handles:
            handle.remove()
    require(len(observed) == 15 and not partial and len(errors) == 5, "Missing splice observation")
    require(torch.equal(observed[5, "bank"], web.packet_state.flatten(1)), "Fifth bank differs from committed bank")
    return observed, max(errors)


def dump_exclusive(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as sink:
        json.dump(obj, sink, indent=2, allow_nan=False)
        sink.write("\n")
        sink.flush()
        os.fsync(sink.fileno())


def flush_rows(sink, rows):
    sink.write("".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))
    sink.flush()
    os.fsync(sink.fileno())



DOMAINS = {("A", "familiar"): 0, ("B", "familiar"): 0, ("A", "unseen"): 4096, ("B", "unseen"): 4128}
STAGES = [(site, rep) for site in range(1, 6) for rep in REPRESENTATIONS]


def stage_name(stage):
    site, representation = stage
    return f"s{site}_{representation}"


class Choices(v11.Choices):
    """Use the v1.1 score recorder on the v1.2 token ranges fixed before enrollment."""

    def __init__(self, rows):
        self.rows = rows
        self.groups = defaultdict(list)
        offsets, ab = [], []
        for i, row in enumerate(rows):
            require(row["lane"] == i % 2 and row["donor_trial_id"] == rows[i ^ 1]["trial_id"],
                    "Expected canonical adjacent twin lanes")
            group = (row["replicate"], row["domain"])
            require(group == (rows[i ^ 1]["replicate"], rows[i ^ 1]["domain"]), "Mixed-domain twin")
            self.groups[group].append(i)
            offsets.append(DOMAINS[group])
            left = i - i % 2
            ab.append((rows[left]["cue_id"], rows[left + 1]["cue_id"]))
        offsets = torch.tensor(offsets)[:, None]
        self.candidates = offsets + torch.arange(32)
        self.pair_indices = torch.tensor(ab) - offsets
        require(((self.pair_indices >= 0) & (self.pair_indices < 32)).all(), "Candidate outside fixed domain")


def calibrated_readers(web, references):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in references:
        grouped[row["replicate"], row["domain"]][row["ref_id"]].append(row)
    require(set(grouped) == set(DOMAINS), "Missing reference group")
    readers, receipts = {}, []
    max_error = 0.0
    for group, contexts in sorted(grouped.items()):
        tick = perf_counter()
        observations, context_ids = [], []
        for ref_id, rows in sorted(contexts.items()):
            rows = sorted(rows, key=lambda r: r["cue_id"])
            require([r["cue_id"] for r in rows] == list(range(DOMAINS[group], DOMAINS[group] + 32)),
                    "Incomplete reference candidate list")
            role = rows[0]["role"]
            require(all(r["role"] == role for r in rows), "Inconsistent reference roles")
            features, error = observe_history(web, torch.tensor([r["history"] for r in rows]))
            observations.append(features)
            context_ids.append((ref_id, role))
            max_error = max(max_error, error)
        require([role for _, role in context_ids] == ["prototype", "prototype", "calibration"],
                "Invalid enrollment/calibration reference order")
        for stage in STAGES:
            matrices = [observed.pop(stage) for observed in observations]
            reader, receipt = v11.reference_reader(*matrices)
            readers[group, stage] = reader
            digests = [dict(ref_id=ref_id, role=role, feature_sha256=v11.tensor_digest(value))
                       for (ref_id, role), value in zip(context_ids, matrices, strict=True)]
            receipts.append(dict(replicate=group[0], domain=group[1], stage=stage_name(stage),
                                 feature_width=matrices[0].shape[1], references=digests, **receipt))
            del matrices
        web.reset_state()
        v1.report("writer_reference_group", tick, replicate=group[0], domain=group[1], streams=96)
    return readers, dict(reference_streams=len(references), scale_floor=v11.SCALE_FLOOR,
                         frozen_v11_runner_sha256_lf=V11_SHA_LF, committed_stage="s5_bank",
                         reference_feature_dtype="float32", derived_tensor_dtype="float64",
                         max_final_prefix_recurrence_abs_error=max_error, readers=receipts)


def calibrated_scores(vectors, stage, readers, choices):
    scores = torch.empty((len(vectors), 32), dtype=torch.float64)
    zero_scores = torch.empty_like(scores)
    for group, indices in choices.groups.items():
        center, templates, scale = readers[group, stage]
        actual = torch.nn.functional.normalize(vectors[indices].double() - center, dim=1)
        scores[indices] = (actual @ templates.T) / scale
        literal_zero = torch.nn.functional.normalize((-center)[None, :], dim=1)
        zero_scores[indices] = (literal_zero @ templates.T) / scale
    return scores, zero_scores


def paired_records(scores, zero_scores, choices):
    own = choices.records(scores, full=False)
    zero = choices.records(zero_scores, full=False)
    return [dict(own=own[i], swapped=own[i ^ 1], zero=zero[i]) for i in range(len(own))]


def score_stages(observed, readers, choices):
    output = [{} for _ in choices.rows]
    for stage in STAGES:
        vectors = observed[stage]
        D = (vectors[::2] - vectors[1::2]).norm(dim=1).repeat_interleave(2).tolist()
        scored = paired_records(*calibrated_scores(vectors, stage, readers, choices), choices)
        for i in range(len(output)):
            output[i][stage_name(stage)] = dict(D=D[i], **scored[i])
    return output


def old_ridge_scores(bank, ridge):
    weight, bias = ridge
    x = bank.cpu().contiguous().numpy().reshape(len(bank), -1, order="C").astype("float64")
    return torch.from_numpy(x @ weight + bias)


def fixed_embeddings(base):
    # Input embeddings alone supply these directions; no new-ID bank examples are used.
    tables = {}
    for start in sorted(set(DOMAINS.values())):
        raw = base.store.tensor("token_embd.weight", slice(start, start + 32)).double()
        require(len(raw) == 32 and torch.isfinite(raw).all(), "Invalid frozen embedding rows")
        tables[start] = torch.nn.functional.normalize(raw, dim=1)
    return tables


def transfer_records(committed, choices, ridge, tables):
    # Reproduce the v1 full-vocabulary reader's scores on the predefined 32 candidates.
    # Restrict the matrix multiplication to these rows. No unrestricted winner is reported.
    states = torch.cat((committed, torch.zeros_like(committed[:1])))
    old_scores = old_ridge_scores(states, ridge)
    old_scores -= old_scores.mean(dim=1, keepdims=True)
    direction = torch.nn.functional.normalize(old_scores @ tables[0], dim=1)
    actual = torch.empty((len(committed), 32), dtype=torch.float64)
    zeros = torch.empty_like(actual)
    for group, indices in choices.groups.items():
        candidates = tables[DOMAINS[group]]
        actual[indices] = direction[indices] @ candidates.T
        zeros[indices] = direction[-1:] @ candidates.T
    return paired_records(actual, zeros, choices)


def native_controls(base, web, rows, choices, reset_logits):
    history, delay, query = (torch.tensor([r[k] for r in rows]) for k in ("history", "delay", "query"))
    require(query.shape == (len(rows), 1) and (query == 100).all(), "Unexpected keyed query")
    bank = v1.capture(web, delay)
    n = len(rows)
    twin = torch.arange(n) ^ 1
    web.packet_state = torch.cat((bank, bank[twin], torch.zeros_like(bank[:1])))
    packed = web(query[:1].expand(2 * n + 1, -1).contiguous())[:, -1]
    own, swapped, zero, error = v11.branch_outputs(packed, n, twin, choices)
    web.reset_state()
    reset = choices.records(reset_logits.expand(n, -1), full=True)
    intact = choices.records(v1.raw_last(base, torch.cat((history, delay, query), dim=1)), full=True)
    return [dict(own=own[i], swapped=swapped[i], zero=zero[i], reset=reset[i], intact=intact[i])
            for i in range(n)], error


@torch.inference_mode()
def run_writer(base, web, ridge, panels, outdir):
    """Run one sealed writer panel and its original-grammar positive control on supplied frozen modules."""
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    calibration = root / "calibration.json"
    writer_path = root / "writer_predictions.jsonl"
    positive_path = root / "positive_predictions.jsonl"
    require(not any(p.exists() for p in (calibration, writer_path, positive_path)),
            "Writer outputs require a fresh destination")
    keyed, references, positive = (panels[k] for k in ("keyed", "references", "positive"))
    require((len(keyed), len(references), len(positive)) == (128, 384, 64), "Unexpected panel size")
    require(not any(p.requires_grad for p in web.parameters()) and not any(m.training for m in web.modules()),
            "Writer requires the frozen web in evaluation mode")
    tick = perf_counter()
    readers, receipt = calibrated_readers(web, references)
    # Commit reference feature/prototype/calibration digests and scales before scoring any evaluation stream.
    dump_exclusive(calibration, receipt)
    v1.report("writer_calibration_sealed", tick, readers=len(receipt["readers"]), reference_streams=len(references))
    tables = fixed_embeddings(base)
    reset_logits = v1.raw_last(base, torch.tensor([[100]]))
    with writer_path.open("x", encoding="utf-8", newline="\n") as sink:
        for start in range(0, len(keyed), 32):
            rows = keyed[start:start+32]
            choices = Choices(rows)
            tick = perf_counter()
            observed, error = observe_history(web, torch.tensor([r["history"] for r in rows]))
            v1.report("writer_capture", tick, rows=len(rows), recurrence_max_abs=error, committed_bank_exact=True)
            tick = perf_counter()
            stages = score_stages(observed, readers, choices)
            transfer = transfer_records(observed[5, "bank"], choices, ridge, tables)
            del observed
            v1.report("writer_enrolled_and_transfer_readers", tick, rows=len(rows))
            tick = perf_counter()
            native, mirror_error = native_controls(base, web, rows, choices, reset_logits)
            flush_rows(sink, [dict(row, stages=stages[i], transfer=transfer[i], native=native[i])
                              for i, row in enumerate(rows)])
            v1.report("writer_native_and_flush", tick, completed_rows=start+len(rows), donor_logit_max_abs=mirror_error)
    del readers

    # Original familiar ridge control reads the bank immediately after [cue, f0, f1, f2].
    # The query is intentionally absent from the reader inputs, as in the original probe.
    with positive_path.open("x", encoding="utf-8", newline="\n") as sink:
        for start in range(0, len(positive), 32):
            tick = perf_counter()
            rows = positive[start:start+32]
            choices = Choices(rows)
            require(all(r["domain"] == "familiar" for r in rows), "Positive control requires familiar cues")
            web.reset_state()
            committed = v1.capture(web, torch.tensor([r["history"] for r in rows]))
            raw = old_ridge_scores(torch.cat((committed, torch.zeros_like(committed[:1]))), ridge)
            controls = paired_records(raw[:-1], raw[-1:].expand(len(rows), -1), choices)
            flush_rows(sink, [dict(r, scores=result) for r, result in zip(rows, controls, strict=True)])
            v1.report("writer_positive_and_flush", tick, completed_rows=start+len(rows))
    web.reset_state()
