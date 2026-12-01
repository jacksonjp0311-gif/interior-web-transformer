"""Frozen first-writer measurement. The sole model-facing entry point requires local assets."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter
import traceback


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "qualification_v1_2" / "writer.py"
V12_SHA_LF = "031f08fab3cb87fadf26b56270660ee903e139cec3ca9da85814bfb4db1d8432"
if hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != V12_SHA_LF:
    raise ValueError("Frozen v1.2 writer digest mismatch")
spec = importlib.util.spec_from_file_location("first_writer_frozen_v12", SOURCE)
v12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v12)
v11, v1, torch, require = v12.v11, v12.v1, v12.torch, v12.require
DOMAINS = {("A", "familiar"): 0, ("B", "familiar"): 0,
           ("A", "unseen"): 16384, ("B", "unseen"): 16416}
STAGES = ("input", "value", "address", "mask", "weights", "routed", "deposit",
          "bank1", "commit", "unit_value", "pooled_direction")


def first_write(address, value, temperature, top_k):
    """Reconstruct the original hard write at the final prefix and retain its intermediates."""
    top, indices = (address / temperature).topk(top_k, dim=-1)
    mass = top.softmax(dim=-1)
    weights = torch.zeros_like(address).scatter(-1, indices, mass)
    mask = torch.zeros_like(address).scatter(-1, indices, 1.0)
    routed = weights.unsqueeze(-1) * value.unsqueeze(1)
    norms = routed.norm(dim=-1)
    divisors = norms.clamp_min(1.0)
    deposit = routed / divisors.unsqueeze(-1)
    pooled = deposit.sum(dim=1)
    value_norm = value.norm(dim=-1)
    pooled_norm = pooled.norm(dim=-1)
    require(torch.isfinite(address).all() and torch.isfinite(value).all()
            and torch.isfinite(deposit).all(), "Nonfinite writer feature")
    require((value_norm > 0).all() and (pooled_norm > 0).all(), "Undefined value direction")
    require(torch.equal(mask.bool(), weights > 0) and torch.equal(mask.bool(), deposit.norm(dim=-1) > 0)
            and torch.allclose(weights.sum(-1), torch.ones_like(value_norm))
            and (deposit.norm(dim=-1) <= 1.000002).all(), "Invalid top-k support, mass or cap")
    unit_value = value / value_norm[:, None]
    unit_pool = pooled / pooled_norm[:, None]
    obs = dict(address=address, value=value, mask=mask, weights=weights, routed=routed.flatten(1),
               deposit=deposit.flatten(1), unit_value=unit_value, pooled_direction=unit_pool)
    # Scalars per selected slot are ordered by decreasing address score as returned by topk.
    selected_divisors = divisors.gather(1, indices)
    selected_norms = norms.gather(1, indices)
    inspect = dict(address_scores=address, selected_ids=indices, selected_weights=mass,
                   selected_pre_cap_norms=selected_norms, selected_cap_divisors=selected_divisors,
                   saturated_slots=(selected_norms > 1.0).sum(-1), value_norm=value_norm, pooled_norm=pooled_norm,
                   direction_cosine=(unit_value.double() * unit_pool.double()).sum(-1)
                   / (unit_value.double().norm(dim=-1) * unit_pool.double().norm(dim=-1)),
                   direction_max_abs=(unit_value - unit_pool).abs().amax(-1))
    return obs, inspect


def observe_history(web, tokens):
    require(len(web.splices) == 5, "Unexpected splice count")
    first, final = web.splices[0], web.splices[-1]
    observed, details, handles = {}, {}, []

    def address_hook(_, args, output):
        require("input" not in observed, "Repeated first writer projected input")
        observed["input"] = args[0][:, -1].detach().clone()
        observed["address"] = output[:, -1].detach().clone()

    def value_hook(_, args, output):
        require(torch.equal(args[0][:, -1], observed["input"]), "Address/value inputs differ")
        observed["value"] = output[:, -1].detach().clone()

    def first_hook(splice, args, output):
        hidden, prior = args
        _, bank, _ = output
        length = torch.arange(1, hidden.shape[1] + 1, device=hidden.device)[None, :, None]
        require(torch.equal((hidden.float().cumsum(1) / length)[:, -1], observed["input"]),
                "Writer input differs from causal prefix mean")
        features, columns = first_write(observed["address"], observed["value"], splice.temperature, splice.top_k)
        observed.update(features)
        details.update(columns)
        actual = bank[:, -1].detach()
        expected = 0.9 * prior[:, -1] + 0.1 * observed["deposit"].reshape_as(actual)
        require(torch.isfinite(actual).all() and torch.allclose(actual, expected, rtol=1e-6, atol=1e-7),
                "First writer recurrence mismatch")
        details["recurrence_max_abs"] = (actual - expected).abs().flatten(1).amax(1)
        observed["bank1"] = actual.flatten(1).clone()

    def final_hook(_, args, output):
        require("commit" not in observed, "Repeated fifth splice")
        observed["commit"] = output[1][:, -1].detach().flatten(1).clone()

    try:
        handles.append(first.write["address"].register_forward_hook(address_hook))
        handles.append(first.write["value"].register_forward_hook(value_hook))
        handles.append(first.register_forward_hook(first_hook))
        handles.append(final.register_forward_hook(final_hook))
        web.reset_state()
        web(tokens)
    finally:
        for handle in handles:
            handle.remove()
    require(set(observed) == set(STAGES) and torch.isfinite(observed["commit"]).all()
            and torch.equal(observed["commit"], web.packet_state.flatten(1)), "Committed bank identity mismatch")
    columns = {key: val.cpu().tolist() for key, val in details.items()}
    rows = [{key: values[i] for key, values in columns.items()} for i in range(len(tokens))]
    return observed, rows


class Choices(v11.Choices):
    def __init__(self, rows):
        self.rows = rows
        self.groups = defaultdict(list)
        offsets, pairs = [], []
        for i, row in enumerate(rows):
            twin = rows[i ^ 1]
            key = row["replicate"], row["domain"]
            require(row["lane"] == i % 2 and row["donor_trial_id"] == twin["trial_id"]
                    and key == (twin["replicate"], twin["domain"]) and row["context_id"] == twin["context_id"]
                    and row["cue_id"] != twin["cue_id"], "Invalid paired control")
            self.groups[key].append(i)
            offsets.append(DOMAINS[key])
            a = i - i % 2
            pairs.append([rows[a]["cue_id"], rows[a+1]["cue_id"]])
        starts = torch.tensor(offsets)[:, None]
        self.candidates = starts + torch.arange(32)
        self.pair_indices = torch.tensor(pairs) - starts
        require(((self.pair_indices >= 0) & (self.pair_indices < 32)).all(), "Cue outside candidate domain")


def reference_readers(web, references, panel_digest):
    groups = defaultdict(lambda: defaultdict(list))
    for row in references:
        groups[row["replicate"], row["domain"]][row["ref_id"]].append(row)
    require(set(groups) == set(DOMAINS), "Reference group coverage")
    readers, receipts, checks = {}, [], []
    for group, contexts in sorted(groups.items()):
        tick = perf_counter()
        matrices, ids = [], []
        for ref_id, rows in sorted(contexts.items()):
            rows = sorted(rows, key=lambda row: row["cue_id"])
            start = DOMAINS[group]
            require([r["cue_id"] for r in rows] == list(range(start, start+32))
                    and all(r["role"] == rows[0]["role"] for r in rows), "Reference ordering")
            obs, diagnostics = observe_history(web, torch.tensor([r["history"] for r in rows]))
            matrices.append(obs)
            ids.append((ref_id, rows[0]["role"]))
            checks.append(dict(replicate=group[0], domain=group[1], ref_id=ref_id,
                               max_recurrence_error=max(r["recurrence_max_abs"] for r in diagnostics),
                               max_direction_error=max(r["direction_max_abs"] for r in diagnostics),
                               min_value_norm=min(r["value_norm"] for r in diagnostics),
                               min_pooled_norm=min(r["pooled_norm"] for r in diagnostics)))
        require([role for _, role in ids] == ["prototype","prototype","calibration"], "Reference roles")
        for stage in STAGES:
            raw = [m.pop(stage) for m in matrices]
            reader, receipt = v11.reference_reader(*raw)
            readers[group, stage] = reader
            hashes = [dict(ref_id=k, role=role, feature_sha256=v11.tensor_digest(x))
                      for (k,role),x in zip(ids,raw,strict=True)]
            receipts.append(dict(replicate=group[0], domain=group[1], stage=stage, feature_width=raw[0].shape[1],
                                 references=hashes, **receipt))
        v1.report("writer_reference_group", tick, replicate=group[0], domain=group[1], streams=96)
    web.reset_state()
    return readers, dict(panel_sha256=panel_digest, frozen_v12_writer_sha256_lf=V12_SHA_LF,
                         reference_streams=len(references), scale_floor=v11.SCALE_FLOOR, readers=receipts,
                         checks=checks, committed_equals_fifth_bank=True)


def score_stages(features, readers, choices):
    rows = [{} for _ in choices.rows]
    for stage in STAGES:
        x = features[stage]
        records = v12.paired_records(*v12.calibrated_scores(x, stage, readers, choices), choices)
        distances = (x[::2] - x[1::2]).norm(dim=1).repeat_interleave(2).tolist()
        for result, record, distance in zip(rows,records,distances,strict=True):
            result[stage] = dict(D=distance, **record)
    return rows


def run_keyed(web, panel, digest, dest):
    tick = perf_counter()
    readers, receipt = reference_readers(web, panel["references"], digest)
    v12.dump_exclusive(dest/"calibration.json", receipt)
    v1.report("writer_calibration_sealed", tick, readers=len(readers), reference_streams=len(panel["references"]))
    with (dest/"writer_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as sink:
        for start in range(0,len(panel["keyed"]),32):
            tick = perf_counter()
            rows = panel["keyed"][start:start+32]
            choices = Choices(rows)
            features, checks = observe_history(web, torch.tensor([row["history"] for row in rows]))
            stages = score_stages(features, readers, choices)
            v12.flush_rows(sink, [dict(row,stages=s,checks=c) for row,s,c in zip(rows,stages,checks,strict=True)])
            v1.report("writer_and_flush", tick, completed_rows=start+len(rows), committed_bank_exact=True,
                      recurrence_max_abs=max(c["recurrence_max_abs"] for c in checks))
    web.reset_state()


def run_positive(web, ridge, positive, dest):
    with (dest/"positive_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as sink:
        for start in range(0,len(positive),32):
            tick = perf_counter()
            rows = positive[start:start+32]
            choices = Choices(rows)
            require(all(row["domain"] == "familiar" for row in rows), "Invalid copy-grammar domain")
            web.reset_state()
            bank = v1.capture(web, torch.tensor([r["history"] for r in rows]))
            raw = v12.old_ridge_scores(torch.cat((bank, torch.zeros_like(bank[:1]))), ridge)
            scores = v12.paired_records(raw[:-1], raw[-1:].expand(len(rows),-1), choices)
            v12.flush_rows(sink, [dict(r,scores=s) for r,s in zip(rows,scores,strict=True)])
            v1.report("positive_and_flush", tick, completed_rows=start+len(rows))
    web.reset_state()


@torch.inference_mode()
def run(args):
    blob = args.panels.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    require(digest == (HERE/"panels.sha256").read_text().strip(), "Panel digest mismatch")
    panel = json.loads(blob)
    require(tuple(len(panel[k]) for k in ("keyed","references","positive")) == (128,384,64), "Panel size")
    files = ("calibration.json","writer_predictions.jsonl","positive_predictions.jsonl","execution.json")
    require(not any((args.outdir/name).exists() for name in files), "Fresh destination required")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tick = perf_counter()
    _, web, ridge = v1.load_frozen(args)
    v1.report("frozen_assets_verified", tick, panel_sha256=digest)
    status = {}
    for name, func, inputs in (("writer",run_keyed,(web,panel,digest,args.outdir)),
                               ("positive",run_positive,(web,ridge,panel["positive"],args.outdir))):
        try:
            func(*inputs)
            status[name] = "complete"
        except Exception as error:
            status[name] = type(error).__name__
            traceback.print_exc()
        finally:
            web.reset_state()
    v12.dump_exclusive(args.outdir/"execution.json", dict(panel_sha256=digest,suites=status))
    require(all(s == "complete" for s in status.values()), "Incomplete first-writer diagnostic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("surgery-dir","model","ggml-lib","adapter","decoder","panels","outdir"):
        parser.add_argument("--"+arg, type=Path, required=True)
    run(parser.parse_args())
