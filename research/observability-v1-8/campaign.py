"""v1.8 development worker. Sealed panels are a separate invocation.

Model loading is confined to the command entry points. Fixtures use synthetic logits.
A scored forward runs only after the preregistration commit. An incomplete
endpoint is BLOCKED. Oracle restorations do not pass a native gate.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

import analyze
import decide
import gates
import margin
import packet_obs
import probes
import sequences
import trace
from bridge import Bridge
from preregistered import (
    ADAPTER_SHA,
    BRIDGE_DELTA,
    BRIDGE_LAMBDAS,
    BRIDGE_LR,
    BRIDGE_MU,
    BRIDGE_NU,
    BRIDGE_RANK,
    BRIDGE_SEED,
    BRIDGE_STEPS,
    CPU_THREADS,
    DEV_SECONDS,
    FILENAMES,
    GGML_SHA,
    MIN_DENOM,
    MODEL_SHA256,
    QUALIFYING_SITES,
    RANDOM_REDRAWS,
    RANDOM_SEED,
    RESERVE_SECONDS,
    SEAL_SECONDS,
    SOURCE_SHA,
    SPLICE_LAYERS,
    WIRING_ATOL,
    published_ends,
)

HERE = Path(__file__).resolve().parent
LANGUAGE_PATH = HERE.parents[1] / "evidence" / "qualification_v1_2" / "panels.json"


class BudgetStop(RuntimeError):
    pass


class Budget:
    def __init__(self, seconds):
        self.deadline = time.monotonic() + seconds - RESERVE_SECONDS

    def allow(self):
        return time.monotonic() < self.deadline


def digest_file(path):
    hashed = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hashed.update(block)
    return hashed.hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_hash(path, expected, label):
    actual = digest_file(path)
    require(actual == expected, f"{label} hash mismatch")
    return actual


def panel_manifest(directory):
    manifest = json.loads((directory / "panel_sha256.json").read_text(encoding="utf-8"))
    found = {}
    for name in FILENAMES.values():
        found[name] = check_hash(directory / name, manifest[name], name)
    return found


def load_split(directory, split):
    return json.loads((directory / FILENAMES[split]).read_text(encoding="utf-8"))


def dump_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append_jsonl(handle, payload):
    handle.write(json.dumps(payload, allow_nan=False) + "\n")
    handle.flush()


class Head:
    def __init__(self, model):
        self.model = model
        self.cache = {}

    def row(self, token_id):
        token_id = int(token_id)
        if token_id not in self.cache:
            with torch.inference_mode():
                self.cache[token_id] = trace.head_rows(self.model, [token_id])[0]
        return self.cache[token_id]


def keep_for(ctx, ids, tag):
    found = sequences.history_positions(ctx, ids, tag=tag)
    ordered = []
    for name in ("answer", "value", "history_key", "query_key"):
        if found[name] not in ordered:
            ordered.append(found[name])
    locator = {name: ordered.index(found[name]) for name in found}
    return torch.tensor(ordered, dtype=torch.long), locator, found["answer"]


def vector_at(sink, site, local):
    return sink[site][0, local].float()


def one_patch(site, position, vector):
    return {
        site: {
            "positions": torch.tensor([int(position)], dtype=torch.long),
            "values": vector.float().reshape(1, 1, -1),
        }
    }


def answer_row(logits):
    return logits[0, -1]


class Study:
    def __init__(self, base, budget, web):
        self.base = base
        self.budget = budget
        self.head = Head(base)
        self.volume = {"forwards": 0, "prompt_token_positions": 0,
                       "native_forwards": 0, "packet_forwards": 0}
        # Native tracing bypasses web.forward. Every graft forward, including
        # differentiable bridge queries, goes through these hooks.
        web.register_forward_pre_hook(self.check_graft_budget)
        web.register_forward_hook(self.count_graft_forward)

    def check_graft_budget(self, _module, _inputs):
        if not self.budget.allow():
            raise BudgetStop("The packet worker reached its reserve")

    def count_graft_forward(self, _module, inputs, _output):
        self.volume["packet_forwards"] += 1
        self.volume["forwards"] += 1
        self.volume["prompt_token_positions"] += inputs[0].numel()

    def native(self, ids, patch=None, keep=None, full_final=False, full_logits=False):
        if not self.budget.allow():
            raise BudgetStop("The development clock reached its reserve")
        tokens = torch.tensor([list(map(int, ids))], dtype=torch.long)
        with torch.inference_mode():
            logits, sink = trace.forward_native(
                self.base,
                tokens,
                patch=patch,
                keep_positions=keep,
                full_final=full_final,
                logit_index=None if full_logits else -1,
            )
        self.volume["forwards"] += 1
        self.volume["prompt_token_positions"] += len(ids)
        self.volume["native_forwards"] += 1
        return logits, sink


def score_forward(study, ids, true_id, foil_id, candidates, sink_sites=False, full_logits=False, full_final=False, patch=None, keep=None):
    logits, sink = study.native(
        ids, patch=patch, keep=keep, full_final=full_final, full_logits=full_logits,
    )
    row = answer_row(logits)
    scored = decide.score_logits(row, true_id, foil_id, candidates)
    if sink_sites and sink is not None and "final_norm" in sink:
        hidden = vector_at(sink, "final_norm", 0)
        agreed = trace.margin_matches_logits(
            hidden, study.head.row(true_id), study.head.row(foil_id), row, int(true_id), int(foil_id),
        )
        scored["head_agree"] = bool(agreed)
    else:
        scored["head_agree"] = None
    full = logits[0].detach().cpu() if full_logits else None
    return scored, row.detach().cpu(), sink, full


def load_runtime(args):
    source = args.surgery_dir.resolve(strict=True)
    for name, expected in SOURCE_SHA.items():
        check_hash(source / name, expected, name)
    check_hash(args.model, MODEL_SHA256, "GGUF")
    check_hash(args.ggml_lib, GGML_SHA, "ggml")
    check_hash(args.adapter, ADAPTER_SHA, "adapter")
    sys.path.insert(0, str(source))
    from surgery import Surgery, load_local

    base = load_local(args.model.resolve(), ggml_lib=args.ggml_lib.resolve()).eval()
    base.requires_grad_(False)
    web = Surgery(base, packets=64, top_k=4, temperature=5.0)
    saved = torch.load(args.adapter, weights_only=True, map_location="cpu")
    web.splices.load_state_dict(saved["splices"], strict=True)
    require(tuple(saved["initial_packets"].shape) == tuple(web.initial_packets.shape), "Adapter bank shape")
    web.initial_packets.copy_(saved["initial_packets"])
    web.eval().requires_grad_(False)
    ends = tuple(end for _, end in web.blocks)
    require(ends == published_ends(), f"Surgery.blocks {ends} disagrees with the published widths {published_ends()}")
    require(len(web.splices) == len(SPLICE_LAYERS), "Splice count disagrees with the published terminals")
    return base, web


def intact_rate(group_hits):
    return sum(group_hits) / len(group_hits)


def interval(values):
    return analyze.group_mean_interval(values)


def freeze_probes(path, captures):
    """Fit every captured intact site on development only and write the frozen file."""
    sites = sorted({site for pair in captures for label in ("primary", "donor") for site in pair[label]["h"]})
    frozen = {}
    for site in sites:
        rows = []
        bag_margins = []
        for pair in captures:
            v1 = pair["values"][0]
            v2 = pair["values"][1]
            for label, target in (("primary", 1.0), ("donor", -1.0)):
                item = pair[label]
                hidden = item["h"][site]
                rows.append({
                    "group": item["group"],
                    "template": item["template"],
                    "identity": item["true"],
                    "margin": probes.alignment(hidden, item["u1"], item["u2"]),
                    "target": target,
                    "contrast": hidden,
                    "values": (v1, v2),
                })
                bag_margins.append(float((item["u1"] + item["u2"]).double().dot(hidden.double())))
        targets = [r["target"] for r in rows]
        identity = probes.sign_accuracy(1.0, targets, targets)
        bag = probes.sign_accuracy(1.0, bag_margins, targets)
        shuffle_draws = []
        width = int(rows[0]["contrast"].shape[-1])
        for draw in range(RANDOM_REDRAWS):
            perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(RANDOM_SEED + draw))
            shuffled = [targets[int(i)] for i in perm]
            scale = probes.fit_scale([r["margin"] for r in rows], shuffled)
            shuffle_draws.append(probes.sign_accuracy(scale, [r["margin"] for r in rows], shuffled))
        shuffle_mean = sum(shuffle_draws) / len(shuffle_draws)
        random_scores = probes.null_accuracies(width, rows)
        judged = probes.judge_site(rows, identity, max(bag, shuffle_mean), random_scores)
        judged["bag_control"] = bag
        judged["shuffle_mean"] = shuffle_mean
        judged["frozen_scale"] = probes.fit_scale([r["margin"] for r in rows], targets)
        judged["width"] = width
        judged["scales"] = [float(scale) for scale in (judged["scales"] or [])]
        frozen[site] = judged
    dump_json(path, frozen)
    return json.loads(path.read_text(encoding="utf-8"))


def capture_item(study, ctx, tag, candidates):
    ids = sequences.intact_single(ctx, donor=(tag == "donor"))
    true_id = ctx["form"]["single" if tag == "primary" else "single_donor"]["answers"][0]
    foil = ctx["values"][1] if tag == "primary" else ctx["values"][0]
    keep, locator, _answer = keep_for(ctx, ids, "single" if tag == "primary" else "single_donor")
    full = tag == "primary"
    scored, row, sink, full_logits = score_forward(
        study, ids, true_id, foil, candidates,
        sink_sites=True, full_logits=full, full_final=full, keep=keep,
    )
    require(locator["answer"] == 0, "The answer position is not the first captured row")
    hidden = {}
    for site, tensor in sink.items():
        if site.endswith(".full"):
            continue
        hidden[site] = vector_at(sink, site, 0).cpu()
    u1 = study.head.row(ctx["values"][0]).cpu()
    u2 = study.head.row(ctx["values"][1]).cpu()
    return {
        "ids": ids,
        "scored": scored,
        "logits": row,
        "full_saved": full_logits,
        "candidates": list(candidates),
        "sink": sink,
        "keep": keep,
        "h": hidden,
        "u1": u1,
        "u2": u2,
        "true": int(true_id),
        "foil": int(foil),
        "group": ctx["context_id"],
        "template": ctx["template"],
        "values": [int(v) for v in ctx["values"]],
    }


def run_development(args, dest):
    started = time.monotonic()
    budget = Budget(DEV_SECONDS)
    base, web = load_runtime(args)
    study = Study(base, budget, web)
    book = load_split(args.panels, "dev")
    require(book["split"] == "dev" and len(book["contexts"]) == 8, "Development panel shape")
    candidates = book["candidates"]
    predictions = (dest / "predictions.jsonl").open("w", encoding="utf-8", newline="\n")
    causal_handle = (dest / "causal.jsonl").open("w", encoding="utf-8", newline="\n")
    captures = []
    try:
        for ctx in book["contexts"]:
            primary = capture_item(study, ctx, "primary", candidates)
            donor = capture_item(study, ctx, "donor", candidates)
            require(primary["scored"]["head_agree"] and donor["scored"]["head_agree"], "Head margin disagrees with logits")
            captures.append({"primary": primary, "donor": donor, "ctx": ctx, "values": primary["values"]})
            append_jsonl(predictions, {"stage": "intact", "group": ctx["context_id"], "arm": "primary", **slim(primary["scored"])})
            append_jsonl(predictions, {"stage": "intact", "group": ctx["context_id"], "arm": "donor", **slim(donor["scored"])})
        group_hits = [
            0.5 * (int(item["primary"]["scored"]["unrestricted_hit"]) + int(item["donor"]["scored"]["unrestricted_hit"]))
            for item in captures
        ]
        competence = intact_rate(group_hits)
        competence_interval = interval(group_hits)
        if competence + 1e-12 < 0.80:
            decision = gates.campaign_decision(competence, True, [], None)
            decision["intact"] = competence_interval
            return finish(dest, decision, study, started, predictions, causal_handle)
        wiring_flags = []
        for item in captures:
            ctx = item["ctx"]
            reset_ids = sequences.matched_reset(ctx)
            donor_full = item["primary"]["sink"]["final_norm.full"]
            require(donor_full.shape[1] == len(reset_ids) == len(item["primary"]["ids"]), "Wiring length mismatch")
            patch = {
                "final_norm": {
                    "positions": torch.arange(donor_full.shape[1]),
                    "values": donor_full,
                }
            }
            logits, _sink = study.native(reset_ids, patch=patch, full_logits=True)
            flag = trace.wiring_ok(item["primary"]["full_saved"], logits[0].detach().float().cpu())
            wiring_flags.append(bool(flag))
            append_jsonl(predictions, {"stage": "wiring", "group": ctx["context_id"], "ok": bool(flag)})
        if not all(wiring_flags):
            decision = gates.campaign_decision(competence, False, [], None)
            decision["intact"] = competence_interval
            return finish(dest, decision, study, started, predictions, causal_handle)
        probes_path = dest / "probes.json"
        frozen = freeze_probes(probes_path, captures)
        reports, sweep_complete = causal_sweep(study, captures, candidates, predictions, causal_handle)
        packet_status = "not_run"
        crossed_status = "not_run"
        bridge_gate = None
        if sweep_complete and budget.allow():
            packet_status = run_packet(study, web, captures, candidates, frozen, dest, predictions)
        if sweep_complete and budget.allow():
            crossed_status = run_crossed(study, captures, candidates, predictions, dest)
        memory = [r for r in reports if r.get("memory_site")]
        if sweep_complete and memory and budget.allow():
            bridge_gate = run_bridge(study, web, memory[0]["site"], captures, candidates,
                                     dest, predictions, load_split(args.panels, "train"))
        elif not sweep_complete:
            decision = {
                "status": "BLOCKED",
                "failure": "development_budget",
                "intact": competence_interval,
                "sites": reports,
                "bridge": "not_run",
                "packet": packet_status,
                "crossed": crossed_status,
            }
            return finish(dest, decision, study, started, predictions, causal_handle)
        else:
            bridge_gate = "not_run" if not memory else bridge_gate
        decision = gates.campaign_decision(competence, True, reports, None if bridge_gate == "not_run" else bridge_gate)
        decision["intact"] = competence_interval
        decision["packet"] = packet_status
        decision["crossed"] = crossed_status
        decision["probes"] = probe_summary(frozen)
        return finish(dest, decision, study, started, predictions, causal_handle)
    except BudgetStop:
        decision = {"status": "BLOCKED", "failure": "development_budget", "bridge": "not_run"}
        return finish(dest, decision, study, started, predictions, causal_handle)


def slim(scored):
    return {key: value for key, value in scored.items() if key != "candidate_logits"} | {
        "candidate_logits": scored["candidate_logits"],
    }


def probe_summary(frozen):
    counts = {}
    for row in frozen.values():
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def finish(dest, decision, study, started, predictions, causal_handle):
    predictions.close()
    causal_handle.close()
    decision["wall_seconds"] = round(time.monotonic() - started, 3)
    decision["work"] = study.volume
    decision["oracle_is_memory"] = False
    dump_json(dest / "decision.json", decision)
    print(json.dumps({"status": decision["status"], "failure": decision.get("failure")}, allow_nan=False), flush=True)
    return decision


def causal_sweep(study, captures, candidates, predictions, causal_handle):
    reports = []
    try:
        for site in QUALIFYING_SITES:
            rows = [one_site(study, captures, index, site, candidates, predictions) for index in range(len(captures))]
            report = gates.causal_site(rows, site)
            report["matched_difference"] = "identical_to_full_replacement_at_one_position"
            reports.append(report)
            for index, record in enumerate(rows):
                append_jsonl(causal_handle, {"site": site, "group": captures[index]["ctx"]["context_id"], "record": record})
        if study.budget.allow():
            oracle = f"L{published_ends()[-1]}.post_mlp"
            rows = [one_site(study, captures, index, oracle, candidates, predictions) for index in range(len(captures))]
            report = gates.causal_site(rows, oracle)
            reports.append(report)
            for index, record in enumerate(rows):
                append_jsonl(causal_handle, {"site": oracle, "group": captures[index]["ctx"]["context_id"], "record": record})
    except BudgetStop:
        return reports, False
    return reports, True


def one_site(study, captures, index, site, candidates, predictions):
    item = captures[index]
    ctx = item["ctx"]
    reset_ids = sequences.matched_reset(ctx)
    query = ctx["queries"][0]
    require(trace.query_alignment(item["primary"]["ids"], reset_ids, query), "Matched reset is not position-aligned")
    keep, _locator, answer = keep_for(ctx, reset_ids, "single")
    donor_v = vector_at(item["primary"]["sink"], site, 0)
    true_id = item["primary"]["true"]
    foil_id = item["primary"]["foil"]
    reset_scored, reset_row, reset_sink, _full = score_forward(
        study, reset_ids, true_id, foil_id, candidates, keep=keep,
    )
    reset_v = vector_at(reset_sink, site, 0)
    append_jsonl(predictions, {"stage": "reset", "site": site, "group": ctx["context_id"], "arm": "matched", **slim(reset_scored)})

    def patched(arm, vector):
        scored, row, _sink, _full = score_forward(
            study, reset_ids, true_id, foil_id, candidates, patch=one_patch(site, answer, vector), keep=keep,
        )
        append_jsonl(predictions, {"stage": "patch", "site": site, "group": ctx["context_id"], "arm": arm, **slim(scored)})
        return scored, row

    full, _full_row = patched("full", donor_v)
    generator = torch.Generator().manual_seed(RANDOM_SEED + 1000 + index + len(site))
    noise = reset_v + trace.same_norm_random(donor_v - reset_v, generator)
    random_scored, _random_row = patched("random", noise)
    same_scored, same_row = patched("same", reset_v)
    zero_scored, _zero_row = patched("zero", torch.zeros_like(reset_v))
    other = captures[(index + 1) % len(captures)]
    wrong_scored, _wrong_row = patched("wrong", vector_at(other["primary"]["sink"], site, 0))
    same_changed = float((same_row - reset_row).abs().max()) > WIRING_ATOL
    return decide.build_record(
        full["margin"], reset_scored["margin"], item["primary"]["scored"]["margin"],
        full["winner"], item["primary"]["scored"]["winner"],
        random_scored["margin"], random_scored["winner"],
        same_scored["winner"], reset_scored["winner"],
        zero_scored["winner"], wrong_scored["winner"],
        true_id, True, MIN_DENOM, same_logits_changed=same_changed,
    )


def run_packet(study, web, captures, candidates, frozen, dest, predictions):
    handle = (dest / "packet.jsonl").open("w", encoding="utf-8", newline="\n")
    try:
        for item in captures:
            ctx = item["ctx"]
            for arm, tag in (("own", "single"), ("swapped", "single_donor")):
                if not study.budget.allow():
                    return "BLOCKED"
                history = ctx["form"][tag]["histories"][0]
                _logits, bank, wrote = packet_forward(web, history, None, True)
                query = ctx["queries"][0]
                logits, _next, read = packet_forward(web, query, bank, False)
                true_id, foil = item["primary"]["true"], item["primary"]["foil"]
                scored = decide.score_logits(logits[0], true_id, foil, candidates)
                transmission = transmit(read, wrote, frozen, study, ctx["values"][0], ctx["values"][1], 1.0 if tag == "single" else -1.0)
                append_jsonl(handle, {"group": ctx["context_id"], "arm": arm, "prediction": slim(scored), "transmission": transmission})
                append_jsonl(predictions, {"stage": "packet", "group": ctx["context_id"], "arm": arm, **slim(scored)})
            if not study.budget.allow():
                return "BLOCKED"
            zeros = torch.zeros(1, *web.initial_packets.shape)
            logits, _bank, read = packet_forward(web, ctx["queries"][0], zeros, False)
            scored = decide.score_logits(logits[0], item["primary"]["true"], item["primary"]["foil"], candidates)
            append_jsonl(handle, {"group": ctx["context_id"], "arm": "zero", "prediction": slim(scored)})
        return "complete"
    except BudgetStop:
        return "BLOCKED"
    finally:
        handle.close()


def packet_forward(web, ids, bank, writing):
    tokens = torch.tensor([list(map(int, ids))], dtype=torch.long)
    bank_tensor = None if bank is None else bank if bank.ndim == 3 else bank.reshape(1, *bank.shape)
    with torch.inference_mode():
        logits, carried, receipts = packet_obs.observe(web, tokens, bank_tensor, writing)
    return logits, carried, receipts


def transmit(read, wrote, frozen, study, v1, v2, target):
    u1 = study.head.row(v1)
    u2 = study.head.row(v2)
    out = {}
    for site, layer in enumerate(SPLICE_LAYERS, 1):
        name = f"L{layer}.post_mlp"
        probe = frozen.get(name)
        fields = {}
        if wrote and site in wrote:
            fields["writer_input"] = wrote[site]["input"][0]
            fields["value"] = wrote[site]["value"][0]
            fields["deposit_mean"] = wrote[site]["deposit"][0].mean(0)
            fields["commit_mean"] = wrote[site]["commit"][0].mean(0)
        if read and site in read:
            fields["mixture"] = read[site]["mixture"][0]
            fields["projection"] = read[site]["projected"][0]
            fields["residual"] = read[site]["residual"][0]
        judged = {}
        for label, vector in fields.items():
            vector = vector.float()
            if probe is None or probe["status"] != "MEASURABLE" or probe["width"] != int(vector.shape[-1]):
                judged[label] = {"status": "UNMEASURABLE", "information_absent": False}
                continue
            signed = probes.alignment(vector, u1, u2)
            judged[label] = {
                "status": "COMPARED",
                "signed_margin": signed,
                "scaled": probe["frozen_scale"] * signed,
                "sign_matches_target": (probe["frozen_scale"] * signed > 0) == (target > 0),
                "information_absent": False,
            }
        if wrote and site in wrote:
            judged["address"] = {"status": "WIDTH_MISMATCH", "information_absent": False, "width": int(wrote[site]["address"].shape[-1])}
        out[name] = judged
    return out


def run_crossed(study, captures, candidates, predictions, dest):
    rows = []
    try:
        for item in captures:
            ctx = item["ctx"]
            margins = {}
            hits = []
            for form in ("A", "C"):
                for query_index in (0, 1):
                    if not study.budget.allow():
                        raise BudgetStop("Crossed intact stopped for the reserve")
                    ids = sequences.crossed(ctx, form, query_index)
                    true_id = sequences.queried_answer(ctx, form, query_index)
                    foil = ctx["values"][0] if true_id == ctx["values"][1] else ctx["values"][1]
                    scored, _row, _sink, _full = score_forward(study, ids, true_id, foil, candidates)
                    if int(true_id) == int(ctx["values"][0]):
                        fixed_margin = scored["margin"]
                    else:
                        fixed_margin = -scored["margin"]
                    margins[form, query_index] = fixed_margin
                    hits.append(int(scored["unrestricted_hit"]))
                    append_jsonl(predictions, {"stage": "crossed_intact", "group": ctx["context_id"], "form": form, "query": query_index, **slim(scored)})
            value = margin.crossed_d(margins["A", 0], margins["C", 0], margins["A", 1], margins["C", 1])
            rows.append({"group": ctx["context_id"], "D": value, "accuracy": sum(hits) / len(hits)})
    except BudgetStop:
        dump_json(dest / "crossed.json", {"status": "BLOCKED", "rows": rows})
        return "BLOCKED"
    accuracies = [r["accuracy"] for r in rows]
    payload = {
        "status": "complete",
        "accuracy": interval(accuracies) if accuracies else None,
        "D": interval([r["D"] for r in rows]) if rows else None,
        "rows": rows,
        "competent": bool(accuracies) and intact_rate(accuracies) + 1e-12 >= 0.80,
    }
    dump_json(dest / "crossed.json", payload)
    return payload["status"]


def training_examples(study, book):
    """Only cache the next-token teacher logits from the registered training split."""
    require(book["split"] == "train", "Bridge optimizer requires the training split")
    examples = []
    for ctx in book["contexts"]:
        true_id, foil = ctx["values"][:2]
        ids = sequences.intact_single(ctx)
        logits, _ = study.native(ids)
        examples.append({"ctx": ctx, "primary": {"true": true_id, "foil": foil,
                                                 "logits": answer_row(logits).detach()}})
    return examples


def run_bridge(study, web, site, captures, candidates, dest, predictions, train_book):
    layer = int(site.split(".")[0][1:])
    splice_index = SPLICE_LAYERS.index(layer)
    corpus = json.loads(LANGUAGE_PATH.read_text(encoding="utf-8"))["language"]
    language, train_language = corpus[:4], corpus[4:8]
    require(len(language) == len(train_language) == 4, "Missing development or training language prompts")
    require(set(candidates).isdisjoint(train_book["candidates"]), "Bridge training and development overlap")
    examples = training_examples(study, train_book)
    arms = {}
    modules = {}
    for arm in ("original", "read", "writer", "joint"):
        best = None
        best_module = None
        lambdas = (0.0,) if arm == "original" else BRIDGE_LAMBDAS
        for lam in lambdas:
            module, losses = fit_arm(study, web, arm, splice_index, examples,
                                     train_language, train_book["candidates"], lam)
            # Rank the *fitted* candidates on the same development objective,
            # including the original arm. Candidate-specific training weights
            # cannot make one validation loss artificially cheaper.
            with torch.no_grad():
                validation = bridge_objective(study, web, module, arm, splice_index, captures,
                                              language, candidates, BRIDGE_LAMBDAS[0])
            record = {"arm": arm, "lambda": lam, "losses": losses, "final": float(validation)}
            if best is None or record["final"] < best["final"]:
                best = record
                best_module = module
        arms[arm] = best
        modules[arm] = best_module
        if best_module is not None:
            torch.save({"arm": arm, "site": site, "lambda": best["lambda"], "state": best_module.state_dict()}, dest / f"bridge_{arm}.pt")
    chosen = min(arms, key=lambda name: arms[name]["final"])
    gate, detail = score_bridge(
        study, web, chosen, modules[chosen], splice_index, arms[chosen], captures, language, candidates, predictions,
    )
    dump_json(dest / "bridge.json", {"arms": {k: {kk: vv for kk, vv in v.items() if kk != "state"} for k, v in arms.items()}, "selected_arm": chosen, "gate": gate, "detail": detail})
    return gate


def fit_arm(study, web, arm, splice_index, examples, language, candidates, lam):
    torch.manual_seed(BRIDGE_SEED)
    hidden = int(web.initial_packets.shape[-1])
    module = None if arm == "original" else Bridge(hidden, hidden, hidden, BRIDGE_RANK)
    losses = []
    steps = 1 if arm == "original" else BRIDGE_STEPS
    # The original arm has no parameters. It is evaluated for the recorded step count
    # without an optimizer. Four identical evaluations would repeat the same forward.
    if arm == "original":
        value = bridge_objective(study, web, None, arm, splice_index, examples, language, candidates, lam)
        return None, [float(value)] * BRIDGE_STEPS
    opt = torch.optim.Adam(module.parameters(), lr=BRIDGE_LR)
    for _ in range(steps):
        if not study.budget.allow():
            raise BudgetStop("Bridge training reached the reserve")
        opt.zero_grad(set_to_none=True)
        value = bridge_objective(study, web, module, arm, splice_index, examples, language, candidates, lam)
        value.backward()
        opt.step()
        losses.append(float(value.detach()))
    return module, losses


def bridge_objective(study, web, module, arm, splice_index, examples, language, candidates, lam):
    language_excess = language_term(study, web, module, arm, splice_index, language)
    total = None
    for item in examples:
        logits = bridge_forward(web, module, arm, splice_index, item, "single")
        donor_logits = bridge_forward(web, module, arm, splice_index, item, "single_donor")
        log_packet = torch.log_softmax(logits.float().reshape(-1), dim=0)
        teacher = torch.log_softmax(item["primary"]["logits"].float().reshape(-1), dim=0).detach()
        true_id = item["primary"]["true"]
        foil_id = item["primary"]["foil"]
        flat = logits.reshape(-1)
        margin_correct = flat[true_id] - flat[foil_id]
        donor = donor_logits.reshape(-1)
        margin_swapped = donor[true_id] - donor[foil_id]
        part = decide_objective(
            log_packet, true_id, teacher, margin_correct, margin_swapped, language_excess, lam,
        )
        total = part if total is None else total + part
    return total / len(examples)


def decide_objective(log_packet, target, teacher, margin_correct, margin_swapped, language_excess, lam):
    from bridge import objective

    return objective(
        log_packet, int(target), teacher, margin_correct, margin_swapped,
        language_excess, lam, BRIDGE_MU, BRIDGE_NU, BRIDGE_DELTA,
    )


def language_term(study, web, module, arm, splice_index, language):
    excesses = []
    for row in language:
        intact_ids = row["tokens"][:-1]
        target = row["tokens"][-1]
        with torch.inference_mode():
            teacher, _sink = study.native(intact_ids)
        teacher_nll = decide.nll(answer_row(teacher), target)
        student = language_student(study, web, module, arm, splice_index, row)
        student_nll = torch.logsumexp(student.float().reshape(-1), dim=0) - student.float().reshape(-1)[int(target)]
        excesses.append(student_nll - teacher_nll)
    return torch.stack(excesses).mean()


def language_student(study, web, module, arm, splice_index, row):
    ids = row["tokens"][:-1]
    if arm == "original" or module is None:
        logits, _bank, _read = packet_forward(web, ids, None, False)
        return logits[0]
    with torch.inference_mode():
        _logits, bank, wrote = packet_obs.observe(web, torch.tensor([list(map(int, ids))], dtype=torch.long), None, True)
    summary = wrote[splice_index + 1]["input"][:1].clone() if arm in ("writer", "joint") else None
    return query_with_bridge(web, module, arm, splice_index, ids, bank.clone(), summary)


def query_with_bridge(web, module, arm, splice_index, ids, bank, summary):
    """Query forward. A writer addition is already in `bank`. Read arms add at the splice output."""
    tokens = torch.tensor([list(map(int, ids))], dtype=torch.long)
    if bank is None:
        bank = web.initial_packets.detach().reshape(1, *web.initial_packets.shape)
    if arm in ("writer", "joint") and module is not None and summary is not None:
        delta = module(bank.mean(dim=1).float(), summary.float())
        bank = bank.float() + delta[:, None, :]
    use_read = arm in ("read", "joint") and module is not None
    original = web.splices[splice_index].forward

    def wrapped(hidden, prior):
        produced, packets, attention = original(hidden, prior)
        if not use_read:
            return produced, packets, attention
        query = produced[:, -1].detach()
        addition = module(packets[:, -1].mean(dim=1), query)
        updated = produced.clone()
        updated[:, -1] = updated[:, -1] + addition.to(dtype=updated.dtype)
        return updated, packets, attention

    web.splices[splice_index].forward = wrapped
    saved = web.packet_state
    try:
        web.packet_state = bank
        with packet_obs.last_position(web.base):
            logits = web(tokens)
        return logits[:, 0]
    finally:
        web.splices[splice_index].forward = original
        web.packet_state = saved


def bridge_forward(web, module, arm, splice_index, item, form):
    ctx = item["ctx"]
    history = ctx["form"][form]["histories"][0]
    with torch.inference_mode():
        _logits, bank, wrote = packet_obs.observe(
            web, torch.tensor([history], dtype=torch.long), None, True,
        )
    summary = None
    if arm in ("writer", "joint") and module is not None:
        summary = wrote[splice_index + 1]["input"][:1].clone()
    return query_with_bridge(web, module, arm, splice_index, ctx["queries"][0], bank.clone(), summary)


def score_bridge(study, web, arm, module, splice_index, chosen, examples, language, candidates, predictions):
    if module is not None:
        module.eval()
    hits_r, hits_u, margins, swapped_hits, zero_hits = [], [], [], [], []
    for item in examples:
        ctx = item["ctx"]
        own = bridge_eval_arm(web, module, arm, splice_index, item, "own", candidates)
        swapped = bridge_eval_arm(web, module, arm, splice_index, item, "swapped", candidates)
        zero = bridge_eval_arm(web, module, arm, splice_index, item, "zero", candidates)
        hits_u.append(int(own["unrestricted_hit"]))
        hits_r.append(int(own["restricted_hit"]))
        margins.append(own["margin"])
        swapped_hits.append(int(own["unrestricted_hit"]) - int(swapped["unrestricted_hit"]))
        zero_hits.append(int(own["unrestricted_hit"]) - int(zero["unrestricted_hit"]))
        for bank_name, result in (("own", own), ("swapped", swapped), ("zero", zero)):
            append_jsonl(predictions, {"stage": "bridge", "arm": arm, "bank": bank_name,
                                      "group": ctx["context_id"], **slim(result)})
    margin_ci = interval(margins)
    swapped_ci = interval(swapped_hits)
    zero_ci = interval(zero_hits)
    status, reason = gates.native_memory_gate(
        intact_rate(hits_r), intact_rate(hits_u), 1.0,
        margin_ci["ci95"][0], swapped_ci["ci95"][0], zero_ci["ci95"][0],
    )
    with torch.inference_mode():
        excess = float(language_term(study, web, module, arm, splice_index, language))
    language_status = gates.language_gate(excess)
    gate, reason = gates.with_language(status, reason, language_status)
    return gate, {
        "reason": reason,
        "language": language_status,
        "language_excess": excess,
        "restricted": intact_rate(hits_r),
        "unrestricted": intact_rate(hits_u),
        "margin": margin_ci,
        "lambda": chosen["lambda"],
    }


def bridge_eval_arm(web, module, arm, splice_index, item, which, candidates):
    """Evaluation is detached. Teacher activations are not inputs."""
    ctx = item["ctx"]
    summary = None
    if which == "zero":
        bank = torch.zeros(1, *web.initial_packets.shape)
        ids = ctx["queries"][0]
        true_id, foil = item["primary"]["true"], item["primary"]["foil"]
    else:
        tag = "single" if which == "own" else "single_donor"
        history = ctx["form"][tag]["histories"][0]
        with torch.inference_mode():
            _logits, bank, wrote = packet_obs.observe(web, torch.tensor([history], dtype=torch.long), None, True)
        if module is not None and arm in ("writer", "joint"):
            summary = wrote[splice_index + 1]["input"][:1]
        ids = ctx["queries"][0]
        true_id, foil = item["primary"]["true"], item["primary"]["foil"]
    with torch.inference_mode():
        if module is None or arm == "original":
            logits, _carried, _read = packet_obs.observe(web, torch.tensor([ids], dtype=torch.long), bank, False)
            row = logits[0]
        else:
            row = query_with_bridge(web, module, arm, splice_index, ids, bank, summary)
    return decide.score_logits(row, true_id, foil, candidates)


def run_seal(args, decision):
    """Score A and B only after development wrote SEAL. Delay stops when the clock runs out."""
    started = time.monotonic()
    info = json.loads((args.decision.parent / "bridge.json").read_text(encoding="utf-8"))
    arm = info["selected_arm"]
    budget = Budget(SEAL_SECONDS)
    base, web = load_runtime(args)
    study = Study(base, budget, web)
    module = None
    splice_index = None
    if arm != "original":
        blob = torch.load(args.decision.parent / f"bridge_{arm}.pt", weights_only=True, map_location="cpu")
        hidden = int(web.initial_packets.shape[-1])
        module = Bridge(hidden, hidden, hidden, BRIDGE_RANK)
        module.load_state_dict(blob["state"])
        module.eval()
        splice_index = SPLICE_LAYERS.index(int(blob["site"].split(".")[0][1:]))
    language = json.loads(LANGUAGE_PATH.read_text(encoding="utf-8"))["language"][8:16]
    require(len(language) == 8, "The sealed language slice is not eight passages")
    predictions = (args.dest / "predictions.jsonl").open("w", encoding="utf-8", newline="\n")
    panels = {}
    try:
        for split in ("A", "B"):
            book = load_split(args.panels, split)
            panels[split] = seal_panel(study, web, module, arm, splice_index, book, language, predictions)
            if panels[split]["gate"] != "PASS":
                payload = {"status": "HOLD", "failure": "sealed_single_fact", "panels": panels, "parent": decision["status"]}
                dump_json(args.dest / "decision.json", payload)
                print(json.dumps(payload["status"]), flush=True)
                return
        # The historical protocol has no sealed crossed packet gate. Passing
        # both single-fact panels cannot license delay or retention scoring.
        panels["crossed"] = "BLOCKED"
        panels["delay"] = "BLOCKED"
        payload = {"status": "HOLD", "failure": "sealed_crossed_not_qualified",
                   "panels": panels, "oracle_is_memory": False}
        dump_json(args.dest / "decision.json", payload)
    except BudgetStop:
        dump_json(args.dest / "decision.json", {"status": "BLOCKED", "failure": "seal_budget", "panels": panels})
    finally:
        predictions.close()
        payload_time = {"wall_seconds": round(time.monotonic() - started, 3), "work": study.volume}
        dump_json(args.dest / "resources.json", payload_time)


def seal_panel(study, web, module, arm, splice_index, book, language, predictions):
    candidates = book["candidates"]
    restricted, unrestricted, margins, swapped, zero = [], [], [], [], []
    intact_hits = []
    for ctx in book["contexts"]:
        if not study.budget.allow():
            raise BudgetStop("Sealed panel reached the reserve")
        item = {
            "ctx": ctx,
            "values": [int(v) for v in ctx["values"]],
            "primary": {"true": int(ctx["values"][0]), "foil": int(ctx["values"][1])},
        }
        intact_ids = sequences.intact_single(ctx, donor=False)
        intact, _row, _sink, _full = score_forward(
            study, intact_ids, ctx["values"][0], ctx["values"][1], candidates,
        )
        intact_hits.append(int(intact["unrestricted_hit"]))
        own = bridge_eval_arm(web, module, arm, splice_index, item, "own", candidates)
        other = bridge_eval_arm(web, module, arm, splice_index, item, "swapped", candidates)
        absent = bridge_eval_arm(web, module, arm, splice_index, item, "zero", candidates)
        restricted.append(int(own["restricted_hit"]))
        unrestricted.append(int(own["unrestricted_hit"]))
        margins.append(own["margin"])
        swapped.append(int(own["unrestricted_hit"]) - int(other["unrestricted_hit"]))
        zero.append(int(own["unrestricted_hit"]) - int(absent["unrestricted_hit"]))
        for bank_name, result in (("own", own), ("swapped", other), ("zero", absent)):
            append_jsonl(predictions, {"stage": "seal", "split": book["split"], "bank": bank_name,
                                      "group": ctx["context_id"], **slim(result)})
    intact_rate_value = intact_rate(intact_hits)
    margin_ci = interval(margins)
    status, reason = gates.native_memory_gate(
        intact_rate(restricted), intact_rate(unrestricted), intact_rate_value,
        margin_ci["ci95"][0], interval(swapped)["ci95"][0], interval(zero)["ci95"][0],
    )
    with torch.inference_mode():
        excess = float(language_term(study, web, module, arm, splice_index if splice_index is not None else 0, language))
    language_status = gates.language_gate(excess)
    gate, reason = gates.with_language(status, reason, language_status)
    return {
        "gate": gate,
        "reason": reason,
        "language": language_status,
        "language_excess": excess,
        "intact": intact_rate_value,
        "restricted": intact_rate(restricted),
        "unrestricted": intact_rate(unrestricted),
        "group_unrestricted": unrestricted,
        "margin": margin_ci,
    }


def seal_delays(study, web, module, arm, splice_index, panel_dir, predictions, immediate):
    """Delays 2, 8 and 32, then the competing-fact variant. Unstarted endpoints stay blocked."""
    report = {}
    for split in ("A", "B"):
        book = load_split(panel_dir, split)
        for delay in (2, 8, 32):
            for competing in (False, True):
                label = f"{split}/delay_{delay}" + ("_competing" if competing else "")
                if not study.budget.allow():
                    report[label] = "BLOCKED"
                    continue
                hits = []
                try:
                    for ctx in book["contexts"]:
                        if not study.budget.allow():
                            raise BudgetStop("Delay endpoint reached the reserve")
                        bank = write_delay(web, module, arm, splice_index, ctx, delay, competing)
                        scored = read_bank(
                            web, module, arm, splice_index, ctx["queries"][0], bank,
                            ctx["values"][0], ctx["values"][1], book["candidates"],
                        )
                        hits.append(int(scored["unrestricted_hit"]))
                        append_jsonl(predictions, {"stage": "delay", "label": label, "group": ctx["context_id"], **slim(scored)})
                except BudgetStop:
                    report[label] = "BLOCKED"
                    return report
                report[label] = {
                    "unrestricted": intact_rate(hits),
                    "retention": gates.retention_gate(intact_rate(hits), immediate[split]),
                }
    return report


def write_delay(web, module, arm, splice_index, ctx, delay, competing):
    bank = None
    with torch.inference_mode():
        _logits, bank, wrote = packet_obs.observe(
            web, torch.tensor([ctx["form"]["single"]["histories"][0]], dtype=torch.long), None, True,
        )
    if module is not None and arm in ("writer", "joint"):
        bank = apply_writer(module, bank, wrote[splice_index + 1]["input"][:1])
    chunks = list(ctx["unrelated"][:delay])
    if competing:
        chunks[-1] = ctx["competing"][str(delay)]
    for chunk in chunks:
        with torch.inference_mode():
            _logits, bank, wrote = packet_obs.observe(web, torch.tensor([chunk], dtype=torch.long), bank, True)
        if module is not None and arm in ("writer", "joint"):
            bank = apply_writer(module, bank, wrote[splice_index + 1]["input"][:1])
    return bank


def apply_writer(module, bank, summary):
    with torch.inference_mode():
        delta = module(bank.mean(dim=1).float(), summary.float())
        return bank.float() + delta[:, None, :]


def read_bank(web, module, arm, splice_index, ids, bank, true_id, foil_id, candidates):
    with torch.inference_mode():
        if module is None or arm == "original":
            logits, _carried, _read = packet_obs.observe(web, torch.tensor([list(map(int, ids))], dtype=torch.long), bank, False)
            row = logits[0]
        else:
            row = query_with_bridge(web, module, "read" if arm == "read" else arm, splice_index, ids, bank, None)
    return decide.score_logits(row, true_id, foil_id, candidates)


def git_receipt():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE.parents[1], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE.parents[1], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"rev": None, "dirty": None}
    return {"rev": rev, "dirty": bool(dirty)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check", "development", "seal"), required=True)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--surgery-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ggml-lib", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    try:
        torch.set_num_threads(CPU_THREADS)
    except RuntimeError:
        pass
    manifest = panel_manifest(args.panels)
    if args.stage == "check":
        _base, web = load_runtime(args)
        print(json.dumps({"status": "check", "blocks": list(published_ends()), "splices": len(web.splices), "panels": manifest, "git": git_receipt()}, allow_nan=False))
        return 0
    require(args.dest is not None, "A destination is required")
    args.dest.mkdir(parents=False, exist_ok=False)
    dump_json(args.dest / "panel_hashes.json", manifest)
    if args.stage == "seal":
        require(args.decision is not None and args.decision.is_file(), "Seal requires the development decision")
        decision = json.loads(args.decision.read_text(encoding="utf-8"))
        require(decision.get("status") == "SEAL", "Development did not license sealed panels")
        try:
            run_seal(args, decision)
        except Exception:
            traceback.print_exc()
            dump_json(args.dest / "decision.json", {"status": "BLOCKED", "failure": "apparatus_exception"})
            return 1
        return 0
    try:
        run_development(args, args.dest)
    except Exception:
        traceback.print_exc()
        dump_json(args.dest / "decision.json", {"status": "BLOCKED", "failure": "apparatus_exception", "bridge": "not_run"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
