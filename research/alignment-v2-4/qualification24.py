"""One sealed pass over five frozen writer/read interfaces, both seeds and both panels."""
import gzip
from itertools import combinations
import json
from pathlib import Path
import time

import torch

import paths24
import qualification21 as score
from qualification23 import CONDITIONS
from deploy20 import _pack_replay, _unpack_replay

ARMS = ("A", "B_direct", "C_direct", "B_gate", "C_gate")
LABELS = {f"{arm}.{seed}" for arm in ARMS for seed in score.SEEDS}
STATE_BYTES = 523280


def trace_histories(model, groups, facts, delay, interference, view):
    """Keep offline STORE witnesses separate from the state passed to the reader."""
    inputs = []

    def observe(tokens, *, storage):
        feat = view(tokens, storage=storage)
        inputs.append((tokens, feat.key))
        return feat

    state, steps, diagnostics = score.trace_histories(model, groups, facts, delay, interference, observe)
    for step, (tokens, raw_key) in zip(steps, inputs, strict=True):
        step.update(tokens=tokens, input_key=raw_key)
    return state, steps, diagnostics


def disabled_scores(rt, features, groups, q, disabled):
    keys = [(tuple(g["questions"][q]), tuple(g["candidates"]), tuple(g["values"][:2])) for g in groups]
    missing = [j for j, key in enumerate(keys) if key not in disabled]
    if missing:
        logits = rt.head(features.context[missing])
        for i, j in enumerate(missing):
            g = groups[j]
            disabled[keys[j]] = {y: score.native_score(logits[i], g["candidates"], y) for y in g["values"][:2]}
    return [disabled[key] for key in keys]


def score_model(rt, model, groups, facts, delay, noise, view, disabled, deadline, diagnose):
    for start in range(0, len(groups), 8):
        score.check_time(deadline)
        part = groups[start:start+8]
        state, steps, diag = trace_histories(model, part, facts, delay, noise, view)
        size = state[0].numel() * state.element_size()
        score.require(size == model.bytes_per_stream and size <= 524288, "Unaccounted stream storage")
        for q in range(facts):
            features = view([g["questions"][q] for g in part])
            keys = features.key.repeat_interleave(2, dim=0)
            reset = features.context.repeat_interleave(2, dim=0)
            # No targets, candidate lists or STORE traces enter either read.
            z = model.query(state, keys, reset)
            logits = rt.head(z)
            zero = model.query(model.initial(len(part)), features.key, features.context)
            score.require(torch.equal(zero, features.context), "Zero bank changed the query residual")
            baseline = disabled_scores(rt, features, part, q, disabled)
            addresses = model.address(features.key, read=True)
            alignment = diagnose(model, part, state, steps, q, keys, reset, z, view, facts)
            score.require(len(alignment) == len(z), "Incomplete offline alignment diagnostics")
            for j, g in enumerate(part):
                step = [i for i in g["order"] if i < facts].index(q)
                for a in (0, 1):
                    i = 2*j + a
                    y, foil = score.truth(g, a, q)
                    # The other physical bank supplies the same query in the reciprocal assignment.
                    scores = {"correct": score.native_score(logits[i], g["candidates"], y),
                              "swapped": score.native_score(logits[i ^ 1], g["candidates"], y),
                              "zero": baseline[j][y], "none": baseline[j][y]}
                    yield {"group": g["group"], "assignment": a, "query": q, "target": y, "foil": foil,
                           "v0": g["values"][0], "v1": g["values"][1], "candidates": g["candidates"],
                           "state_bytes": size, "zero_matches_disabled_residual": True, "scores": scores,
                           "writer": model.writer, "readout": model.readout, "alignment": alignment[i],
                           "storage": score.diagnostic(model, state, steps, diag, i, step, addresses[j])}


@torch.no_grad()
def evaluate(rt, models, book, emit, *, facts, delay, interference, cache, deadline, diagnose, disabled=None):
    groups = book["groups"]
    cells = {}
    if disabled is None:
        disabled = {}
    for label, model in models.items():
        began = time.monotonic()
        view = cache.for_arm(label.split(".")[0])
        scope = dict(tag="sealed", model=label, split=book["split"], facts=facts, delay=delay,
                     interference=interference)
        rows = []
        for row in score_model(rt, model, groups, facts, delay, interference, view, disabled, deadline, diagnose):
            record = {"type": "trial", **scope, **row}
            emit(record)
            rows.append(record)
        cells[label] = score.summarize(rows)
        emit({"type": "timing", **scope, "seconds": time.monotonic()-began,
              "state_bytes": rows[0]["state_bytes"], "trials": len(rows),
              "scope": "Shared current-chunk encodings and independent offline diagnostics"})
    return cells


def language(rt, models, book, emit, *, cache, deadline):
    estimates = {}
    for arm in ARMS:
        subset = {label: model for label, model in models.items() if label.split(".")[0] == arm}
        if subset:
            estimates.update(score.language(rt, subset, book, emit, cache=cache.for_arm(arm),
                                            deadline=deadline, tag="sealed"))
    return estimates


@torch.no_grad()
def reference(rt, book, facts, delay, noise, emit, deadline):
    """Run two native batches, one per history mechanism, over the exact same streams."""
    groups = book["groups"][:4 if delay else 12]
    split = book["split"]
    lanes = [(g, a, q) for g in groups for a in (0, 1) for q in range(facts)]
    scores = {}
    for mode in ("intact", "replay"):
        score.check_time(deadline)
        began = time.monotonic()
        sequences, payload_bytes = [], []
        for g, a, q in lanes:
            history = score.history(g, a, facts, delay, noise)
            if mode == "replay":
                ring = _pack_replay(history, STATE_BYTES)
                score.require(ring.nbytes == STATE_BYTES, "Incorrect replay ring size")
                past = _unpack_replay(ring)
            else:
                past = [token for chunk in history for token in chunk]
            sequences.append(tuple(past + g["questions"][q]))
            payload_bytes.append(STATE_BYTES if mode == "replay" else 4*len(past))
        unique = list(dict.fromkeys(sequences))
        result = dict(zip(unique, rt.native(unique), strict=True))
        scores[mode] = [result[seq] for seq in sequences]
        emit({"type": "reference_timing", "split": split, "facts": facts, "delay": delay,
              "interference": noise, "method": mode, "replay_budget_bytes": STATE_BYTES,
              "per_request_payload_bytes": payload_bytes,
              "seconds": time.monotonic()-began, "trials": len(lanes), "unique_inputs": len(unique)})
    rows = []
    for i, (g, a, q) in enumerate(lanes):
        target, foil = score.truth(g, a, q)
        row = {"type": "reference", "split": split, "facts": facts, "delay": delay,
               "interference": noise, "group": g["group"], "assignment": a, "query": q,
               "target": target, "foil": foil, "candidates": g["candidates"], "state_bytes": STATE_BYTES,
               "state_bytes_scope": "replay ring only",
               "scores": {b: score.native_score(v[i], g["candidates"], target) for b, v in scores.items()}}
        score.require(row["scores"]["intact"] == row["scores"]["replay"], "Short replay lost history")
        emit(row)
        rows.append(row)
    return {b: {"hits": sum(r["scores"][b]["winner"] == r["target"] for r in rows),
                "restricted_hits": sum(r["scores"][b]["restricted_winner"] == r["target"] for r in rows),
                "n": len(rows)} for b in scores}


def contrasts(cells):
    pairs = {}
    for seed in score.SEEDS:
        pairs[str(seed)] = {}
        for earlier, later in combinations(ARMS, 2):
            left, right = (cells[f"{name}.{seed}"] for name in (later, earlier))
            score.require(left["groups"] == right["groups"], "Unpaired contexts")
            pairs[str(seed)][later+"-"+earlier] = {
                key: score.paired([x-y for x, y in zip(left[field], right[field], strict=True)])
                for key, field in (("full", "group_full"), ("nll", "group_nll"), ("full_margin", "group_margin"))}
    return pairs


def gates(panel, arm, seed):
    label = f"{arm}.{seed}"
    alias = f"selected.{seed}"
    renamed = {"cells": {cell: {alias: row[label]} for cell, row in panel["cells"].items()},
               "language": {alias: panel["language"][label]}}
    return score.evaluate_gates(renamed, seed)


@torch.no_grad()
def qualify(rt, books, models, selected, dest, deadline, reset, caches, provenance, diagnose):
    """Evaluate every registered arm once. Only the frozen development choice controls advancement."""
    dest = Path(dest)
    score.require(set(books) == set(caches) == {"A", "B"}, "Qualification requires two panels")
    score.require(reset["status"] == "PASS" and selected in ARMS, "Invalid reset or arm")
    score.require(set(models) == set(provenance) == LABELS, "Missing checkpoints")
    for name, model in models.items():
        arm, seed = name.split(".")
        score.require(model.readout == arm and model.seed == int(seed) and model.bytes_per_stream == STATE_BYTES
                      and model.writer == "ridge62" and not any(p.requires_grad for p in model.parameters()),
                      "Incorrect, mutable or oversized qualification model")
        model.eval()
    for split, book in books.items():
        score.require(book["split"] == split and len(book["groups"]) == 24 and len(book["language"]) == 32,
                      "Wrong qualification book")
    result = {"status": "INCOMPLETE", "selected_arm": selected, "reset_receipt": reset, "provenance": provenance,
              "panels": {s: {"cells": {}, "references": {}, "contrasts": {}} for s in books}}
    disabled = {s: {} for s in books}
    started = time.monotonic()
    cells = dest/"cells"
    cells.mkdir()
    raw = dest/"qualification.jsonl.gz"
    limit = deadline-40
    try:
        with gzip.open(raw, "xt", compresslevel=1, encoding="utf8", newline="\n") as stream:
            def emit(row):
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")

            for split, n, d, noise in CONDITIONS:
                ident = score.cell_id(n, d, noise)
                panel = result["panels"][split]
                by_arm = evaluate(rt, models, books[split], emit, facts=n, delay=d, interference=noise,
                                  cache=caches[split], deadline=limit, diagnose=diagnose, disabled=disabled[split])
                panel["cells"][ident] = by_arm
                panel["contrasts"][ident] = contrasts(by_arm)
                score.save(cells/f"{split}_{n}_{d}_{noise}.json", by_arm)
                stream.flush()
            for split, book in books.items():
                lang = language(rt, models, book, emit, cache=caches[split], deadline=limit)
                result["panels"][split]["language"] = lang
                score.save(cells/f"{split}_language.json", lang)
                stream.flush()
            for split, n, d, noise in CONDITIONS:
                ident = score.cell_id(n, d, noise)
                refs = reference(rt, books[split], n, d, noise, emit, limit)
                result["panels"][split]["references"][ident] = refs
                score.save(cells/f"{split}_ref_{n}_{d}_{noise}.json", refs)
                stream.flush()
            for panel in result["panels"].values():
                panel["arm_gates"] = {a: {str(s): gates(panel, a, s) for s in score.SEEDS} for a in ARMS}
                panel["gates"] = panel["arm_gates"][selected]
            passed = all(g["pass"] for p in result["panels"].values() for g in p["gates"].values())
            result["status"] = "FULL" if passed else "HOLD"
    except TimeoutError:
        result["reason"] = "resource ceiling"
    result.update(raw_sha256=score.digest(raw), wall_seconds=time.monotonic()-started,
                  runtime_resources=rt.resources(), cache_parity_batches={s: c.batches for s, c in caches.items()})
    score.save(dest/"summary.json", result)
    return result
