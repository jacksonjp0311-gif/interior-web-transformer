"""Paired offline first-writer analysis. No model or fitted reader is loaded."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAWS, SEED = 20_000, 130311
REPS = ("A", "B")
DOMAINS = ("familiar", "unseen")
ARMS = ("own", "swapped", "zero")
OUTCOMES = ("M", "two", "c")
STAGES = ("input", "value", "address", "mask", "weights", "routed", "deposit",
          "bank1", "commit", "unit_value", "pooled_direction")
# These paths describe dependencies between observations. There is no ordering
# between the parallel address and value maps or between mask and weights.
PATHS = {
    "value": ("input", "value", "routed", "deposit", "bank1", "commit"),
    "address_weights": ("input", "address", "weights", "routed", "deposit", "bank1", "commit"),
    "address_mask": ("input", "address", "mask"),
}
EDGES = tuple(dict.fromkeys(edge for path in PATHS.values() for edge in zip(path, path[1:])))
CONTRASTS = EDGES + (("mask", "weights"), ("input", "deposit"), ("pooled_direction", "deposit"),
                     ("unit_value", "pooled_direction"))

# This private module instance reuses the archived, tested scoring and stratified
# bootstrap. v1.3 fixes its own seed before constructing any bootstrap weights.
spec = importlib.util.spec_from_file_location("first_writer_archived_stats",
                                             HERE.parent / "qualification_v1_2" / "analyze.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
previous.SEED = SEED
require = previous.require


def checked_twin(out, prefix, first, second, cues, allowed):
    for lane in (first, second):
        require(set(lane) == set(ARMS), "Missing or additional paired control")
        for s in lane.values():
            require(set(s) == {"a", "b", "c"} and
                    all(type(s[k]) in (int, float) and math.isfinite(s[k]) for k in ("a", "b")) and
                    type(s["c"]) is int and s["c"] in allowed, "Invalid scores or candidate winner")
            twin_winner = min(zip(cues, (s["a"], s["b"])), key=lambda x: (-x[1], x[0]))[0]
            require(s["c"] not in cues or s["c"] == twin_winner, "Winner contradicts measured scores")
    previous.twin_scores(out, prefix, ARMS, first, second, cues)


def writer_units(rows, inputs, positive=False):
    saved = previous.same_ids(rows, inputs)
    require(len(inputs) == len(saved), "Duplicate sealed input")
    candidates = defaultdict(set)
    for r in inputs:
        candidates[r["replicate"], r["domain"]].add(r["cue_id"])
    groups, seen = defaultdict(dict), set()
    for i, x in sorted(saved.items()):
        if x["lane"] != 0:
            continue
        y = saved[x["donor_trial_id"]]
        require(y["lane"] == 1 and y["donor_trial_id"] == i and x["cue_id"] != y["cue_id"] and
                all(x[k] == y[k] for k in ("replicate", "domain", "context_id")), "Incomplete twin")
        rep, domain, cid = x["replicate"], x["domain"], x["context_id"]
        require((rep, domain, cid) not in seen and domain in DOMAINS, "Duplicate twin or domain")
        seen.add((rep, domain, cid))
        unit = groups[rep].setdefault(cid, {})
        cues, allowed = (x["cue_id"], y["cue_id"]), candidates[rep, domain]
        if positive:
            require(domain == "familiar", "Positive control outside familiar domain")
            checked_twin(unit, "ridge", x["scores"], y["scores"], cues, allowed)
            continue
        require(set(x["stages"]) == set(y["stages"]) == set(STAGES), "Unexpected writer stage set")
        for stage in STAGES:
            first, second = x["stages"][stage], y["stages"][stage]
            distance = first["D"]
            require(type(distance) in (int, float) and math.isfinite(distance) and
                    distance == second["D"] and distance >= 0, "Invalid twin distance")
            prefix = f"{domain}/{stage}"
            unit[prefix+"/D"] = distance
            checked_twin(unit, prefix, {k:v for k,v in first.items() if k != "D"},
                         {k:v for k,v in second.items() if k != "D"}, cues, allowed)
        for lhs, rhs in CONTRASTS:
            for metric in OUTCOMES:
                prefix = f"{domain}/{lhs}-{rhs}"
                unit[f"{prefix}/{metric}"] = unit[f"{domain}/{lhs}/own/{metric}"] - unit[f"{domain}/{rhs}/own/{metric}"]
        prefix = f"{domain}/unit_value-pooled_direction"
        unit[prefix+"/abs_two"] = abs(unit[prefix+"/two"])
    require(len(seen)*2 == len(rows), "Unpaired observation")
    if not positive:
        for rep, contexts in groups.items():
            for cid, unit in contexts.items():
                require(all((rep, d, cid) in seen for d in DOMAINS), "Unmatched domains")
                for stage in STAGES:
                    for metric in OUTCOMES:
                        unit[f"familiar-unseen/{stage}/{metric}"] = (unit[f"familiar/{stage}/own/{metric}"] -
                                                                   unit[f"unseen/{stage}/own/{metric}"])
    return groups


def strong(metrics, prefix):
    score = metrics[prefix+"/own/two"]
    return score["mean"] >= .65 and score["ci95"][0] > .5 and metrics[prefix+"/own/M"]["ci95"][0] > 0


def gain(metrics, prefix, threshold):
    return metrics[prefix]["mean"] >= threshold and metrics[prefix]["ci95"][0] > 0


def original(metrics):
    score = metrics["ridge/own/c"]
    return (score["mean"] >= .40 and score["ci95"][0] > 1/32 and
            all(gain(metrics, f"ridge/own-{arm}/c", .20) for arm in ("swapped", "zero")))


def gates(families):
    results = {}
    def add(name, family, rule):
        if family not in families:
            results[name] = {"status":"BLOCKED", "reason":"measurement incomplete"}
            return
        reps = {r:bool(rule(families[family][r]["metrics"])) for r in REPS}
        results[name] = {"replications":reps, "status":"PASS" if all(reps.values()) else "FAIL"}

    def condition(name, requirements):
        absent = [k for k in requirements if results[k]["status"] != "PASS"]
        results[name] = {"status":"BLOCKED" if absent else "PASS", "unmet":absent}

    add("original_grammar", "positive", original)
    diagnosis = {}
    for d in DOMAINS:
        for stage in STAGES:
            add(f"strong/{d}/{stage}", "writer", lambda m:strong(m, f"{d}/{stage}"))
        # input->deposit is the independent, preregistered replication of v1.2's
        # aggregate drop. mask versus weights remains a descriptive contrast.
        for lhs, rhs in (*EDGES, ("input", "deposit")):
            add(f"drop/{d}/{lhs}-{rhs}", "writer",
                lambda m:strong(m, f"{d}/{lhs}") and gain(m, f"{d}/{lhs}-{rhs}/two", .10))
        add(f"assay_rescue/{d}", "writer", lambda m:strong(m, f"{d}/pooled_direction") and
            gain(m, f"{d}/pooled_direction-deposit/two", .10))
        pair = f"{d}/unit_value-pooled_direction"
        add(f"directional_agreement/{d}", "writer", lambda m:strong(m,f"{d}/unit_value") and
            strong(m,f"{d}/pooled_direction") and m[pair+"/abs_two"]["five_number"][-1] == 0 and
            abs(m[pair+"/M"]["mean"]) <= 1e-3)
        anchor = ["original_grammar", f"drop/{d}/input-deposit"]
        condition(f"replicated_anchor/{d}", anchor)
        condition(f"measurement_sensitivity/{d}", [*anchor, f"assay_rescue/{d}"])
        condition(f"preserved_value_discrimination/{d}",
                  [*anchor, f"assay_rescue/{d}", f"directional_agreement/{d}"])
        paths = {}
        for name, stages in PATHS.items():
            def passed(g):
                return results[g]["status"] == "PASS"
            missing = next((s for s in stages if not passed(f"strong/{d}/{s}")), None)
            declines = [f"{a}-{b}" for a,b in zip(stages,stages[1:]) if passed(f"drop/{d}/{a}-{b}")]
            paths[name] = {"first_unqualified_stage":missing, "first_qualified_drop":next(iter(declines),None),
                           "qualified_drops":declines}
        diagnosis[d] = {"anchor_status":results[f"replicated_anchor/{d}"]["status"],
                        "paths":paths if "writer" in families else {}}
    return results, diagnosis


def read_rows(path):
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.splitlines()], hashlib.sha256(raw).hexdigest()


def analyze(folder, sealed, draws=DRAWS, partial=False):
    raw = sealed.read_bytes()
    hashes = {"panels.json":hashlib.sha256(raw).hexdigest()}
    require(hashes["panels.json"] == (HERE/"panels.sha256").read_text().strip(), "Unexpected sealed panel hash")
    panels = json.loads(raw)
    families, unavailable = {}, {}
    for family, manifest, rawname in (("writer", "keyed", "writer_predictions.jsonl"),
                                      ("positive", "positive", "positive_predictions.jsonl")):
        inputs = panels[manifest]
        require(len(inputs) == (128 if family == "writer" else 64), "Unexpected panel size")
        if partial and not (folder/rawname).exists():
            unavailable[family] = "no rows"
            continue
        rows, hashes[rawname] = read_rows(folder/rawname)
        if partial and len(rows) < len(inputs):
            # Record only complete suites in the bootstrap. Preserve raw partial rows.
            ids = {r["trial_id"] for r in rows}
            require(len(ids) == len(rows) and ids <= {r["trial_id"] for r in inputs}, "Invalid partial trial IDs")
            previous.same_ids(rows, [r for r in inputs if r["trial_id"] in ids])
            unavailable[family] = f"{len(rows)} of {len(inputs)} rows"
            continue
        groups = writer_units(rows, inputs, positive=family == "positive")
        families[family] = previous.family(groups, 16, draws)
    decisions, diagnosis = gates(families)
    return {"version":"1.3.0", "status":"partial" if unavailable else "complete", "unavailable":unavailable,
            "draws":draws, "seed":SEED, "sha256":hashes, "families":families, "gates":decisions,
            "diagnosis":diagnosis}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--panels", type=Path, default=HERE/"panels.json")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.panels, partial=args.allow_partial), indent=2, allow_nan=False))
