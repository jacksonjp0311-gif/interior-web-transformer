"""Model-free archival control for the v3.3 alignment study.

Rebuild requested values directly from the operation schedule and recount actual
emissions. Also execute the original numerical gate replays. These are rechecks
of observations, not new trials or a second inference run.
"""
import json
from hashlib import sha256

from paths33 import V26, V31, V32
from audit26 import STRATA, lane, lines, partition, require
from tasks26 import cases as cases26
from plan30 import cases as cases32
from termination32 import ordered_cases

# Pinned in the 4709b4d parent. Bind the manifest itself as well as its entries.
PINS = {
    V26: ("fbc2d47480b24509525cbab13db62603f55d1660884ca8d1e767f6d1ca65cce6",
          "ecf562dfaec1ac9072ba17f01980c504fb2795f4a338eed020e90134d9fa206c"),
    V31: ("81ba0f4eeace7f5e38995166cbef031f646ec992f5e75bb519b10b0dd9c28c37",
          "73827efb22b7a80b0ab0f1e9acc09595dbabdda5e8eceda41ca974de09f0f396"),
    V32: ("8c360f5c0ca04b2faa2b5c2792514c15d52ca33956ba492eea0a5a7eaac349d2",
          "d573f4b40e55ace85d1155760d85864c2378e609ab5942246b22006c71cd2f1e"),
}


def read(path):
    return json.loads(path.read_bytes())


def manifest(path, pin, base):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin, "Unrecognized archived manifest")
    items = json.loads(data)
    for name, digest in items.items():
        require(sha256((base / name).read_bytes()).hexdigest() == digest,
                f"Archived hash mismatch for {name}")
    return len(items)


def schedule(book, planner):
    """Derive latest requested values from position-annotated STORE/DELETE inputs."""
    def identity(x):
        return x["ids"][x["key"]], x["ids"][x["relation"]]

    grid = {}
    for case in planner(book):
        memory = {}
        for event in case["history"]:
            address = identity(event)
            if event.get("delete"):
                require(address in memory, "Deletion of missing binding")
                del memory[address]
            else:
                memory[address] = [event["ids"][p] for p in event["value"]]
        for j, (q, reported) in enumerate(zip(case["queries"], case["targets"], strict=True)):
            target = memory.get(identity(q))
            key = case["group"], case["task"], case["a"], j
            require(target == reported and key not in grid, "Scheduled answer or key mismatch")
            grid[key] = q["ids"], target
    return grid


def trace(row):
    steps = row["active_steps"]
    require(1 <= len(steps) <= 4 and row["active"] == [s["winner"] for s in steps],
            "Trace does not reproduce native output")
    for j, s in enumerate(steps):
        require((j == len(steps)-1) == (j == 3 or (s["active"] and s["stop"] > 0)),
                "Trace violates stopping rule")
    return [(s["winner"], s["raw"], s["member"], s["active"], s["stop"] > 0)
            for s in steps]


def _answer(row):
    return row["active"] if row["active_steps"][0]["active"] else None


def counts(rows, grid, *, original=False):
    lookup = {lane(r): r for r in rows}
    require(len(lookup) == len(rows) and lookup.keys() == grid.keys(), "Incomplete or duplicate grid")
    out = {label: 0 for label in ("n", "hits", "latest", "unchanged", "swapped", "disabled",
                                  "raw", "right_length", "missing", "inactive")}
    if not original:
        out["reset"] = 0
    for (g, task, a, q), row in lookup.items():
        prompt, target = grid[g, task, a, q]
        require(row["target"] == target and (original or row["query"] == prompt), "Question mismatch")
        trace(row)
        require(row["empty_verified"] and row["zero"] == [s["winner"] for s in row["zero_steps"]],
                "Disabled control changed")
        if not original:
            require(row["reset_verified"] and row["reset"] == row["zero"], "Reset control changed")
        if target is None:
            out["missing"] += 1
            out["inactive"] += int(not any(s["active"] for s in row["active_steps"]))
            continue
        other = g, task, 1-a, q
        require(grid[other][0] == prompt and target != grid[other][1], "Unmatched reciprocal control")
        correct = int(_answer(row) == target)
        out["n"] += 1
        out["hits"] += correct
        out["latest" if q == 0 else "unchanged"] += correct
        out["swapped"] += int(_answer(lookup[other]) == target)
        out["disabled"] += int(row["zero"] == target)
        out["raw"] += int([s["raw"] for s in row["active_steps"]] == target)
        out["right_length"] += int(len(row["active"]) == len(target))
        if not original:
            out["reset"] += int(row["reset"] == target)
    return out


def cohort(path, root, planner):
    records = partition(lines(path))
    result = {}
    for split, seed in STRATA:
        grid = schedule(read(root / "panels" / f"{split}.json"), planner)
        rows = records[split, seed]
        for kind, flag in (("singleton", True), ("primary", False)):
            subset = [r for r in rows if r["task"].startswith("load") == flag]
            if not subset:
                continue
            trials = {k: v for k, v in grid.items() if k[1].startswith("load") == flag}
            summary = counts(subset, trials, original=root == V26)
            key = "ordered" if planner is ordered_cases else kind
            if key != "primary":
                # Query index denotes a slot at load, not a revision role.
                del summary["latest"], summary["unchanged"]
            acc = result.setdefault(key, dict.fromkeys(summary, 0))
            for field, n in summary.items():
                acc[field] += n
    return result


def historical_match():
    original = lines(V26 / "results/seal/predictions.jsonl.gz")
    old = {(r["split"], r["seed"], *lane(r)): r for r in original
           if not r["task"].startswith("load")}
    rows = lines(V31 / "results/seal/historical.jsonl")
    require(len(old) == len(rows) == 1824, "Incorrect historical coverage")
    correct = n = 0
    for row in rows:
        source = old.pop(tuple(row["key"]), None)
        require(source and source["target"] == row["target"] and trace(source) == trace(row),
                "Historical reference mismatch")
        if row["target"] is not None:
            n += 1
            correct += int(_answer(row) == row["target"])
    result = dict(queries=len(rows), positive=n, correct=correct, disagreements=[])
    require(not old and read(V31 / "results/decision.json")["historical"] == result, "Historical drift")
    return result


def recount():
    """Return only portable counts and decision checks. No checkpoint access."""
    import replay26
    import replay32

    checks = {}
    for root, (receipt_pin, panel_pin) in PINS.items():
        checks[root.name] = dict(
            evidence=manifest(root / "evidence_sha256.json", receipt_pin, root),
            panels=manifest(root / "panels/sha256.json", panel_pin, root / "panels"),
            evidence_sha256=receipt_pin, panels_sha256=panel_pin)

    replay26.validate(False, True)
    prior = replay26.recount()
    require(prior == read(V26 / "results/recount.json"), "Original v2.6 gate recount differs")
    v26 = cohort(V26 / "results/seal/predictions.jsonl.gz", V26, cases26)
    v26.update(decision=prior["decision"], gates=prior["gates"])
    matched = historical_match()
    require((v26["primary"]["hits"], v26["primary"]["n"]) == (matched["correct"], matched["positive"]),
            "v2.6 primary count drift")

    replay32.integrity(False)
    status = replay32.recount()
    raw = V32 / "results/seal"
    reference = read(V32 / "results/descriptive.json")["arms"]
    qualification = read(raw / "primary.json")
    summaries = {}
    for arm in ("v26", "v30", "candidate"):
        archive = raw / arm
        rec = cohort(archive / "predictions.jsonl.gz", V32, cases32)
        rec.update(cohort(archive / "ordered.jsonl", V32, ordered_cases))
        primary = rec["primary"]
        ref = reference[arm]
        require(all(primary[k] == ref["primary"][k] for k in ("n", "hits", "disabled", "reset"))
                and all(primary[k] == ref[k]["hits"] for k in ("latest", "unchanged"))
                and primary["swapped"] == ref["swapped"] and primary["inactive"] == ref["inactive_null"],
                "v3.2 primary or controls drift")
        for here, saved in (("singleton", "loads"), ("ordered", "ordered")):
            for new, old in (("n", "n"), ("hits", "hits"), ("right_length", "complete")):
                require(rec[here][new] == sum(v[old] for v in ref[saved].values()), "Capacity drift")
        prose = lines(archive / "language.jsonl")
        require(len(prose) == 128 and sum(x["routed"] for x in prose) == ref["routed"]
                and sum(x["injected"] for x in prose) == ref["injected"], "Language controls drift")
        ledger = qualification["readers"][arm]
        rec.update(passed=ledger["pass"], automatic_routes=ref["routed"], forced_injections=ref["injected"],
                   forced_upper95={k: c["language"]["forced"]["ci95"][1]
                                   for k, c in ledger["panels"].items()})
        summaries[arm] = rec
    require(status["stage1"] == summaries["candidate"]["passed"] and v26["decision"] == "HOLD"
            and status["release"] == "HOLD", "Historical decision drift")
    return dict(manifests=checks, v26=v26, v31_replay=matched,
                v32=dict(status=status, selected=qualification["selection"]["selected"], arms=summaries))


if __name__ == "__main__":
    print(json.dumps(recount(), indent=2, allow_nan=False))
