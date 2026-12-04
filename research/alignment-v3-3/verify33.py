"""Portable v3.3 replay from token books, native traces and geometry receipts.

The v3.2 force and address tests, v3.1 baseline audit and original question
parser are applied without importing any model, reader or inference code.
"""
import math
from pathlib import Path

from paths33 import HERE, V30
from audit26 import STRATA, estimate, finite, lane, lines, partition, require
from independent30 import audit as original, check_active, latest, stress
from verify31 import audit as baselines, check_reads, historical_checks, match
from verify32 import check_delta, check_force, check_shared, paired, read
from termination32 import archive_report, ordered_cases, ordered_summary
from plan30 import cases

ARMS = ("v26", "v30", "v32", "raw", "shuffle", "candidate")
POLICIES = ("difference", "tangent")
DEV_ARMS = (*ARMS[:4], *POLICIES, *("shuffle_" + p for p in POLICIES))


def check_radius(ref, other):
    """Only the initial query prefix is guaranteed identical after free generation."""
    a, b = ref["active_steps"][0], other["active_steps"][0]
    require(ref["query"] == other["query"] and a["active"] == b["active"] and
            math.isclose(a["delta_norm"], b["delta_norm"], rel_tol=1e-4, abs_tol=1e-5),
            "Unmatched first-step intervention magnitude")


def check_new(ref, row):
    check_shared(ref, row)
    # The signed-channel reference can stop early or late. Validate even
    # ordinals it did not reach and compare raw reads only where both ran.
    for step in row["active_steps"]:
        check_delta(step)
        require(finite(step["raw_stop"]) and finite(step["base_norm"]) and
                (step["stop"] in (-1., 1.) and step["delta_norm"] > 0
                 if step["active"] else step["stop"] == step["alpha"] == 0),
                "Invalid structural stop or displacement")


def choose(result):
    """Same ordering as v3.2, restricted to the two registered maps."""
    def rank(name):
        rows = list(result[name].values())
        recall = min(r["hits"] / r["n"] for r in rows)
        high = max(r["forced"]["ci95"][1] for r in rows)
        return (recall < .9 or high > .25 or any(r["routed"] for r in rows), recall < .9,
                high if recall >= .9 else -recall, high, POLICIES.index(name))
    return min(POLICIES, key=rank)


def select(dev):
    book = read(V30 / "panels/dev.json")
    plans = [c for c in cases(book) if c["task"] == "reverse"]
    expected = {(c["group"], c["a"], j): (q["ids"], t) for c in plans
                for j, (q, t) in enumerate(zip(c["queries"], latest(book["markers"], c), strict=True))}
    require(set(dev) == {201, 202} and len(expected) == 48, "Development census")
    legacy = historical_checks()
    result = {}
    for seed in (201, 202):
        record = dev[seed]
        records = record["records"]
        require(record["seed"] == seed and set(records) == set(DEV_ARMS), "Development arms")
        for arm in DEV_ARMS:
            rows, lang = records[arm]["rows"], records[arm]["language"]
            require(len(rows) == 48 and len(lang) == len(book["language"]) == 16, "Development size")
            donors = {}
            for i, (r, k) in enumerate(zip(rows, expected, strict=True)):
                require(r["task"] == "reverse" and (r["group"], r["a"], r["q"]) == k and
                        (r["query"], r["target"]) == expected[k], "Development inputs")
                reference = records["v26"]["rows"][i]
                if arm == "v26":
                    legacy.check_active(r)
                else:
                    check_active(r)
                    if arm == "v30":
                        check_reads(reference, r)
                    else:
                        check_new(reference, r)
                        if arm not in ("v32", "raw"):
                            check_radius(records["raw"]["rows"][i], r)
                if k[-1] == 0:
                    donors[k[:2]] = r["active_steps"][0]
            for i, item in enumerate(lang):
                donor = donors[i//2, i%2]
                require(item["ids"] == book["language"][i]["ids"] and item["index"] == i and
                        (item["split"], item["seed"]) == ("dev", seed) and
                        (item["donor_group"], item["donor_a"]) == (i//2, i%2) and
                        item["base"] == records["v26"]["language"][i]["base"] and
                        item["force_gain"] == donor["alpha"] > 0 and item["injected"] is True and
                        item["force_background"] == donor.get("background", 1.) and
                        finite(item["stress_delta_norm"]) and item["stress_delta_norm"] > 0 and
                        type(item["routed"]) is bool, "Development language")
                if arm not in ARMS[:2]:
                    check_force(item, donor)
            hits = sum(not r["abstain"] and r["active"] == r["target"] for r in rows)
            forced = estimate([r["forced"] - r["base"] for r in lang])
            result.setdefault(arm, {})[str(seed)] = dict(hits=hits, n=len(rows), forced=forced,
                                                        routed=sum(r["routed"] for r in lang))
    return dict(selected=choose(result), development=result)


def ordered_gate(summary):
    return all(10*x["exact"] >= 9*x["n"] and x["signed_at_target"] == x["n"] and
               x["swapped"] == x["empty"] == x["reset"] == 0 for x in summary.values())


def verify_pairs(data, key, identity, fixed):
    """Compare every influenced arm to B_gate and both fitted arms to raw."""
    for arm in ARMS[2:]:
        for x, y in match(data["v26"][key], data[arm][key], identity, fixed):
            check_new(x, y)
    for arm in ("shuffle", "candidate"):
        for x, y in match(data["raw"][key], data[arm][key], identity, fixed):
            check_radius(x, y)


def audit(directory, panels=HERE / "panels"):
    from geometry33 import verify

    directory, panels = Path(directory), Path(panels)
    dev = {s: read(directory / f"development.{s}.json") for s in (201, 202)}
    chosen = select(dev)
    require(chosen == read(directory / "selection.json"), "Selection drift")
    geometry = verify(directory)
    history = archive_report()
    bench = baselines(directory, panels)
    results = {k: bench[k] for k in ARMS[:2]}
    for arm in ARMS[2:]:
        results[arm] = original(directory / arm, panels)
        results[arm]["stress"] = stress(directory / arm, panels)

    def get(name):
        return {k: partition(lines(directory / k / name)) for k in ARMS}

    pred = get("predictions.jsonl.gz")
    extra = get("ordered.jsonl")
    events = get("ordered_tx.jsonl")
    neg = get("rejections.jsonl")
    prose = get("language.jsonl")
    for name in ("transactions.jsonl", "roles.jsonl"):
        side = get(name)
        require(all(side[arm] == side["v26"] for arm in ARMS[1:]), "Changed writer or roles")
    require(all(events[arm] == events["v26"] for arm in ARMS[1:]), "Changed ordered transactions")
    differences = {}
    for key in STRATA:
        split, seed = key
        k = f"{split}/{seed}"
        book = read(panels / (split + ".json"))
        ordered = list(ordered_cases(book))
        for arm in ARMS:
            c = results[arm]["panels"][k]
            c["stress_pass"] = results[arm]["stress"]["panels"][k]["pass"]
            c["ordered"] = ordered_summary(book, extra[arm][key])
            c["ordered_pass"] = ordered_gate(c["ordered"])
            for tx, plan in zip(events[arm][key], ordered, strict=True):
                n = 0
                for i, (u, t) in enumerate(zip(tx["writes"], plan["targets"], strict=True)):
                    n += len(t)
                    require(u == ["ok", n, i+1], "Ordered occupancy")
                require((tx["task"], tx["a"], tx["geometry"]["n"]) == (plan["task"], plan["a"], n),
                        "Ordered history")
            c["original_pass"] = c["pass"] and c["stress_pass"]
            c["pass"] = c["original_pass"] and c["ordered_pass"]
        verify_pairs(pred, key, lane, ("target", "query", "symbolic", "frozen", "zero", "reset"))
        verify_pairs(extra, key, lane, ("target", "query", "zero", "reset"))
        verify_pairs(neg, key, lambda r: (r["group"], r["kind"]),
                     ("target", "query", "invalid", "rejection", "bank_unchanged"))
        for arm in ARMS[2:]:
            rows = pred[arm][key]
            require(all(r["reset_verified"] and r["reset"] == r["zero"] for r in rows), "Reset mismatch")
            donors = {(r["group"], r["a"]): r["active_steps"][0] for r in rows
                      if r["task"] == "reverse" and r["q"] == 0}
            for _, y in match(prose["v26"][key], prose[arm][key], lambda r: r["index"],
                              ("base", "ids", "donor_group", "donor_a")):
                check_force(y, donors[y["donor_group"], y["donor_a"]])
        differences[k] = {arm: paired(pred[arm][key], pred["candidate"][key]) for arm in ARMS[:-1]}
    for result in results.values():
        result["original_pass"] = all(c["original_pass"] for c in result["panels"].values())
        result["pass"] = all(c["pass"] for c in result["panels"].values())
    return dict(selection=chosen, history=history, readers=results, paired=differences, geometry=geometry,
                stage1=geometry["qualified"] and results["candidate"]["pass"])
