"""Portable Stage 1 recount from raw receipts. No model, tools or fitted artifacts.

The v2.5 accumulated comparator is called 'frozen' inside both historical
scorecards. The two active readers are compared on paired questions here.
"""
import argparse
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from paths31 import HERE
import independent30 as v30
from audit26 import (STRATA, clustered, estimate, finite, lane, lines, partition,
                     require)
from plan30 import cases


def historical_checks():
    """Keep v3.0's gain ceiling local to its own controller.

    B_gate bounds the displacement, not alpha. Run the same finite-value,
    routing, task and forced-stress checks in a separate module namespace.
    Neither the historical file nor the v3.0 module is modified.
    """
    spec = spec_from_file_location("legacy_checks31", v30.__file__)
    checks = module_from_spec(spec)
    spec.loader.exec_module(checks)
    checks.MAX_ALPHA = float("inf")
    return checks


def by_key(rows, key):
    table = {key(r): r for r in rows}
    require(len(table) == len(rows), "Duplicate match key")
    return table


def match(left, right, key, fixed):
    a, b = by_key(left, key), by_key(right, key)
    require(a.keys() == b.keys(), "Unmatched reader receipts")
    for k in sorted(a):
        require(all(a[k][f] == b[k][f] for f in fixed), f"Changed paired input or control at {k}")
        yield a[k], b[k]


def check_reads(x, y):
    """The writer and ordinal read are independent of the generated prefix."""
    for step in x["active_steps"]:
        on = step["member"] and step["confidence"] > 0
        require(step["g"] == float(on) and finite(step["background"]) and
                0 <= step["background"] <= 1, "Wrong B_gate route or background")
    # Either reader can terminate early. Compare every shared ordinal only.
    for s, t in zip(x["active_steps"], y["active_steps"]):
        require(all(s[k] == t[k] for k in ("member", "status", "confidence", "stop", "raw")),
                "Reader comparison changed the bank read")


def transactions(book, rows):
    def key(r):
        return r["group"], r["task"], r["a"]
    plans = by_key(list(cases(book)), key)
    observed = by_key(rows, key)
    require(plans.keys() == observed.keys(), "Transaction coverage mismatch")
    loads = {}
    for k, plan in plans.items():
        receipt = observed[k]
        sizes = {}
        for rec, (status, n, facts) in zip(plan["history"], receipt["writes"], strict=True):
            delete = rec.get("delete", False)
            item, value = v30.parse_record(book["markers"], rec, delete)
            if status == "ok":
                if delete:
                    sizes.pop(item, None)
                else:
                    sizes[item] = len(value)
            require((n, facts) == (sum(sizes.values()), len(sizes)) and n <= 61,
                    "Impossible transaction occupancy")
        g = receipt["geometry"]
        require((n, facts) == (g["n"], g["facts"]) and g["bytes"] == 515636
                and 1 <= g["condition"] <= 1 + 4*n*1.0001**2 + 1e-8
                and g["exact_collisions"] == 0, "Invalid bank geometry")
        if plan["task"].startswith("load"):
            loads.setdefault(plan["task"], {})[str(plan["a"])] = n
    return loads


def answer(row):
    if row["abstain"]:
        return None
    return [s["winner"] for s in row["active_steps"]]


def contrasts(left, right):
    """v2.6 minus v3.0. Average within group before resampling in each stratum."""
    pairs = list(match(left, right, lane, ("query", "target", "symbolic", "zero", "frozen")))
    table = {lane(x): (x, y) for x, y in pairs}
    tasks = defaultdict(list)
    for x, y in pairs:
        for r in (x, y):
            require(r["reset_verified"] is True and r["reset"] == r["zero"],
                    "Populated reset disagrees with empty and disabled")
        check_reads(x, y)
        tasks[x["task"]].append(x)

    def effect(rows, score):
        def delta(x):
            a, b = table[lane(x)]
            return int(score(a, 0)) - int(score(b, 1))
        return dict(n=len(rows), **estimate(clustered(rows, delta)))

    def correct(x, _):
        return answer(x) == x["target"]

    def swapped(x, reader):
        group, task, a, q = lane(x)
        source = table[group, task, 1-a, q][reader]
        return answer(source) == x["target"]

    result = {}
    for name, rows in sorted(tasks.items()):
        positive = [r for r in rows if r["target"] is not None]
        negative = [r for r in rows if r["target"] is None]
        summary = {"all": effect(positive, correct), "swapped": effect(positive, swapped)}
        if name.startswith("load"):
            result[name] = summary
            continue
        for kind, subset in (("latest", [r for r in positive if r["q"] == 0]),
                             ("unchanged", [r for r in positive if r["q"] != 0])):
            if subset:
                summary[kind] = effect(subset, correct)
        if negative:
            summary["abstention"] = effect(negative, lambda r, _: r["abstain"])
        result[name] = summary
    return result


def language(left, right, donors):
    pairs = list(match(left, right, lambda r: r["index"],
                       ("ids", "base", "donor_group", "donor_a")))
    for x, y in pairs:
        require(y["force_background"] == 1., "Changed v3.0 donor residual")
        donor = donors[x["donor_group"], x["donor_a"]]["active_steps"][0]
        require(x["force_background"] == donor["background"] and
                x["force_gain"] == donor["alpha"], "Incorrect B_gate donor blend")
    return {k: estimate([a[k]-b[k] for a, b in pairs])
            for k in ("fresh", "full", "forced", "calibrated_loss", "kl")}


def compare(directory, panels):
    def load(name):
        return tuple(partition(lines(directory / arm / name)) for arm in ("v26", "v30"))
    a, b = load("predictions.jsonl.gz")
    p, q = load("language.jsonl")
    tx, ty = load("transactions.jsonl")
    ra, rb = load("roles.jsonl")
    s, t = load("rejections.jsonl")
    out = {}
    for key in STRATA:
        split, seed = key
        book = json.loads((panels / (split+".json")).read_bytes())
        require(tx[key] == ty[key] and ra[key] == rb[key], "Writer or role receipts differ")
        for x, y in match(s[key], t[key], lambda r: (r["group"], r["kind"]),
                          ("query", "target", "invalid", "rejection", "bank_unchanged")):
            check_reads(x, y)
        donors = {(r["group"], r["a"]): r for r in a[key] if r["task"] == "reverse" and r["q"] == 0}
        # The harness records reset IDs. Empty output is attested equal to
        # disabled, not separately serialized. Neither gets treated as a new trial.
        positive = [r for r in a[key] if r["target"] is not None]
        controls = dict(rows_per_reader=len(a[key]), unique_queries=len({tuple(r["query"]) for r in a[key]}),
                        positive=len(positive), disabled_hits=sum(r["zero"] == r["target"] for r in positive),
                        reset_hits=sum(r["reset"] == r["target"] for r in positive),
                        empty_disabled_parity_attested=True, reset_disabled_parity_verified=True)
        out[f"{split}/{seed}"] = dict(tasks=contrasts(a[key], b[key]), controls=controls,
                                      occupancy=transactions(book, tx[key]),
                                      language=language(p[key], q[key], donors))
    return out


def audit(directory, panels):
    """Each reader must meet every applicable gate alone. No cross-arm pooling."""
    directory, panels = Path(directory), Path(panels)
    report = {}
    for arm, scorer in (("v26", historical_checks()), ("v30", v30)):
        result = scorer.audit(directory / arm, panels)
        language_rows = partition(lines(directory / arm / "language.jsonl"))
        result["stress"] = scorer.stress(directory / arm, panels)
        for k, cell in result["panels"].items():
            cell["stress_pass"] = result["stress"]["panels"][k]["pass"]
            cell["pass"] &= cell["stress_pass"]
            if arm == "v26":
                split, seed = k.split("/")
                gains = [r["calibrated_gain"] for r in language_rows[split, int(seed)]]
                cell["calibrated_pass"] = (all(finite(g) and g > 0 for g in gains) and
                                           cell["language"]["calibrated_loss"]["ci95"][1] <= .25)
                cell["pass"] &= cell["calibrated_pass"]
        if arm == "v26":
            result["calibrated_pass"] = all(c["calibrated_pass"] for c in result["panels"].values())
        result["pass"] = all(c["pass"] for c in result["panels"].values())
        report[arm] = result
    report["pass"] = any(r["pass"] for r in report.values())
    report["paired"] = compare(directory, panels)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "results" / "seal")
    parser.add_argument("--panels", type=Path, default=HERE / "panels")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.panels), sort_keys=True, allow_nan=False))
