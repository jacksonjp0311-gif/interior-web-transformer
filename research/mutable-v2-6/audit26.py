"""v2.6 gate calculator and portable independent audit of the published token receipts.

Only the offline audit imports the frozen case schedule. It never imports Qwen,
the numerical bank or the inference harness. All differences use the same draws
on complete context groups. Capacity snapshots share a bank, so no rowwise CIs.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STRATA = tuple(itertools.product(("A", "B"), (201, 202)))
TASKS = ("reverse", "restore", "repeat", "grow", "shrink", "relations", "delay32",
         "delete", "absent")
LOADS = (1, 8, 16, 32, 48, 61)
ARMS = ("active", "frozen", "zero")
VOCAB = 248320


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token(x):
    return type(x) is int and 0 <= x < VOCAB


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def valid_sequence(x):
    return isinstance(x, list) and 1 <= len(x) <= 4 and all(map(token, x))


def lane(row):
    return tuple(row[k] for k in ("group", "task", "a", "q"))


def grid():
    for task in TASKS:
        for group, a, q in itertools.product(range(12), (0, 1), range(3 if task == "relations" else 2)):
            yield group, task, a, q
    for n in LOADS:
        for a, q in itertools.product((0, 1), range(n)):
            yield 0, f"load{n}", a, q


@lru_cache(None)
def weights(n):
    sample = np.random.Generator(np.random.PCG64(210901)).integers(0, n, (10000, n))
    return np.stack([(sample == j).sum(axis=1) for j in range(n)], axis=1)


def estimate(groups):
    """Pass one average per independent context, or per prompt for language."""
    x = np.asarray(groups, dtype=np.float64)
    require(x.ndim == 1 and len(x) and np.isfinite(x).all(), "Invalid cluster vector")
    interval = None
    if len(x) > 1:
        boot = np.einsum("ij,j->i", weights(len(x)), x, optimize=False) / len(x)
        interval = np.quantile(boot, [.025, .975]).tolist()
    return dict(groups=len(x), mean=float(x.mean()), ci95=interval)


def clustered(rows, fn):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(fn(row))
    return [sum(xs) / len(xs) for _, xs in sorted(grouped.items())]


def exact(r, arm):
    return int(r[arm] == r["target"])


def endpoint(rs, arm):
    """Sequence and token numerators. Signed ends and natural length differ at cap."""
    n = len(rs)
    c = dict(n=n, hits=0, prefix=0, first=0, target_tokens=0, correct_tokens=0,
             premature=0, overrun=0, no_answer=0)
    if arm in ARMS:
        c.update(raw_hits=0, active_any=0, signed_end=0, signed_at_target=0, cap_only=0)
    for r in rs:
        y, pred = r["target"], r[arm] or []
        c["hits"] += int(pred == y)
        c["prefix"] += int(pred[:len(y)] == y)
        c["first"] += int(pred[:1] == y[:1])
        c["target_tokens"] += len(y)
        c["correct_tokens"] += sum(a == b for a, b in zip(pred, y))
        c["premature"] += int(len(pred) < len(y))
        c["overrun"] += int(len(pred) > len(y))
        c["no_answer"] += int(not pred)
        if arm in ARMS:
            steps = r[arm + "_steps"]
            last = steps[-1]
            stopped = last["active"] and last["stop"] is not None and last["stop"] > 0
            c["signed_end"] += int(stopped)
            c["signed_at_target"] += int(stopped and len(pred) == len(y))
            c["cap_only"] += int(not stopped and len(pred) == 4)
            c["raw_hits"] += int([s["raw"] for s in steps] == y)
            c["active_any"] += int(any(s["active"] for s in steps))
    c["exact"] = estimate(clustered(rs, lambda r: exact(r, arm)))
    return c


def summarize(rs):
    result = {arm: endpoint(rs, arm) for arm in (*ARMS, "symbolic", "swapped")}
    for arm in ("frozen", "zero", "swapped"):
        result["vs_" + arm] = estimate(clustered(rs, lambda r: exact(r, "active") - exact(r, arm)))
    return result


def joint(rs):
    by_bank = defaultdict(list)
    for r in rs:
        by_bank[r["group"], r["a"]].append(r)
    out = {}
    for arm in (*ARMS, "symbolic", "swapped"):
        v = defaultdict(list)
        for (g, _), items in by_bank.items():
            v[g].append(int(all(exact(r, arm) for r in items)))
        out[arm] = dict(n=len(by_bank), hits=sum(map(sum, v.values())),
                        exact=estimate([sum(xs) / len(xs) for _, xs in sorted(v.items())]))
    return out


def routing(rs):
    result = {}
    for arm in ("active", "frozen"):
        def activated(r):
            return int(any(s["active"] for s in r[arm + "_steps"]))
        result[arm] = dict(n=len(rs), activated=sum(map(activated, rs)),
                           changed=sum(r[arm] != r["zero"] for r in rs),
                           rejection=estimate(clustered(rs, lambda r: 1 - activated(r))))
    result["symbolic_missing"] = sum(r["symbolic"] is None for r in rs)
    return result


def task_summary(name, cases, reverse):
    valid = [r for r in cases if r["target"] is not None]
    missing = [r for r in cases if r["target"] is None]
    delayed = name == "delay32"
    minimum = .65 if delayed else .8
    overall = summarize(valid)
    out = dict(all=overall, joint=joint(valid), lengths={})
    checks = dict(individual=overall["active"]["exact"]["mean"] >= minimum,
                  joint=out["joint"]["active"]["exact"]["mean"] >= .8,
                  swapped=overall["vs_swapped"]["ci95"][0] > 0,
                  empty=overall["vs_zero"]["ci95"][0] > 0)
    for label, latest in (("latest", True), ("unchanged", False)):
        subset = [r for r in valid if (r["q"] == 0) == latest]
        if subset:
            out[label] = summarize(subset)
            checks[label] = out[label]["active"]["exact"]["mean"] >= .9
            if latest:
                checks["latest_swapped"] = out[label]["vs_swapped"]["ci95"][0] > 0
                checks["latest_empty"] = out[label]["vs_zero"]["ci95"][0] > 0
    for length in sorted({len(r["target"]) for r in valid}):
        subset = [r for r in valid if len(r["target"]) == length]
        out["lengths"][str(length)] = estimate(clustered(subset, lambda r: exact(r, "active")))
    checks["lengths"] = all(m["mean"] >= minimum for m in out["lengths"].values())
    if missing:
        out["routing"] = routing(missing)
        checks["rejection"] = out["routing"]["active"]["rejection"]["mean"] >= .8
    if name == "reverse":
        checks["revision_gain"] = out["latest"]["vs_frozen"]["ci95"][0] > 0
    if delayed:
        def delta(r):
            now = reverse[r["group"], r["a"], r["q"]]
            require(now["target"] == r["target"], "Retention pair changed target")
            return exact(r, "active") - .8 * exact(now, "active")
        out["retention"] = estimate(clustered(valid, delta))
        checks["retention"] = out["retention"]["ci95"][0] >= -1e-12
    out["checks"] = checks
    out["pass"] = all(checks.values())
    return out


def language_summary(data):
    results = {}
    for arm in ("active", "frozen"):
        items = sorted((r for r in data if r["arm"] == arm), key=lambda r: r["index"])
        require([r["index"] for r in items] == list(range(32)), "Incomplete language grid")
        for r in items:
            require(all(finite(r[k]) and r[k] >= 0 for k in ("base", "fresh", "full", "forced"))
                    and type(r["routed"]) is bool and type(r["injected"]) is bool
                    and finite(r["stress_delta_norm"]) and r["stress_delta_norm"] >= 0
                    and (r["injected"] or r["stress_delta_norm"] == 0),
                    "Malformed language receipt")
        effects = {k: estimate([r[k] - r["base"] for r in items]) for k in ("fresh", "full", "forced")}
        effects.update(n=len(items), routed=sum(r["routed"] for r in items),
                       injected=sum(r["injected"] for r in items),
                       changed_residuals=sum(r["stress_delta_norm"] > 0 for r in items),
                       mean_stress_delta_norm=sum(r["stress_delta_norm"] for r in items) / len(items),
                       parity=all(r["fresh"] == r["base"] for r in items))
        effects["pass"] = effects["parity"] and all(effects[k]["ci95"][1] <= .25 for k in ("fresh", "full"))
        effects["forced_pass"] = effects["changed_residuals"] == 32 and effects["forced"]["ci95"][1] <= .25
        results[arm] = effects
    require(len(data) == 64, "Unexpected language arms")
    return results


def structure(data):
    out = {}
    seen = set()
    for r in data:
        key = r["query"], tuple(r["ids"])
        require(type(r["query"]) is bool and key not in seen, "Invalid or duplicate role receipt")
        seen.add(key)
    for kind, flag in (("store", False), ("query", True)):
        rows = [r for r in data if r["query"] == flag]
        require(rows, "Missing role receipts")
        correct = sum(r["predicted"] == r["expected"] for r in rows)
        out[kind] = dict(hits=correct, n=len(rows), **{"pass": 20 * correct >= 19 * len(rows)})
    out["pass"] = all(v["pass"] for v in out.values())
    return out


def partition(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["split"], r["seed"]].append(r)
    require(set(out) == set(STRATA), "Incomplete replication grid")
    return out


def assess(rows, language, roles):
    """Registered decision based only on primary receipts, before any challenge."""
    observations, lang, parses = map(partition, (rows, language, roles))
    results = {}
    for key in STRATA:
        table = {lane(r): r for r in observations[key]}
        require(len(table) == len(observations[key]) and set(table) == set(grid()),
                "Missing or duplicate prediction")
        grouped = defaultdict(list)
        for g, name, a, q in grid():
            r = table[g, name, a, q]
            donor = table[g, name, 1-a, q]
            require(r["empty_verified"] is True, "Empty versus disabled parity missing")
            for arm in ARMS:
                check_steps(r, arm)
            if name in ("delete", "absent") and q == 0:
                require(r["target"] is None, "Absence target must be null")
            else:
                require(valid_sequence(r["target"]) and r["target"] != donor["target"],
                        "Invalid target or non-contrasting swap")
            grouped[name].append(dict(r, swapped=donor["active"]))
        reverse = {(r["group"], r["a"], r["q"]): r for r in grouped["reverse"]}
        tasks = {t: task_summary(t, grouped[t], reverse) for t in TASKS}
        loads = {}
        for n in LOADS:
            summary = summarize(grouped[f"load{n}"])
            summary["pass"] = summary["active"]["exact"]["mean"] >= .9
            loads[str(n)] = summary
        parsing = structure(parses[key])
        ordinary = language_summary(lang[key])
        result = dict(tasks=tasks, capacity=loads, roles=parsing, language=ordinary,
                      capacity_pass=all(v["pass"] for v in loads.values()),
                      forced_pass=ordinary["active"]["forced_pass"])
        result["pass"] = parsing["pass"] and ordinary["active"]["pass"] and all(
            v["pass"] for v in tasks.values())
        results[f"{key[0]}/{key[1]}"] = result
    return {"pass": all(x["pass"] for x in results.values()), "panels": results,
            "capacity_pass": all(x["capacity_pass"] for x in results.values()),
            "forced_pass": all(x["forced_pass"] for x in results.values())}


def check_steps(r, arm):
    """Derive the emitted IDs independently from winner, confidence and stop receipts."""
    pred, events = r[arm], r[arm + "_steps"]
    require(valid_sequence(pred) and len(events) == len(pred), "Invalid generation length")
    winners = []
    for p, e in enumerate(events):
        y, runner, gap = e["winner"], e["runner"], e["lead"]
        require(token(y) and token(runner) and y != runner and finite(gap)
                and (gap > 0 or (gap == 0 and y < runner)), "Invalid winner or lead")
        stop, conf, member = e["stop"], e["confidence"], e["member"]
        if arm == "zero":
            require(all(x is None for x in (stop, conf, member, e["raw"])), "Invalid disabled read")
            active = False
        else:
            require(finite(conf) and finite(stop) and token(e["raw"]), "Invalid numerical read")
            require(type(member) is bool if arm == "active" else member is None,
                    "Invalid membership receipt")
            active = conf > 0 and (arm == "frozen" or member)
        require(e["active"] is active, "Activation disagrees with address gate")
        require((p == len(events)-1) == (p == 3 or (active and stop > 0)), "Illegal end decision")
        winners.append(y)
    require(winners == pred, "Emissions differ from recorded winners")
    return winners


def check_role(loc, ids, query):
    if loc is None:
        return
    k, rel, values = loc
    pos = [k, rel] + values
    require(all(type(i) is int and 0 <= i < len(ids) for i in pos)
            and len(set(pos)) == len(pos), "Invalid role index")
    require(values == [] if query else 1 <= len(values) <= 4 and
            values == list(range(values[0], values[0] + len(values))), "Invalid value span")


def expected_roles(schedule):
    result = {}
    for case in schedule:
        for rec, query in ([(r, r.get("delete", False)) for r in case["history"]]
                           + [(r, True) for r in case["queries"]]):
            key = query, tuple(rec["ids"])
            loc = [rec["key"], rec["relation"], list(rec["value"])]
            require(result.setdefault(key, loc) == loc, "Ambiguous role labels")
    return result


def symbolic(case, roles):
    """Independent dictionary on the observed parses. No teacher correction."""
    table = {}
    for r in case["history"]:
        ids, delete = r["ids"], r.get("delete", False)
        loc = roles[delete, tuple(ids)]
        if loc is not None:
            k, rel, values = loc
            binding = ids[k], ids[rel]
            if delete:
                table.pop(binding, None)
            else:
                table[binding] = [ids[i] for i in values]
    results = []
    for r in case["queries"]:
        ids = r["ids"]
        loc = roles[True, tuple(ids)]
        results.append(None if loc is None else table.get((ids[loc[0]], ids[loc[1]])))
    return results


def replay_stratum(schedule, data, roles, zero_lookup):
    expected = expected_roles(schedule)
    observed = {}
    for r in roles:
        key = r["query"], tuple(r["ids"])
        require(key in expected and expected[key] == r["expected"] and key not in observed,
                "Role label mismatch or duplicate input")
        check_role(r["predicted"], r["ids"], r["query"])
        observed[key] = r["predicted"]
    require(observed.keys() == expected.keys(), "Incomplete role coverage")
    table = {lane(r): r for r in data}
    require(len(table) == len(data), "Repeated prediction")
    for case in schedule:
        group, task, a = (case[k] for k in ("group", "task", "a"))
        answers = symbolic(case, observed)
        for q, (target, query, ref) in enumerate(zip(case["targets"], case["queries"], answers, strict=True)):
            r = table.pop((group, task, a, q))
            require(r["target"] == target and ref == r["symbolic"], "Target or dictionary mismatch")
            for arm in ARMS:
                check_steps(r, arm)
            prompt = tuple(query["ids"])
            require(zero_lookup.setdefault(prompt, r["zero"]) == r["zero"], "Changed disabled generation")
    require(not table, "Unregistered predictions")


def cross_check(data, report):
    """Second derivation on decoded winners, independent of the live estimator and weights."""
    def winner(row, arm):
        return [e["winner"] for e in row[arm + "_steps"]]

    def check(vector, receipt):
        values = np.asarray(vector, dtype=float)
        require(len(values) == receipt["groups"] and abs(values.mean() - receipt["mean"]) < 1e-12,
                "Recount of group estimate failed")
        if len(values) == 1:
            require(receipt["ci95"] is None, "Unsupported one-group interval")
            return
        indices = np.random.default_rng(210901).integers(len(values), size=(10000, len(values)))
        limits = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
        require(np.allclose(limits, receipt["ci95"], rtol=0, atol=1e-12), "Paired interval mismatch")

    for name in (*TASKS, *(f"load{n}" for n in LOADS)):
        pos = {(r["group"], r["a"], r["q"]): r for r in data
               if r["task"] == name and r["target"] is not None}
        out = report["capacity"][name[4:]] if name.startswith("load") else report["tasks"][name]["all"]
        values, revised = defaultdict(list), defaultdict(list)
        for (g, a, q), r in pos.items():
            y = r["target"]
            flags = [winner(r, k) == y for k in ARMS]
            swapped = winner(pos[g, 1-a, q], "active") == y
            active, frozen, zero = map(int, flags)
            values[g].append([active, frozen, zero, swapped, active-frozen, active-zero, active-swapped])
            if q == 0:
                revised[g].append(active-frozen)
        matrix = np.stack([np.mean(values[g], axis=0) for g in sorted(values)])
        for j, arm in enumerate((*ARMS, "swapped")):
            check(matrix[:, j], out[arm]["exact"])
        for j, arm in enumerate(("frozen", "zero", "swapped"), 4):
            check(matrix[:, j], out["vs_" + arm])
        if name == "reverse":
            check([np.mean(revised[g]) for g in sorted(revised)],
                  report["tasks"][name]["latest"]["vs_frozen"])


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def audit(archive, panels):
    from tasks26 import cases
    manifest = json.loads((panels / "sha256.json").read_bytes())
    rows, language, roles = [lines(archive / name) for name in
                             ("predictions.jsonl.gz", "language.jsonl", "roles.jsonl")]
    data, parses = partition(rows), partition(roles)
    schedules = {}
    disabled = {}
    for split, seed in STRATA:
        if split not in schedules:
            path = panels / (split + ".json")
            raw = path.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == manifest[path.name], "Changed token book")
            book = json.loads(raw)
            require(book["split"] == split, "Panel identifier mismatch")
            schedules[split] = list(cases(book))
        replay_stratum(schedules[split], data[split, seed], parses[split, seed], disabled)
    computed = assess(rows, language, roles)
    for (s, seed), items in data.items():
        cross_check(items, computed["panels"][f"{s}/{seed}"])
    recorded = json.loads((archive / "decision.json").read_bytes())
    require(computed == recorded, "Published decision differs from independent recount")
    return dict(predictions=len(rows), roles=len(roles), language=len(language),
                unique_disabled=len(disabled), primary=computed["pass"],
                capacity=computed["capacity_pass"], forced=computed["forced_pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "results" / "seal")
    parser.add_argument("--panels", type=Path, default=HERE / "panels")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.panels), sort_keys=True))
