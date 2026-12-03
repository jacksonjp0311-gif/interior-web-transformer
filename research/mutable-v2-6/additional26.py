"""Portable secondary recount. No inference runtime or numerical bank is imported.

Run after the primary audit on the closed archive. The order, policy and history
controls are descriptive. The grammar and two-hop thresholds are preregistered.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

from audit26 import (ARMS, STRATA, check_steps, clustered, estimate, lines, partition,
                     require, symbolic, valid_sequence)
from tasks26 import cases, challenge_cases


METHODS = (*ARMS, "symbolic")
STATE_BYTES = 515636
WRITE_STATUS = {"ok", "selector", "span", "invalid", "ambiguous", "corrupt", "full"}


def load_panel(panels, name):
    data = (panels / (name + ".json")).read_bytes()
    hashes = json.loads((panels / "sha256.json").read_bytes())
    require(hashlib.sha256(data).hexdigest() == hashes[name + ".json"], "Panel digest mismatch")
    book = json.loads(data)
    require(book["split"] == name and len(book["groups"]) == (8 if name.startswith("extra") else 12),
            "Wrong supplemental panel")
    return book


def index(rows, fields):
    table = {tuple(r[k] for k in fields): r for r in rows}
    require(len(table) == len(rows), "Duplicate supplemental lane")
    return table


def take(table, key):
    require(key in table, "Missing supplemental lane")
    return table.pop(key)


def rates(rows, arm):
    return dict(n=len(rows), exact=sum(r[arm] == r["target"] for r in rows),
                prefix=sum((r[arm] or [])[:len(r["target"])] == r["target"] for r in rows),
                rate=estimate(clustered(rows, lambda r: int(r[arm] == r["target"]))))


def gain(rows, baseline, prefix=False):
    def delta(r):
        y = r["target"]
        def hit(name):
            output = r[name] or []
            return int((output[:len(y)] if prefix else output) == y)
        return hit("active") - hit(baseline)
    return estimate(clustered(rows, delta))


def order_only(book, rows, role_rows, primary):
    observed = {(r["query"], tuple(r["ids"])): r["predicted"] for r in role_rows}
    table = index(rows, ("group", "task", "a", "q"))
    multisets = {}
    joint = Counter()
    by_group = {}
    for c in cases(book, order_only=True):
        g, a = c["group"], c["a"]
        chunks = [tuple(item["ids"]) for item in c["history"]]
        if a == 0:
            multisets[g] = chunks
        else:
            require(chunks == [multisets[g][i] for i in (0, 2, 1)] and chunks[1] != chunks[2],
                    "Order-only histories do not reverse the same conflict")
        ref = symbolic(c, observed)
        pair = []
        for q, target in enumerate(c["targets"]):
            r = take(table, (g, "order", a, q))
            original = primary[g, "reverse", a, q]
            require(r["target"] == target and ref[q] == r["symbolic"], "Order label or dictionary mismatch")
            require(r["empty_verified"] is True and r["zero"] == original["zero"], "Order reset mismatch")
            for arm in ARMS:
                check_steps(r, arm)
            pair.append(r)
        for arm in METHODS:
            joint[arm] += int(all(r[arm] == r["target"] for r in pair))
        by_group[g, a] = pair[0]
    require(not table and len(by_group) == 24, "Incomplete order panel")
    latest = [r for r in rows if r["q"] == 0]
    result = {name: {arm: rates(items, arm) for arm in METHODS}
              for name, items in (("latest", latest), ("unchanged", [r for r in rows if r["q"] == 1]),
                                  ("all", rows))}
    result["latest_gain_vs_frozen"] = gain(latest, "frozen")
    result["joint"] = {arm: dict(n=len(by_group), exact=joint[arm]) for arm in METHODS}
    # Reversals must change the revised answer, while the unrelated target is fixed.
    result["both_orders"] = {arm: dict(n=12, exact=sum(
        all(by_group[g, a][arm] == by_group[g, a]["target"] for a in (0, 1)) for g in range(12)))
                             for arm in METHODS}
    return result


def check_writes(events):
    n = facts = 0
    for status, slots, count in events:
        require(status in WRITE_STATUS and type(slots) is int and type(count) is int
                and 0 <= count <= slots <= 61 and slots <= 4*count, "Invalid transaction receipt")
        if status == "ok":
            require(0 <= count-facts <= 1 and -3 <= slots-n <= 4, "Impossible append or replace")
        else:
            require((slots, count) == (n, facts), "Rejected write changed allocation")
        n, facts = slots, count
    return n, facts


def policy(book, row):
    # Reproduce saturation26.requests without importing any PyTorch code.
    stream = [c["A"] for c in book["competitors"]]
    stream.extend(g["A"][:1] for g in book["groups"] for _ in ("K", "J", "absent"))
    events, targets = row["writes"], row["targets"]
    require(len(events) == len(targets) <= len(stream) and targets == stream[:len(events)],
            "Unexpected saturation schedule")
    n, facts = check_writes(events)
    require(n == 61 and events[-1][0] == "full" and events[-2][1] == 61
            and not any(e[0] == "full" and e[1] == 61 for e in events[:-1]), "Missing full-bank challenge")
    accepted = [i for i, event in enumerate(events) if event[0] == "ok"]
    result = dict(attempts=len(events), admitted=len(accepted), prior_slots=n, prior_facts=facts,
                  statuses=dict(Counter(e[0] for e in events)))
    for label in ("reject", "fifo"):
        branch = row[label]
        geom = branch["geometry"]
        require(geom["bytes"] == STATE_BYTES and 0 < geom["facts"] <= geom["n"] <= 61
                and geom["n"] <= 4*geom["facts"], "Policy geometry or allocation mismatch")
        if label == "reject":
            require((geom["n"], geom["facts"]) == (n, facts), "Rejection altered occupancy")
        points = []
        for target, pred, log in zip(targets, branch["predictions"], branch["steps"], strict=True):
            check_steps(dict(active=pred, active_steps=log), "active")
            points.append(dict(exact=pred == target, prefix=pred[:len(target)] == target,
                               member=log[0]["member"], active=log[0]["active"],
                               any_activation=any(s["active"] for s in log)))
        def summarize(ix):
            return dict(n=len(ix), **{k: sum(points[i][k] for i in ix) for k in points[0]})
        result[label] = dict(slots=geom["n"], facts=geom["facts"],
                             prior=summarize(accepted), oldest=points[accepted[0]], new=points[-1],
                             prior_attempts=summarize(range(len(points)-1)),
                             all_attempts=summarize(range(len(points))))
    return result


def matched_history(book, refs, primary):
    ref = index(refs, ("group", "task", "a", "q"))
    out = {}
    for task, count in (("reverse", 4), ("delay32", 1)):
        rows = []
        for c in cases(book):
            if c["task"] != task or c["group"] >= count:
                continue
            size = 4*sum(len(rec["ids"]) for rec in c["history"])
            for q, y in enumerate(c["targets"]):
                key = (c["group"], task, c["a"], q)
                r = take(ref, key)
                require(r["history_bytes"] == size and size+8 <= r["ring_bytes"] == STATE_BYTES,
                        "History allocation mismatch")
                require(r["intact"] == r["replay"] and valid_sequence(r["intact"])
                        and len(r["intact"]) == 4, "Invalid four-token baseline")
                m = primary[key]
                require(y == r["target"] == m["target"], "Unmatched history target")
                for arm in ARMS:
                    check_steps(m, arm)
                rows.append(dict(r, **{k: m[k] for k in METHODS}))
        require(len(rows) == 4*count, "Incomplete history comparison")
        cell = {arm: rates(rows, arm) for arm in (*METHODS, "intact", "replay")}
        cell.update(active_minus_intact=gain(rows, "intact"),
                    prefix_gain=gain(rows, "intact", prefix=True),
                    min_history_bytes=min(r["history_bytes"] for r in rows),
                    max_history_bytes=max(r["history_bytes"] for r in rows))
        out[task] = cell
    require(not ref, "Unexpected history lanes")
    return out


def conditional(book, records):
    pending = index(records, ("group", "task", "a"))
    groups = {"grammar": [], "compose": []}
    for c in challenge_cases(book):
        task, g = c["task"], c["group"]
        r = take(pending, (g, task, c["a"]))
        require(r["targets"] == c["targets"] and len(r["writes"]) == len(c["history"]),
                "Invalid challenge target or history")
        check_writes(r["writes"])
        require(("second" in r) == ("second_steps" in r) == (task == "compose"),
                "Missing or unexpected second hop")
        hits = {"group": g}
        for name, target in zip(("first", "second") if task == "compose" else ("first",),
                                c["targets"], strict=True):
            seq = check_steps(dict(active=r[name], active_steps=r[name + "_steps"]), "active")
            hits[name] = int(seq == target)
        hits["exact"] = int(hits["first"] and hits.get("second", 1))
        groups[task].append(hits)
    require(not pending and all(len(v) == 16 for v in groups.values()), "Challenge grid mismatch")
    result = {}
    for task, rows in groups.items():
        cell = dict(n=len(rows), exact=sum(r["exact"] for r in rows),
                    rate=estimate(clustered(rows, lambda r: r["exact"])))
        for name in ("first", "second") if task == "compose" else ("first",):
            cell[name] = dict(n=len(rows), exact=sum(r[name] for r in rows),
                              rate=estimate(clustered(rows, lambda r: r[name])))
        cell["pass"] = 5*cell["exact"] >= 4*cell["n"]
        result[task] = cell
    return result


def supplemental(directory, panels, eligible):
    """Read an already closed archive. Verify an independent primary pass first."""
    directory, panels = Path(directory), Path(panels)
    require(type(eligible) is bool, "Primary eligibility must be explicit")
    primary, roles, orders, policies = [partition(lines(directory / f)) for f in
        ("predictions.jsonl.gz", "roles.jsonl", "order.jsonl", "policy.jsonl")]
    refs = lines(directory / "references.jsonl")
    require(len(refs) == 40 and {r["split"] for r in refs} == {"A", "B"}, "Unexpected references")
    result = dict(order={}, policy={}, references={}, challenge={}, challenge_rows=0, challenge_pass=False,
                  challenge_status="blocked" if not eligible else "measured")
    for split, seed in STRATA:
        k = split, seed
        name = f"{split}/{seed}"
        book = load_panel(panels, split)
        raw = index(primary[k], ("group", "task", "a", "q"))
        result["order"][name] = order_only(book, orders[k], roles[k], raw)
        require(len(policies[k]) == 1, "Missing or repeated policy case")
        result["policy"][name] = policy(book, policies[k][0])
        result["references"][name] = matched_history(book, [r for r in refs if r["split"] == split], raw)
    path = directory / "challenge.jsonl"
    require(path.is_file() == eligible, "Challenge presence inconsistent with primary decision")
    if eligible:
        extra = lines(path)
        require(len(extra) == 128, "Incorrect challenge row count")
        for split, seed in STRATA:
            name = "extra" + split
            subset = [r for r in extra if (r["split"], r["seed"]) == (name, seed)]
            result["challenge"][f"{name}/{seed}"] = conditional(load_panel(panels, name), subset)
        result["challenge_rows"] = len(extra)
        result["challenge_pass"] = all(t["pass"] for panel in result["challenge"].values()
                                       for t in panel.values())
    result["scope"] = [
        "The primary audit supplies eligibility. Intervals resample whole groups within panel and seed.",
        "History controls are shared across seeds and replay shares the intact forward. Count each reference once.",
        "Prior policy rates use previously accepted attempts. Prior attempts also include selector misses.",
        "Membership and active are first-step flags. A single saturated bank has no row-based uncertainty.",
        "Recorded outputs cannot prove transaction byte identity, equality of replay inputs, or the actual second-hop prompt.",
        "Those checks also rely on the registered worker and the numerical fixture tests.",
    ]
    return result
