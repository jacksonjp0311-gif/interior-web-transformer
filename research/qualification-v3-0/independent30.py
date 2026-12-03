"""Independent Stage 1 audit. Reads only published token books and decision receipts.

The inherited estimator operates on paired context means. An independent
resampling of decoded winner records checks estimated contrasts. Neither path
imports a model, the deployed parser, numerical bank, nor trained coefficients.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from paths30 import HERE
import audit26 as old
from audit26 import estimate, finite, require, token

LOADS = (1, 2, 4, 8, 16, 32, 48, 61)
MAX_ALPHA = 16.
GATES = ("revision_pass", "capacity_pass", "language_pass", "forced_pass")


def parse_record(markers, rec, query):
    """Derive roles from the marker sequence, independently of the attached labels."""
    ids = rec["ids"]
    require(all(map(token, ids)), "Invalid input token")
    matches = []
    for i, (km, rm, vm) in enumerate(markers["fields"]):
        prefix = markers["query" if query else "store"][i]
        n = len(prefix)
        if ids[:n] != prefix or len(ids) < n+5 or {ids[n], ids[n+2]} != {km, rm}:
            continue
        k, r = (n+1, n+3) if ids[n] == km else (n+3, n+1)
        rest = ids[n+4:]
        if query:
            require(rest == [vm], "Invalid READ suffix")
            values = []
        else:
            if rest[0] == markers["today"]:
                require(rest[1:2] == [vm], "Missing marked value")
                values = list(range(n+6, len(ids)))
            else:
                require(rest[0] == vm and rest[-1] == markers["today"], "Bad final marker")
                values = list(range(n+5, len(ids)-1))
            require(1 <= len(values) <= 4, "Invalid STORE length")
        matches.append([k, r, values])
    require(matches == [[rec["key"], rec["relation"], rec["value"]]], "Mislabeled role span")
    k, r, values = matches[0]
    return (ids[k], ids[r]), [ids[j] for j in values]


def latest(markers, case):
    """Apply requested writes and deletions in sequence. Never trust an answer label."""
    table = {}
    for rec in case["history"]:
        delete = rec.get("delete", False)
        key, values = parse_record(markers, rec, delete)
        if delete:
            require(key in table, "Deletion of unknown target")
            del table[key]
        else:
            table[key] = values
    answers = [table.get(parse_record(markers, q, True)[0]) for q in case["queries"]]
    require(answers == case["targets"], "Question and answer schedule disagree")
    return answers


def observed_roles(schedule, roles):
    expected = old.expected_roles(schedule)
    found = {}
    for r in roles:
        key = r["query"], tuple(r["ids"])
        require(key not in found and key in expected and r["expected"] == expected[key],
                "Unexpected role annotation")
        old.check_role(r["predicted"], r["ids"], r["query"])
        found[key] = r["predicted"]
    require(set(found) == set(expected), "Missing role decision")
    return found


def check_active(row):
    """Recompute the hard route and sequence end from inputs to each logged decision."""
    steps = row["active_steps"]
    require(old.valid_sequence(row["active"]) and len(steps) == len(row["active"]),
            "Wrong active output length")
    for p, e in enumerate(steps):
        y, runner, gap = e["winner"], e["runner"], e["lead"]
        require(token(y) and token(runner) and y != runner and finite(gap) and
                (gap > 0 or (gap == 0 and y < runner)), "Invalid unrestricted winner")
        require(y == row["active"][p] and token(e["raw"]), "Incorrect recorded emission")
        g, alpha, delta = e["g"], e["alpha"], e["delta_norm"]
        member, conf, stop = e["member"], e["confidence"], e["stop"]
        require(type(member) is bool and all(map(finite, (g, alpha, delta, conf, stop))),
                "Invalid read scalars")
        require(0 <= g <= 1 and (member or g == 0) and 0 <= alpha <= MAX_ALPHA and delta >= 0,
                "Read strength outside registered bounds")
        on = member and conf > 0 and g >= .5
        require(e["active"] is on and (on or delta == 0), "Read gate mismatch")
        require((p == len(steps)-1) == (p == 3 or (on and stop > 0)), "Illegal stop or prefix")
    require(row["abstain"] is (not steps[0]["active"]), "Abstention mismatch")


def check_panel(book, schedule, rows, roles, disabled):
    """Link each receipt to its query, seen writes and reciprocal physical bank."""
    observed = observed_roles(schedule, roles)
    lookup = {old.lane(r): r for r in rows}
    require(len(lookup) == len(rows), "Duplicate trial")
    observed_keys = set()
    for case in schedule:
        answers = latest(book["markers"], case)
        symbolic = old.symbolic(case, observed)
        group, name, a = (case[k] for k in ("group", "task", "a"))
        for q, (target, prompt, ref) in enumerate(zip(answers, case["queries"], symbolic, strict=True)):
            key = group, name, a, q
            require(key not in observed_keys and key in lookup, "Missing or repeated question")
            observed_keys.add(key)
            row = lookup[key]
            require(row["query"] == prompt["ids"] and row["target"] == target and
                    row["symbolic"] == ref, "Question, target or dictionary mismatch")
            require(row["empty_verified"] is True, "Unverified empty-bank parity")
            check_active(row)
            for arm in ("frozen", "zero"):
                old.check_steps(row, arm)
            require(disabled.setdefault(tuple(prompt["ids"]), row["zero"]) == row["zero"],
                    "Inconsistent disabled prediction")
            donor = lookup.get((group, name, 1-a, q))
            require(donor is not None and donor["query"] == row["query"], "Non-reciprocal swap")
            if target is None:
                require(name in ("delete","absent") and q == 0, "Missing positive target")
            else:
                require(old.valid_sequence(target) and target != donor["target"],
                        "Non-contrasting donor")
    expected = {(g, t, a, q) for g, t, a, q in old.grid() if not t.startswith("load")}
    expected.update((0, f"load{n}", a, q) for n in LOADS for a in (0, 1) for q in range(n))
    require(set(lookup) == observed_keys == expected, "Incomplete or extra grid cells")
    # Unassisted traces remain in the raw file after abstention. They are
    # useful for missing-key parity, but cannot earn positive recall credit.
    def answer(r):
        return None if r["abstain"] and r["target"] is not None else r["active"]
    return [dict(r, active=answer(r), swapped=answer(lookup[g, t, 1-a, q]))
            for (g, t, a, q), r in sorted(lookup.items())]


def language_summary(book, records, positives):
    """Use pointwise prompt bootstrap differences on the same 32 prose residuals."""
    data = sorted(records, key=lambda r: r["index"])
    require(len(book["language"]) == 32 and [r["index"] for r in data] == list(range(32)),
            "Incomplete prompt grid")
    for i, r in enumerate(data):
        require(r.get("arm", "active") == "active" and r["ids"] == book["language"][i]["ids"],
                "Language question or target mismatch")
        require(all(finite(r[k]) and r[k] >= 0 for k in
                    ("base", "fresh", "full", "forced", "kl", "peak_logit_change", "force_gain",
                     "stress_delta_norm", "calibrated_loss", "calibrated_kl")), "Invalid language score")
        require(all(type(r[k]) is bool for k in ("routed", "injected", "changed_top"))
                and r["force_gain"] <= MAX_ALPHA, "Bad injection metadata")
        key = (i % 24)//2, i % 2
        require((r["donor_group"], r["donor_a"]) == key, "Mismatched stress donor")
        donor = positives[key]
        require(abs(donor["active_steps"][0]["alpha"]-r["force_gain"]) <= 1e-5,
                "Unmatched forced injection strength")
    report = {k: estimate([r[k]-r["base"] for r in data])
              for k in ("fresh", "full", "forced", "calibrated_loss")}
    for k in ("kl", "peak_logit_change", "calibrated_kl", "force_gain"):
        report[k] = estimate([r[k] for r in data])
    report.update(n=len(data), injected=sum(r["injected"] for r in data),
                  changed_residuals=sum(r["stress_delta_norm"] > 0 for r in data),
                  mean_stress_delta_norm=sum(r["stress_delta_norm"] for r in data)/len(data),
                  routed=sum(r["routed"] for r in data), changed_top=sum(r["changed_top"] for r in data),
                  parity=all(r["fresh"] == r["base"] for r in data))
    report["pass"] = (report["parity"] and report["routed"] == 0 and
                      all(report[k]["ci95"][1] <= .25 for k in ("fresh", "full")))
    report["forced_pass"] = (all(r["injected"] and r["force_gain"] > 0 and
                                 r["stress_delta_norm"] > 0 for r in data)
                             and report["forced"]["ci95"][1] <= .25)
    return report


def verify_estimates(rs, stats):
    """Decode the winner fields again and independently redraw the cluster intervals."""
    by_id = {old.lane(r): r for r in rs}
    by_group = defaultdict(list)
    for (group, task, a, q), r in by_id.items():
        def hit(arm, source):
            if arm == "active" and not source["active_steps"][0]["active"]:
                return 0
            return int([e["winner"] for e in source[arm+"_steps"]] == r["target"])
        active, frozen, empty = (hit(arm, r) for arm in old.ARMS)
        swapped = hit("active", by_id[group, task, 1-a, q])
        by_group[group].append([active, frozen, empty, swapped,
                                active-frozen, active-empty, active-swapped])
    matrix = np.array([np.mean(items, axis=0) for _, items in sorted(by_group.items())])
    summaries = [stats[k]["exact"] for k in (*old.ARMS, "swapped")]
    summaries += [stats["vs_"+k] for k in ("frozen", "zero", "swapped")]
    require(all(s["groups"] == len(matrix) for s in summaries), "Wrong independent group count")
    require(np.allclose(matrix.mean(0), [s["mean"] for s in summaries], rtol=0, atol=1e-12),
            "Independent winner recount failed")
    if len(matrix) == 1:
        require(all(s["ci95"] is None for s in summaries), "One background cannot give a cluster CI")
        return
    draws = np.random.default_rng(210901).integers(len(matrix), size=(10000, len(matrix)))
    limits = np.percentile(matrix[draws].mean(1), [2.5, 97.5], axis=0).T
    require(np.allclose(limits, [s["ci95"] for s in summaries], rtol=0, atol=1e-12),
            "Independent paired intervals failed")


def stratum(book, schedule, rows, roles, language, disabled):
    verified = check_panel(book, schedule, rows, roles, disabled)
    groups = defaultdict(list)
    for r in verified:
        groups[r["task"]].append(r)
    reverse = {(r["group"], r["a"], r["q"]): r for r in groups["reverse"]}
    tasks = {}
    for name in old.TASKS:
        records = groups[name]
        summary = old.task_summary(name, records, reverse)
        valid = [r for r in records if r["target"] is not None]
        verify_estimates(valid, summary["all"])
        if "latest" in summary:
            verify_estimates([r for r in valid if r["q"] == 0], summary["latest"])
        if "routing" in summary:
            missing = [r for r in records if r["target"] is None]
            summary["abstain"] = estimate(old.clustered(missing, lambda r: int(r["abstain"])))
            summary["checks"]["abstain"] = summary["abstain"]["mean"] >= .95
            summary["pass"] = all(summary["checks"].values())
        tasks[name] = summary
    capacity = {}
    for n in LOADS:
        records = groups[f"load{n}"]
        summary = old.summarize(records)
        verify_estimates(records, summary)
        summary["pass"] = summary["active"]["exact"]["mean"] >= .9
        capacity[str(n)] = summary
    parsing = old.structure(roles)
    ordinary = language_summary(book, language, {(g,a): r for (g,a,q),r in reverse.items() if q == 0})
    result = dict(tasks=tasks, capacity=capacity, roles=parsing, language=ordinary,
                  revision_pass=parsing["pass"] and all(v["pass"] for v in tasks.values()),
                  capacity_pass=all(v["pass"] for v in capacity.values()),
                  language_pass=ordinary["pass"], forced_pass=ordinary["forced_pass"])
    result["pass"] = all(result[k] for k in GATES)
    return result


def stress(directory, panels):
    """Verify rejection, quarantine, negative probes and recovery on fresh panels."""
    from panels26 import record
    from plan30 import cases
    panels = Path(panels)
    digests = json.loads((panels / "sha256.json").read_bytes())
    data = old.partition(old.lines(Path(directory) / "rejections.jsonl"))
    reports = {}
    for (split, seed), rows in data.items():
        path = panels / (split+".json")
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == digests[path.name], "Stress panel changed")
        book = json.loads(raw)
        require(book["split"] == split and len(book["groups"]) == 12, "Unexpected stress panel")
        donors = {c["group"]: c for c in cases(book) if c["task"] == "reverse" and c["a"] == 0}
        by_id = {(r["group"], r["kind"]): r for r in rows}
        require(len(by_id) == len(rows), "Duplicate stress trial")
        outcomes = defaultdict(list)
        for j, g in enumerate(book["groups"]):
            require(j == g["group"], "Noncanonical context group")
            donor = donors[j]
            first, other = [r["ids"] for r in donor["queries"]]
            k, rel, variant = g["K"], g["R"], g["variant"]
            overlong = (g["A"]*5)[:5]
            old_record = record(book, k, rel, overlong[:4], variant)
            pos = old_record["value"][-1]+1
            invalid = old_record["ids"][:pos]+overlong[4:]+old_record["ids"][pos:]
            require(invalid == g["invalid"], "Negative STORE does not have the registered fifth token")
            targets = latest(book["markers"], donor)
            restored = record(book, k, rel, g["A"], variant)
            expected = latest(book["markers"], dict(donor, history=donor["history"]+[restored],
                                                       targets=[g["A"], targets[1]]))[0]
            goals = {"rejected": (first, None), "unrelated": (other, targets[1]),
                     "recovered": (first, expected), "ambiguous": (g["ambiguous"], None),
                     "irrelevant": (g["irrelevant"], None),
                     "wrong_relation": (record(book, k, g["T"], (), variant)["ids"], None)}
            events = []
            for name, (query, target) in goals.items():
                r = by_id.pop((j, name), None)
                require(r is not None and r["query"] == query and r["target"] == target and
                        r["invalid"] == invalid, "Missing or mislinked stress question, write or answer")
                check_active(r)
                events.append((r["rejection"], r["bank_unchanged"]))
                if target is None:
                    ok = r["abstain"] and not any(e["active"] for e in r["active_steps"])
                    if name == "rejected":
                        ok &= all(e["status"] == "quarantined" and not e["member"]
                                  for e in r["active_steps"])
                else:
                    ok = not r["abstain"] and r["active"] == target
                outcomes[name].append(int(ok))
                if name == "recovered":
                    outcomes["restore_ok"].append(int(r["restore"] == "ok"))
            outcomes["selector_rejected"].append(int(all(s == "selector" for s, _ in events)))
            outcomes["bank_unchanged"].append(int(all(b is True for _, b in events)))
        require(not by_id, "Unexpected stress question")
        report = {}
        for name, values in outcomes.items():
            floor = .9 if name in ("unrelated", "recovered") else (
                .95 if name in ("ambiguous", "irrelevant", "wrong_relation") else 1.)
            effect = estimate(values)
            report[name] = dict(n=len(values), hits=sum(values), floor=floor,
                                **effect, **{"pass": effect["mean"] >= floor})
        report["pass"] = all(v["pass"] for v in report.values())
        reports[f"{split}/{seed}"] = report
    return {"pass": all(r["pass"] for r in reports.values()), "panels": reports}


def audit(directory, panels):
    """Recompute eligibility from the original receipts. Does not read a decision file."""
    from plan30 import cases
    directory, panels = Path(directory), Path(panels)
    manifest = json.loads((panels / "sha256.json").read_bytes())
    records, role_log, prose = (old.lines(directory / name) for name in
                                ("predictions.jsonl.gz", "roles.jsonl", "language.jsonl"))
    data, roles, language = map(old.partition, (records, role_log, prose))
    reports, cache, disabled = {}, {}, {}
    for split, seed in old.STRATA:
        if split not in cache:
            path = panels / (split+".json")
            raw = path.read_bytes()
            require(sha256(raw).hexdigest() == manifest[path.name], "Changed token book")
            book = json.loads(raw)
            require(book["split"] == split, "Unexpected panel ID")
            cache[split] = book, list(cases(book))
        label = split, seed
        reports[f"{split}/{seed}"] = stratum(*cache[split], data[label], roles[label],
                                             language[label], disabled)
    result = dict(panels=reports, predictions=len(records), roles=len(role_log),
                  language=len(prose), unique_disabled=len(disabled))
    for key in GATES:
        result[key] = all(r[key] for r in reports.values())
    result["pass"] = all(result[k] for k in GATES)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "results" / "seal")
    parser.add_argument("--panels", type=Path, default=HERE / "panels")
    args = parser.parse_args()
    report = audit(args.directory, args.panels)
    print(json.dumps({k: v for k, v in report.items() if k != "panels"}, sort_keys=True))
