"""Bounded structural termination, ordered-load diagnostics and historical recount.

Only stop_signal is on the active read path. All plans and labels stay offline.
"""
import gzip
import json
from math import isfinite
from paths32 import V31
from panels26 import record

LENGTHS = {8: (1, 3, 4), 32: (1, 3, 4, 2)*3+(2,), 61: (1, 3, 4, 2)*6+(1,)}


def stop_signal(memory, query, p, member, raw_end):
    """Use only the frozen Memory.read validity result for the next ordinal.

    member is the result for *this* ordinal on this stream. Calls are serial.
    Retain raw_end in the caller's receipt for the signed-channel comparison.
    Never copy the next value into generation or preserve it between calls.
    """
    if not member:
        return 0.
    if type(p) is not int or not 0 <= p < 3:
        return 1.
    _, _, confidence, next_member, status = memory.read(query, p+1)
    return -1. if status == "ok" and next_member and confidence > 0 else 1.


def ordered_cases(book):
    """Match two donor assignments on identical queries and ordinal counts."""
    pool = book["competitors"]
    if len(pool) != 61 or len({c["A"][0] for c in pool}) != 61:
        raise ValueError("Require 61 distinct singleton codes")
    for load, lengths in LENGTHS.items():
        for a in (0, 1):
            history, queries, targets = [], [], []
            offset = 0
            for j, n in enumerate(lengths):
                c = pool[j]
                y = [pool[(offset + i + 23*a) % 61]["A"][0] for i in range(n)]
                if n >= 3:
                    y[-2] = y[0]  # repeated token
                if n > 1 and j % 2:
                    y[0] = pool[offset]["A"][0]  # matched prefix across assignments
                history.append(record(book, c["K"], c["R"], y, c["variant"]))
                queries.append(record(book, c["K"], c["R"], (), c["variant"] ^ 7))
                targets.append(y)
                offset += n
            yield dict(group=0, task="ordered"+str(load), a=a, history=history,
                       queries=queries, targets=targets)


def _require(test, message):
    if not test:
        raise ValueError(message)


def ordered_summary(book, rows):
    """Rescore a single panel, seed and arm. The shared pool is one context."""
    expected = {(c["task"], c["a"], j): (x["ids"], y)
                for c in ordered_cases(book)
                for j, (x, y) in enumerate(zip(c["queries"], c["targets"], strict=True))}
    data = {}
    seeds = set()
    for row in rows:
        key = row["task"], row["a"], row["q"]
        _require(key in expected and key not in data and row["group"] == 0 and
                 row["split"] == book["split"], "Unmatched ordered-load observation")
        seeds.add(row["seed"])
        q, y = expected[key]
        _require(row["query"] == q and row["target"] == y, "Wrong ordered question or label")
        steps = row["active_steps"]
        _require(1 <= len(steps) <= 4 and row["active"] == [s["winner"] for s in steps]
                 and row["abstain"] == (not steps[0]["active"]), "Invalid ordered emissions")
        for i, s in enumerate(steps):
            _require(isfinite(s["stop"]) and (not s["active"] or s["member"]) and
                     ((i == len(steps)-1) == (i == 3 or (s["active"] and s["stop"] > 0))),
                     "Invalid ordered termination")
        _require(row["empty_verified"] and row["reset_verified"] and row["reset"] == row["zero"],
                 "Ordered reset parity mismatch")
        data[key] = row
    _require(data.keys() == expected.keys() and len(seeds) == 1, "Incomplete or mixed ordered panel")

    def hits(row, y):
        return int(not row["abstain"] and row["active"] == y)

    def describe(keys):
        stats = dict(n=len(keys), exact=0, signed_at_target=0, cap_only=0, premature=0,
                     overrun=0, swapped=0, empty=0, reset=0, raw=0)
        for k in keys:
            task, a, j = k
            r = data[k]
            y, steps = r["target"], r["active_steps"]
            donor = data[task, 1-a, j]
            _require(donor["query"] == r["query"] and donor["target"] != y, "Invalid ordered swap")
            stats["exact"] += hits(r, y)
            stats["swapped"] += hits(donor, y)
            stats["empty"] += int(r["zero"] == y)
            stats["reset"] += int(r["reset"] == y)
            stats["raw"] += int([s["raw"] for s in steps] == y)
            stop = steps[-1]["active"] and steps[-1]["stop"] > 0
            stats["signed_at_target"] += int(stop and len(steps) == len(y))
            stats["cap_only"] += int(not stop and len(steps) == 4)
            stats["premature"] += int(len(steps) < len(y))
            stats["overrun"] += int(len(steps) > len(y))
        return stats

    out = {}
    for load, lengths in LENGTHS.items():
        keys = [k for k in data if k[0] == "ordered"+str(load)]
        out[str(load)] = dict(describe(keys), facts=len(lengths), slots=load, contexts=1,
            by_length={str(n): describe([k for k in keys if len(data[k]["target"]) == n])
                       for n in sorted(set(lengths))})
    return out


def archive_report():
    """Rebuild v3.1 singleton outcomes and signed-channel decomposition from raw logs."""
    root = V31/"results/seal"
    seen = {}
    report = {}
    panels = {s: json.loads((V31/"panels"/(s+".json")).read_bytes()) for s in ("A", "B")}
    expected = {(s, t, a, q) for s in panels for t in (201, 202) for a in (0, 1) for q in range(61)}
    for arm in ("v26", "v30"):
        with (root/arm/"transactions.jsonl").open(encoding="utf8") as f:
            tx = [x for x in map(json.loads, f) if x["task"] == "load61"]
        _require(len(tx) == 8 and {(x["split"], x["seed"], x["a"]) for x in tx} ==
                 {k[:3] for k in expected}, "Historical transaction coverage")
        _require(all(x["writes"] == [["ok", i, i] for i in range(1, 62)] for x in tx),
                 "Historical occupancy differs")
        observations = {}
        exact = first = raw = 0
        errors = []
        with gzip.open(root/arm/"predictions.jsonl.gz", "rt", encoding="utf8") as f:
            for r in map(json.loads, f):
                if r["task"] != "load61":
                    continue
                key = (r["split"], r["seed"], r["a"], r["q"])
                _require(key in expected and key not in observations, "Historical query mismatch")
                s, seed, a, j = key
                b = panels[s]
                c = b["competitors"][j]
                q = record(b, c["K"], c["R"], (), c["variant"] ^ 7)["ids"]
                y = b["competitors"][(j+a) % 61]["A"]
                trace = r["active_steps"]
                h = trace[0]
                _require(r["query"] == q and r["target"] == y and len(y) == 1 and
                         r["active"] == [x["winner"] for x in trace] and
                         h["member"] and h["active"] and h["status"] == "ok", "Invalid first read")
                observations[key] = (h["stop"], h["confidence"], h["raw"], len(trace))
                exact += int(r["active"] == y)
                first += int(h["winner"] == y[0])
                raw += int(h["raw"] == y[0])
                if h["stop"] > 0:
                    _require(len(trace) == 1, "Incorrect early stop")
                    continue
                _require(len(trace) == 4 and all(not x["member"] and not x["active"] and
                         x["status"] == "missing" for x in trace[1:]), "Unexpected continuation")
                own = 1.-h["confidence"]
                errors.append(dict(key=list(key), signed=h["stop"], self_term=own,
                                   cross_term=h["stop"]-own, first_correct=h["winner"] == y[0]))
        _require(observations.keys() == expected, "Incomplete archive")
        if seen:
            _require(observations == seen, "Reader-specific input or stop differences")
        seen = observations
        report[arm] = dict(n=len(expected), exact=exact, first=first, raw_first=raw, errors=errors,
                           distinct_affected_addresses=len({(x["key"][0],x["key"][1],x["key"][3])
                                                            for x in errors}))
    return report


if __name__ == "__main__":
    print(json.dumps(archive_report(), indent=2, allow_nan=False))
