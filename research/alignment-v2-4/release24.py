"""Supplementary checks on the closed v2.4 archive. No model, selection or training."""
from collections import Counter
import gzip
import json
from pathlib import Path

from archive24 import check

ROOT = Path(__file__).resolve().parent


def decision(primary, extension):
    if primary == "HOLD":
        return "HOLD"
    if primary != "FULL" or extension.get("status") != "complete":
        return "INCOMPLETE"
    if extension.get("qualified") is True:
        return "FULL"
    return "PARTIAL" if extension.get("qualified") is False else "INCOMPLETE"


def tokens(obj):
    if isinstance(obj, dict):
        yield from tokens(list(obj.values()))
    elif isinstance(obj, list):
        for item in obj:
            yield from tokens(item)
    elif isinstance(obj, int):
        yield obj


def selectors(g, assignment):
    spec = g["extension"]["position"]
    key = g["questions"][0][1]
    fact = spec["facts"][str(assignment)]
    unchanged_key = fact[1] == key and spec["query"][1] == key
    unchanged_value = fact[-1] == spec["targets"][assignment][0]
    return ("same" if unchanged_key else "moved") + "_key/" + ("same" if unchanged_value else "moved") + "_value"


def audit():
    primary = check()["decision"]
    results = ROOT/"results"
    read = lambda f: json.loads(f.read_bytes())
    summary = read(results/"seal_recount.json")
    if summary["decision"] != primary or summary["extension"]["qualified"] != read(results/"seal/extension.json")["qualified"]:
        raise ValueError("Recount mismatch")
    books = {s:read(ROOT/"panels"/(s+".json")) for s in ("train","dev","A","B")}
    seen = set()
    for split in ("train","dev"):
        for g in books[split]["groups"]:
            for k in ("facts","competing","unrelated","questions","candidates"):
                seen.update(tokens(g[k]))
        seen.update(tokens(books[split]["language"]))
    target_ids = [t for s in ("A","B") for g in books[s]["groups"] for t in g["values"][:2]]
    if len(set(target_ids)) != 96 or set(target_ids) & seen:
        raise ValueError("Target overlap")
    grid = {}
    with (results/"seal/extended_predictions.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads,f):
            if row["bank"] != "correct":
                continue
            g = books[row["split"]]["groups"][row["group"]]
            a = row["assignment"]
            task = row["task"]
            target = g["extension"][task]["targets"][a]
            if target != row["target"] or row["exact"] != (target == row["generated"]):
                raise ValueError("Inconsistent extension label or hit")
            name = selectors(g,a) if task == "position" else "two_token"
            z = grid.setdefault(name,Counter())
            z["n"] += 1
            z["exact"] += row["exact"]
            if task == "two_token":
                z["repeated_item"] += row["generated"] == [target[1],target[1]]
    if sum(z["n"] for z in grid.values()) != 128:
        raise ValueError("Incomplete extensions")
    counts = {}
    with gzip.open(results/"seal/qualification.jsonl.gz","rt",encoding="utf8") as f:
        for row in map(json.loads,f):
            if row["type"] not in ("trial","reference"):
                continue
            name = row["model"].split(".")[0] if row["type"]=="trial" else "reference"
            z = counts.setdefault(name,Counter())
            z["n"] += 1
            for bank, score in row["scores"].items():
                z[bank] += score["winner"] == row["target"]
                z[bank+"_restricted"] += score["restricted_winner"] == row["target"]
    return dict(release=decision(primary,summary["extension"]),primary=primary,distinct_targets=96,
                overlap_with_fit_inputs=0,correct_bank_extension=grid,primary_counts=counts)


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
