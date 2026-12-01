"""Write one JSON object per complete twin, including margins in each score scale."""

import argparse
import json
from pathlib import Path


def decision(difference):
    return 1.0 if difference > 0 else 0.0 if difference < 0 else 0.5


def metrics(first, second, a, b):
    margin_a = first["a"] - first["b"]
    margin_b = second["a"] - second["b"]
    result = {
        "margin": (margin_a - margin_b) / 2,
        "balanced_two_choice": (decision(margin_a) + decision(-margin_b)) / 2,
        "hits_32_of_2": int(first["c"] == a) + int(second["c"] == b),
    }
    if "v" in first:
        result["hits_full_of_2"] = int(first["v"] == a) + int(second["v"] == b)
    return result


def pair_rows(rows):
    by_id = {r["trial_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate trial ID")
    for i in sorted(by_id):
        x = by_id[i]
        y = by_id[x["donor_trial_id"]]
        if y["donor_trial_id"] != i or {x["lane"], y["lane"]} != {0, 1}:
            raise ValueError("Incomplete twin")
        if x["lane"] == 1:
            continue
        if any(x[k] != y[k] for k in ("context_id", "domain", "replicate")):
            raise ValueError("Twin identities differ")
        a, b = x["cue_id"], y["cue_id"]
        out = {k: x[k] for k in ("replicate", "context_id", "domain")}
        out.update(trial_ids=[i, y["trial_id"]], cue_ids=[a, b], bank={}, native={})
        for stage, snapshot in x["bank"].items():
            twin = y["bank"][stage]
            if snapshot["D"] != twin["D"]:
                raise ValueError("Twin bank distance mismatch")
            record = {"D": snapshot["D"]}
            for reader, conditions in snapshot.items():
                if reader != "D":
                    record[reader] = {arm: metrics(pred, twin[reader][arm], a, b)
                                      for arm, pred in conditions.items()}
            out["bank"][stage] = record
        out["native"] = {arm: metrics(pred, y["native"][arm], a, b)
                         for arm, pred in x["native"].items()}
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_bytes().splitlines()]
    for pair in pair_rows(rows):
        print(json.dumps(pair, allow_nan=False, separators=(",", ":")))
