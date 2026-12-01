"""Independently check the completed v1 archive using only the standard library."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTRASTS = (
    ("embed", None), ("embed", "embed_swapped"), ("embed", "embed_zero"),
    ("native", "native_swapped"), ("native", "native_zero"), ("delta", "delta_swapped"),
    ("template", "template_swapped"), ("template_at_write", "template_at_write_swapped"),
    ("full", "untouched"), ("oracle", "full"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_pair_interval(groups, field, arm, control):
    """Discrete percentiles of the full within-replication cluster bootstrap law."""
    distribution = {0: 1}
    for rows in groups:
        pair_scores = defaultdict(int)
        for row in rows:
            winners = row["scores"]
            difference = int(winners[arm][field] == row["cue_id"])
            if control is not None:
                difference -= int(winners[control][field] == row["cue_id"])
            pair_scores[row["pair_id"]] += difference
        outcomes = Counter(pair_scores.values())
        for _ in range(len(pair_scores)):
            updated = Counter()
            for total, ways in distribution.items():
                for score, multiplicity in outcomes.items():
                    updated[total + score] += ways * multiplicity
            distribution = updated
    ordered = sorted(distribution.items())
    denominator = sum(len(rows) for rows in groups)
    samples = sum(distribution.values())
    bounds = []
    for quantile in (Fraction(1, 40), Fraction(39, 40)):
        cumulative = 0
        for score, count in ordered:
            cumulative += count
            if cumulative * quantile.denominator >= samples * quantile.numerator:
                bounds.append(score / denominator)
                break
    return bounds


def main():
    summary = json.loads((HERE / "summary.json").read_bytes())
    files = {}
    for name in ("inputs", "predictions"):
        data = (HERE / (name + ".jsonl")).read_bytes()
        require(sha256(data).hexdigest() == summary[name + "_sha256"], name + " digest")
        rows = [json.loads(line) for line in data.splitlines()]
        require(len(rows) == 100 and {r["trial_id"] for r in rows} == set(range(100)), name + " IDs")
        files[name] = sorted(rows, key=lambda r: r["trial_id"])
    rows = files["predictions"]
    for row, trial in zip(rows, files["inputs"], strict=True):
        require(all(row[k] == v for k, v in trial.items()), "Input/prediction mismatch")
    groups = {name: [r for r in rows if r["replicate"] == name] for name in ("A", "B")}
    for subset in groups.values():
        counts = Counter(r["pair_id"] for r in subset)
        require(len(counts) == 25 and set(counts.values()) == {2}, "Incomplete pair")
    checked = 0
    for name, strata in (("A", [groups["A"]]), ("B", [groups["B"]]), ("pooled", list(groups.values()))):
        part = summary["pooled"] if name == "pooled" else summary["by_replicate"][name]
        for scope, field in (("restricted", "c"), ("unrestricted", "v")):
            hits = Counter()
            for subset in strata:
                for r in subset:
                    for arm, winners in r["scores"].items():
                        if field in winners:
                            hits[arm] += int(winners[field] == r["cue_id"])
            require(dict(hits) == part["hits"][scope], f"{name} {scope} counts")
            for arm, control in CONTRASTS:
                if arm not in hits:
                    continue
                key = f"{arm}_minus_{control}" if control else arm
                bounds = exact_pair_interval(strata, field, arm, control)
                require(bounds == part["estimates"][scope][key]["ci95"], f"{name} {scope} {key} endpoints")
                checked += 1
    print(f"All arm counts and {checked} selected paired intervals match the archived summary.")


if __name__ == "__main__":
    main()
