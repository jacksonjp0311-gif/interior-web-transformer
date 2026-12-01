"""Analyze saved predictions from the frozen unseen-cue panel. No model or bank is loaded."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .prepare import audit as audit_inputs
else:
    from prepare import audit as audit_inputs

HERE = Path(__file__).resolve().parent
REPLICATES = {"A": (256, 1024), "B": (512, 1536)}  # cue and neutral vocabulary offsets
FACTORS = ("fact_count", "distractor_count", "delay_chunks", "target_position")
FIELDS = {"trial_id", "pair_id", "replicate", "cue_id", "donor_trial_id", *FACTORS,
          "other_cue_id", "history", "query", "delay"}
NATIVE_ARMS = ("embed", "embed_swapped", "embed_zero", "native", "native_swapped",
               "native_zero", "untouched", "full", "oracle", "delta", "delta_swapped")
ARMS = {"restricted": (*NATIVE_ARMS, "template", "template_swapped",
                       "template_at_write", "template_at_write_swapped"),
        "unrestricted": NATIVE_ARMS}
WINNER = {"restricted": "c", "unrestricted": "v"}
CONTRASTS = (
    ("embed", "embed_swapped"), ("embed", "embed_zero"), ("embed", "native"),
    ("native", "native_swapped"), ("native", "native_zero"), ("native", "untouched"),
    ("delta", "delta_swapped"), ("delta", "native"), ("delta", "native_zero"),
    ("full", "untouched"), ("oracle", "full"), ("oracle", "untouched"),
    ("template", "template_swapped"), ("template", "embed"),
    ("template_at_write", "template_at_write_swapped"),
)
SEED, DRAWS = 1705, 100_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate field in JSON")
    return obj


def read_rows(path):
    data = path.read_bytes()
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in data.splitlines()]
    return rows, hashlib.sha256(data).hexdigest()


def index_rows(rows):
    require(all(isinstance(r, dict) and type(r.get("trial_id")) is int for r in rows),
            "Missing or invalid trial ID")
    indexed = {r["trial_id"]: r for r in rows}
    require(len(indexed) == len(rows), "Duplicate trial ID")
    return indexed


def validate_inputs(inputs):
    require(set(inputs) == set(range(100)), "Expected trial IDs 0..99")
    for i, r in inputs.items():
        require(FIELDS <= r.keys(), f"Trial {i}: missing input fields")
        require(all(type(r[k]) is int for k in ("pair_id", "cue_id", "donor_trial_id", *FACTORS)),
                f"Trial {i}: noninteger ID or design factor")
        require(r["pair_id"] == i // 2 and r["donor_trial_id"] == (i ^ 1),
                f"Trial {i}: pair/donor mismatch")
        rep = r["replicate"]
        require(rep in REPLICATES, f"Trial {i}: replicate")
        facts, distractors, chunks, pos = (r[k] for k in FACTORS)
        require(facts in (1, 2) and distractors in (0, 2) and chunks in (0, 1)
                and pos in (0, 1), f"Trial {i}: design factors")
        history, query, delay = r["history"], r["query"], r["delay"]
        require(all(isinstance(v, list) and all(type(t) is int for t in v)
                    for v in (history, query, delay)), f"Trial {i}: token lists")
        require(len(history) == 4 + distractors and len(delay) == 4 * chunks
                and len(query) == 1, f"Trial {i}: chunk lengths")
        require(r["other_cue_id"] is None or type(r["other_cue_id"]) is int, f"Trial {i}: other fact type")
        require(inputs[i ^ 1].get("replicate") == rep, f"Trial {i}: twin replicate mismatch")
    require(Counter(r["replicate"] for r in inputs.values()) == {"A": 50, "B": 50},
            "Expected 25 pairs per replicate")
    # The manifest preparer's own checks enforce exact cue/cell balance, disjoint
    # masked contexts, physical key/value position and neutral tokens in unused records.
    for label in REPLICATES:
        audit_inputs([inputs[i] for i in sorted(inputs) if inputs[i]["replicate"] == label], label)


def validate_predictions(inputs, by_id, allow_partial):
    complete = by_id.keys() == inputs.keys()
    require(complete or (allow_partial and by_id.keys() <= inputs.keys()),
            "Missing or unknown prediction trials; partial panels require --allow-partial")
    for i, r in by_id.items():
        require((i ^ 1) in by_id, f"Trial {i}: incomplete twin pair")
        expected = inputs[i]
        require(expected.keys() <= r.keys(), f"Trial {i}: missing identity field")
        actual = {k:r[k] for k in expected}
        require(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True),
                f"Trial {i}: disagrees with committed input")
        scores = r.get("scores")
        require(isinstance(scores, dict) and set(scores) == set(ARMS["restricted"]),
                f"Trial {i}: scoring arms")
        start = REPLICATES[r["replicate"]][0]
        candidates = range(start, start+32)
        for arm, s in scores.items():
            keys = {"c", "v"} if arm in NATIVE_ARMS else {"c"}
            require(isinstance(s, dict) and s.keys() == keys and all(type(x) is int for x in s.values()),
                    f"Trial {i}: {arm} prediction fields")
            require(s["c"] in candidates, f"Trial {i}: {arm} candidate winner out of range")
            if "v" in s:
                require(s["v"] >= 0 and (s["v"] not in candidates or s["c"] == s["v"]),
                        f"Trial {i}: {arm} inconsistent full-vocabulary winner")
    for i, r in by_id.items():
        mine, twin = r["scores"], by_id[i ^ 1]["scores"]
        for arm in ("embed", "native", "delta", "template", "template_at_write"):
            require(mine[arm+"_swapped"] == twin[arm], f"Trial {i}: {arm} donor mirror")
        for arm in ("embed_zero", "native_zero", "untouched"):
            require(mine[arm] == twin[arm], f"Trial {i}: {arm} differs across twins")
        if not r["delay_chunks"]:
            for suffix in ("", "_swapped"):
                require(mine["template"+suffix] == mine["template_at_write"+suffix],
                        f"Trial {i}: different template predictions without delay")
    return complete


def hit_counts(rows):
    return {"streams": len(rows), "hits": {
        scope: {arm: sum(r["scores"][arm][WINNER[scope]] == r["cue_id"] for r in rows)
                for arm in arms} for scope, arms in ARMS.items()}}


def describe(rows):
    result = hit_counts(rows)
    result["pairs"] = len(rows) // 2
    result["strata"] = {factor: {str(value): hit_counts([r for r in rows if r[factor] == value])
                                 for value in sorted({r[factor] for r in rows})}
                        for factor in FACTORS}
    two = [r for r in rows if r["fact_count"] == 2]
    result["other_fact_intrusions"] = {"two_fact_streams": len(two), "counts": {
        scope: {arm: sum(r["scores"][arm][WINNER[scope]] == r["other_cue_id"] for r in two)
                for arm in arms} for scope, arms in ARMS.items()}}
    diagnostics = {}
    names = ("bank_after_history_l2", "bank_before_query_l2", "bank_bytes",
             "max_abs_own_minus_swapped_logit", "target_logp_own_minus_swapped")
    for name in names:
        if any(name in r for r in rows):
            values = [r.get(name) for r in rows]
            require(all(type(v) in (float, int) and math.isfinite(v) for v in values),
                    f"Incomplete or invalid diagnostic: {name}")
            if name != "target_logp_own_minus_swapped":
                require(min(values) >= 0, f"Negative diagnostic: {name}")
            diagnostics[name] = {"streams": len(values), "mean": sum(values)/len(values),
                                 "min": min(values), "max": max(values)}
    result["diagnostics"] = diagnostics
    delayed = [r for r in rows if r["delay_chunks"] == 1]
    result["delayed_template_change"] = {
        "streams": len(delayed), "direction": "before query minus immediately after history",
        "gained_trial_ids": [], "lost_trial_ids": [],
    }
    change = result["delayed_template_change"]
    for r in delayed:
        first = r["scores"]["template_at_write"]["c"] == r["cue_id"]
        final = r["scores"]["template"]["c"] == r["cue_id"]
        if first != final:
            change["gained_trial_ids" if final else "lost_trial_ids"].append(r["trial_id"])
    if delayed:
        change["accuracy_difference"] = (len(change["gained_trial_ids"]) -
                                         len(change["lost_trial_ids"])) / len(delayed)
    by_fact = result["strata"]["fact_count"]
    if "1" in by_fact and "2" in by_fact:
        one, two = by_fact["1"], by_fact["2"]
        result["two_minus_one_fact_accuracy_exploratory"] = {
            scope: {arm: two["hits"][scope][arm]/two["streams"] - one["hits"][scope][arm]/one["streams"]
                    for arm in arms} for scope, arms in ARMS.items()}
    return result


def pair_outcomes(rows):
    # validate_predictions and trial-ID sorting establish adjacent, complete donor pairs.
    all_keys, values = [], []
    for scope, arms in ARMS.items():
        hits = {arm: np.array([r["scores"][arm][WINNER[scope]] == r["cue_id"] for r in rows],
                              dtype=np.int16) for arm in arms}
        for arm in arms:
            all_keys.append((scope, arm))
            values.append(hits[arm])
        for own, control in CONTRASTS:
            if own in hits and control in hits:
                all_keys.append((scope, f"{own}_minus_{control}"))
                values.append(hits[own] - hits[control])
    observations = np.column_stack(values)
    return all_keys, observations[::2] + observations[1::2]


def intervals(groups, draws=DRAWS, delayed_template=False):
    # Independently sample whole pairs within each replicate and reuse the same sampled
    # indices across all arms and both winner scopes. Sum integer hits before dividing.
    rng = np.random.default_rng(SEED)
    if delayed_template:
        keys = [("restricted", "template_minus_template_at_write_on_delayed_streams")]
        matrices = []
        for rows in groups:
            gains = np.array([int(r["scores"]["template"]["c"] == r["cue_id"])
                              - int(r["scores"]["template_at_write"]["c"] == r["cue_id"])
                              for r in rows], dtype=np.int16)
            matrices.append((gains[::2] + gains[1::2])[:, None])
    else:
        outcomes = [pair_outcomes(rows) for rows in groups]
        keys = outcomes[0][0]
        matrices = [matrix for _, matrix in outcomes]
    n = sum(len(group) for group in groups)
    totals = np.zeros((draws, len(keys)), dtype=np.int16)
    for matrix in matrices:
        for start in range(0, draws, 500):
            batch = totals[start:start + 500]
            idx = rng.integers(len(matrix), size=(len(batch), len(matrix)))
            batch += matrix[idx].sum(axis=1, dtype=np.int16)
    bounds = np.quantile(totals, [0.025, 0.975], axis=0) / n
    estimates = sum(m.sum(axis=0) for m in matrices) / n
    result = {scope: {} for scope in ARMS}
    for idx, (scope, name) in enumerate(keys):
        result[scope][name] = {"estimate": float(estimates[idx]), "ci95": bounds[:,idx].tolist()}
    return result


def qualification(by_replicate):
    decisions = {}
    for label, summary in by_replicate.items():
        scopes = summary["estimates"]
        restricted = scopes["restricted"]
        restricted_ok = (restricted["embed"]["ci95"][0] > 1/32 and
                         all(restricted[k]["ci95"][0] > 0 for k in
                             ("embed_minus_embed_swapped", "embed_minus_embed_zero")))
        full_ok = all(scopes["unrestricted"][k]["ci95"][0] > 0 for k in
                      ("embed_minus_embed_swapped", "embed_minus_embed_zero"))
        decisions[label] = {"restricted_primary_met": restricted_ok,
                            "unrestricted_additional_contrasts_met": full_ok}
    restricted_ok = all(item["restricted_primary_met"] for item in decisions.values())
    return {"by_replicate": decisions, "restricted_primary_qualified": restricted_ok,
            "unrestricted_qualified": restricted_ok and all(
                x["unrestricted_additional_contrasts_met"] for x in decisions.values())}


def analyze(manifest, predictions, allow_partial=False, *, draws=DRAWS):
    inputs, saved = index_rows(manifest), index_rows(predictions)
    validate_inputs(inputs)
    complete = validate_predictions(inputs, saved, allow_partial)
    rows = [saved[i] for i in sorted(saved)]
    groups = {label: [r for r in rows if r["replicate"] == label] for label in REPLICATES}
    by_rep = {label: describe(group) for label, group in groups.items()}
    pooled = describe(rows)
    report = {
        "status": "complete" if complete else "partial_descriptive_only",
        "uniform_restricted_chance": 1/32,
        "by_replicate": by_rep, "pooled": pooled,
        "interpretation": [
            "Qualification concerns the embedding reader with no cue enrollment. "
            "The separately enrolled template is diagnostic.",
            "The two-minus-one-fact differences compare unmatched pairs with different case "
            "mixes. They are exploratory accuracy differences, without causal interpretation.",
            "Other-fact intrusions count predictions of the distractor fact among all scored "
            "two-fact streams; the denominator includes hits and misses.",
            "An independent uniform restricted guess has accuracy 1/32. Swapped readers see "
            "a distinct donor cue, so their expected accuracy can differ from chance.",
        ],
    }
    if complete:
        for label, group in groups.items():
            by_rep[label]["estimates"] = intervals([group], draws)
        pooled["estimates"] = intervals(list(groups.values()), draws)
        for part, subsets in [(by_rep[k], [v]) for k, v in groups.items()] + [(pooled, list(groups.values()))]:
            delayed_groups = [[r for r in g if r["delay_chunks"]] for g in subsets]
            change = intervals(delayed_groups, draws, delayed_template=True)["restricted"]
            part["delayed_template_change"]["ci95"] = change["template_minus_template_at_write_on_delayed_streams"]["ci95"]
        report["qualification"] = qualification(by_rep)
        report["bootstrap"] = {"seed": SEED, "draws": draws, "confidence": 0.95,
                               "interval": "percentile", "unit": "whole donor pair",
                               "pooled_strata": list(REPLICATES), "units": "accuracy fractions"}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs.jsonl")
    parser.add_argument("--predictions", type=Path, default=HERE / "predictions.jsonl")
    parser.add_argument("--allow-partial", action="store_true", help="describe complete pairs only")
    args = parser.parse_args()
    try:
        manifest, ih = read_rows(args.inputs)
        predictions, ph = read_rows(args.predictions)
        result = analyze(manifest, predictions, args.allow_partial)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    result.update(inputs_sha256=ih, predictions_sha256=ph)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
