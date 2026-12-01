"""Summarize saved paired predictions. This script never loads a model or packet bank."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N_PAIRS = 50
N_CLASSES = 32
SEED = 1705
DRAWS = 100_000
NATIVE = ("native_correct", "native_swapped", "untouched", "mean")
ARMS = (*NATIVE, "external_correct", "external_swapped")
IDENTITY = {"pair_id", "lane_id", "trial_id", "cue_id", "donor_cue_id", "donor_trial_id", "filler_ids"}
OUTCOMES = (
    "native_correct_minus_native_swapped",
    "external_correct_minus_external_swapped",
    "external_correct_minus_native_correct",
    "external_correct_accuracy",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def read_jsonl(path):
    data = path.read_bytes()
    rows = [json.loads(line, object_pairs_hook=unique_fields) for line in data.splitlines()]
    return rows, hashlib.sha256(data).hexdigest()


def validate_inputs(inputs):
    require(len(inputs) == 2 * N_PAIRS, "Expected 50 complete pairs in the input manifest")
    for i, row in enumerate(inputs):
        require(isinstance(row, dict) and row.keys() == IDENTITY, f"Trial {i}: input fields")
        require(all(type(row[k]) is int for k in IDENTITY - {"filler_ids"}), f"Trial {i}: ID type")
        require((row["pair_id"], row["lane_id"]) == divmod(i, 2) and row["trial_id"] == i,
                f"Trial {i}: noncanonical pair or trial order")
        require(0 <= row["cue_id"] < N_CLASSES, f"Trial {i}: cue outside the candidate set")
        fillers = row["filler_ids"]
        require(isinstance(fillers, list) and len(fillers) == 4 and
                all(type(token) is int and token in range(33, 64, 2) for token in fillers),
                f"Trial {i}: expected four held-out odd distractor IDs")
    for i, row in enumerate(inputs):
        twin = inputs[i ^ 1]
        require(row["donor_trial_id"] == twin["trial_id"] and row["donor_cue_id"] == twin["cue_id"],
                f"Trial {i}: incorrect reciprocal donor")
        require(row["cue_id"] != twin["cue_id"] and row["filler_ids"] == twin["filler_ids"],
                f"Trial {i}: twins must have distinct cues and identical history/query distractors")
    counts = Counter(row["cue_id"] for row in inputs)
    require(len(counts) == N_CLASSES and max(counts.values()) - min(counts.values()) <= 1,
            "Input cues are not balanced across the 32 candidates")
    triples = {tuple(row["filler_ids"][:3]) for row in inputs[::2]}
    require(len(triples) == N_PAIRS, "History distractor triples repeat across pairs")


def validate_predictions(inputs, predictions):
    for i, row in enumerate(predictions):
        require(isinstance(row, dict) and row.keys() == IDENTITY | {"scores"},
                f"Trial {i}: prediction row fields")
        # Serialized comparison distinguishes JSON booleans and floats from integer IDs.
        identity = {k: row[k] for k in IDENTITY}
        require(json.dumps(identity, sort_keys=True) == json.dumps(inputs[i], sort_keys=True),
                f"Trial {i}: prediction identity differs from the input manifest")
        scores = row["scores"]
        require(isinstance(scores, dict) and scores.keys() == set(ARMS), f"Trial {i}: scoring arms")
        for arm in ARMS:
            score = scores[arm]
            fields = {"cue_prediction", "full_prediction"} if arm in NATIVE else {"cue_prediction"}
            require(isinstance(score, dict) and score.keys() == fields, f"Trial {i}: {arm} fields")
            cue = score["cue_prediction"]
            require(type(cue) is int and 0 <= cue < N_CLASSES, f"Trial {i}: {arm} cue prediction")
            if arm in NATIVE:
                full = score["full_prediction"]
                require(type(full) is int and full >= 0, f"Trial {i}: {arm} full prediction")
                require(full >= N_CLASSES or full == cue, f"Trial {i}: {arm} inconsistent argmaxes")
    for i, row in enumerate(predictions):
        scores, twin = row["scores"], predictions[i ^ 1]["scores"]
        require(scores["external_swapped"] == twin["external_correct"], f"Trial {i}: external donor")
        require(scores["native_swapped"] == twin["native_correct"], f"Trial {i}: native donor")
        for control in ("untouched", "mean"):
            require(scores[control] == twin[control], f"Trial {i}: discrepant twin {control} control")


def hits(rows, arm, field):
    return np.array([row["scores"][arm][field] == row["cue_id"] for row in rows], dtype=np.int64)


def paired_intervals(cue_hits):
    native = cue_hits["native_correct"]
    external = cue_hits["external_correct"]
    values = np.column_stack((native - cue_hits["native_swapped"],
                              external - cue_hits["external_swapped"], external - native, external))
    # The two trials exchange banks. Keep them together and use shared draws for all outcomes.
    pairs = values.reshape(N_PAIRS, 2, len(OUTCOMES)).mean(axis=1)
    draws = np.empty((DRAWS, len(OUTCOMES)))
    rng = np.random.default_rng(SEED)
    for start in range(0, DRAWS, 1000):
        batch = draws[start:start + 1000]
        indices = rng.integers(N_PAIRS, size=(len(batch), N_PAIRS))
        batch[:] = pairs[indices].mean(axis=1)
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    return {name: {"estimate": float(pairs[:, i].mean()), "ci95": bounds[:, i].tolist()}
            for i, name in enumerate(OUTCOMES)}


def summarize(inputs_path, predictions_path, allow_partial=False):
    inputs, inputs_hash = read_jsonl(inputs_path)
    predictions, predictions_hash = read_jsonl(predictions_path)
    validate_inputs(inputs)
    n = len(predictions)
    complete = n == len(inputs)
    require(complete or (allow_partial and n < len(inputs) and n % 2 == 0),
            "Need predictions for all 50 pairs, or --allow-partial and a prefix of complete pairs")
    validate_predictions(inputs, predictions)
    cue_hits = {arm: hits(predictions, arm, "cue_prediction") for arm in ARMS}
    report = {
        "panel_status": "complete" if complete else "partial_descriptive_only",
        "completed_pairs": n // 2,
        "completed_streams": n,
        "inputs_sha256": inputs_hash,
        "predictions_sha256": predictions_hash,
        "cue_top1_hits": {arm: int(values.sum()) for arm, values in cue_hits.items()},
        "native_full_vocabulary_top1_hits": {
            arm: int(hits(predictions, arm, "full_prediction").sum()) for arm in NATIVE},
        "uniform_32_way_guess": {"accuracy": 1 / N_CLASSES, "expected_hits": n / N_CLASSES},
        "interpretation": [
            "The correct-versus-swapped native contrast estimates the effect of bank assignment "
            "on restricted top-1 accuracy for these fixed readouts and synthetic paired streams.",
            "The external classifier observes the committed history bank before the query. "
            "Its hits measure external recall. The native head reads the query residual.",
            "The between-readout comparison does not isolate a failed projection, the benefit of "
            "writer training, or the effect of the graft on ordinary full-context generation.",
            "The 1/32 chance rate describes independent uniform guesses. Swapped predictions "
            "come from twins with distinct cues and can have a different accuracy.",
        ],
    }
    if complete:
        estimates = paired_intervals(cue_hits)
        report["prespecified_criteria_met"] = {
            "positive_native_bank_effect": estimates[OUTCOMES[0]]["ci95"][0] > 0,
            "external_readout_success_on_this_panel": (
                estimates["external_correct_accuracy"]["ci95"][0] > 1 / N_CLASSES
                and estimates["external_correct_minus_external_swapped"]["ci95"][0] > 0
                and estimates["external_correct_minus_native_correct"]["ci95"][0] > 0
            ),
        }
        report["primary_32_way"] = {OUTCOMES[0]: estimates.pop(OUTCOMES[0])}
        report["secondary_32_way"] = estimates
        report["bootstrap"] = {"method": "percentile", "confidence": 0.95, "unit": "whole twin pair",
                               "resamples": DRAWS, "seed": SEED, "estimate_units": "accuracy fraction"}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs.jsonl")
    parser.add_argument("--predictions", type=Path, default=HERE / "predictions.jsonl")
    parser.add_argument("--allow-partial", action="store_true",
                        help="report descriptive counts for an aborted prefix of complete pairs")
    args = parser.parse_args()
    try:
        report = summarize(args.inputs, args.predictions, args.allow_partial)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
