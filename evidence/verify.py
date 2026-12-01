"""Replay archived synthetic prediction records. No model or fitted state is loaded."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MANIFEST_HASH = "192c218ec55cd0925256a2279f2ce343ad762b977fca1a30f8720c1a910e7461"
ARMS = ("correct", "swapped", "untouched", "mean")
FITS = ("detached", "crossgrad")
CONTRASTS = (*FITS, "change")
IDENTITY = ("pair_id", "lane_id", "trial_id", "cue_id", "donor_cue_id", "donor_trial_id", "filler_ids")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    check(math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0), f"{label}: {actual} != {expected}")


def verified_bytes(filename, expected):
    data = (HERE / filename).read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch in {filename}")
    return data


def read_rows(filename, manifest):
    data = verified_bytes(filename, manifest["row_file_sha256"][filename])
    return [json.loads(line) for line in data.splitlines()]


def check_native(rows, fit, metrics):
    check(len(rows) == 100, f"{fit} trial count")
    gaps = []
    for i, row in enumerate(rows):
        pair, lane = divmod(i, 2)
        donor = rows[i ^ 1]
        check((row["trial_id"], row["pair_id"], row["lane_id"]) == (i, pair, lane), "Trial order")
        check(row["donor_trial_id"] == donor["trial_id"] and row["donor_cue_id"] == donor["cue_id"],
              "Donor identity")
        check(row["cue_id"] != donor["cue_id"] and row["filler_ids"] == donor["filler_ids"],
              "Twin inputs")
        scores = row["scores"]
        check(set(scores) == set(ARMS), "Native arms")
        check(scores["swapped"]["prediction"] == donor["scores"]["correct"]["prediction"],
              "Donor prediction")
        for score in scores.values():
            check(math.isfinite(score["nll"]) and score["nll"] >= 0, "Invalid NLL")
            check(score["correct"] is (score["prediction"] == row["cue_id"]), "Stored hit flag")
        gaps.append(scores["swapped"]["nll"] - scores["correct"]["nll"])
    for arm in ARMS:
        hits = sum(row["scores"][arm]["prediction"] == row["cue_id"] for row in rows)
        nll = mean(row["scores"][arm]["nll"] for row in rows)
        check(hits == metrics[arm]["hits"], f"{fit} {arm} hits")
        close(nll, metrics[arm]["mean_nll"], f"{fit} {arm} mean NLL")
        print(f"{fit:8} {arm:9} {hits:3}/100   mean NLL {nll:.9f}")
    return gaps


def native_contrasts(manifest):
    panel = {fit: read_rows(f"recall-{fit}.jsonl", manifest) for fit in FITS}
    gaps = [check_native(panel[fit], fit, manifest["native_arm_metrics"][fit]) for fit in FITS]
    for old, new in zip(panel["detached"], panel["crossgrad"]):
        check(all(old[key] == new[key] for key in IDENTITY), "Cross-fit cue mismatch")
        for arm in ("untouched", "mean"):
            check(old["scores"][arm] == new["scores"][arm], f"Cross-fit {arm} mismatch")
    per_trial = [(old, new, new - old) for old, new in zip(*gaps)]
    per_pair = [tuple(mean(values) for values in zip(*per_trial[i:i+2])) for i in range(0, 100, 2)]
    for label, values in zip(CONTRASTS, zip(*per_pair)):
        gap = mean(values)
        close(gap, manifest["swapped_minus_correct"][label]["mean"], label)
        print(f"{label:8} swapped minus correct NLL contrast {gap:+.9f}")
    return per_pair


def decoder_predictions(manifest):
    rows = read_rows("decoder.jsonl", manifest)
    expected = manifest["decoder"]
    classes, contexts = expected["classes"], expected["contexts"]
    groups = [[] for _ in range(contexts)]
    check(len(rows) == classes * contexts == expected["trials"], "Decoder trial count")
    for i, row in enumerate(rows):
        check(row["split"] == "test" and row["row"] == i and row["group_id"] == i // classes,
              "Decoder row identity")
        check(row["prediction"] in range(classes), "Decoder prediction outside cue set")
        groups[row["group_id"]].append(row)
    triples, rates, predictions = set(), [], []
    for group in groups:
        check({row["cue_id"] for row in group} == set(range(classes)), "Unbalanced context")
        fillers = {tuple(row["filler_ids"]) for row in group}
        check(len(fillers) == 1, "Mixed distractors in a context")
        triple = fillers.pop()
        check(len(triple) == 3 and all(token in range(33, 64, 2) for token in triple),
              "Held-out distractor vocabulary")
        triples.add(triple)
        rates.append(mean(row["cue_id"] == row["prediction"] for row in group))
        predictions.append([row["prediction"] for row in group])
    check(len(triples) == contexts, "Repeated context")
    hits = sum(row["cue_id"] == row["prediction"] for row in rows)
    check(hits == expected["hits"], "Decoder hits")
    close(mean(rates), expected["mean_accuracy"], "Decoder accuracy")
    close(len(rows) / classes, expected["expected_chance_hits"], "Chance expectation")
    print(f"decoder {hits}/{len(rows)} ({mean(rates):.4%}), uniform chance 1/{classes} "
          f"({len(rows)/classes:g} expected hits)")
    return rates, predictions


def verify_intervals(manifest, pair_values, rates, predictions):
    import numpy as np

    boot = manifest["bootstrap"]

    def bootstrap(values):
        # Retain each cluster and share its index across all paired native contrasts.
        values = np.asarray(values)
        rng = np.random.default_rng(boot["seed"])
        draws = np.empty((boot["draws"], values.shape[1]))
        for start in range(0, len(draws), 1000):
            batch = draws[start:start+1000]
            indices = rng.integers(len(values), size=(len(batch), len(values)))
            batch[:] = values[indices].mean(axis=1)
        return np.quantile(draws, [0.025, 0.975], axis=0).T

    def compare_interval(actual, expected, label):
        for a, b in zip(actual, expected):
            close(a, b, label)
        print(f"{label} 95% interval [{actual[0]:+.9f}, {actual[1]:+.9f}]")

    for label, limits in zip(CONTRASTS, bootstrap(pair_values)):
        compare_interval(limits, manifest["swapped_minus_correct"][label]["ci95"], label)
    compare_interval(bootstrap(np.array(rates)[:, None])[0], manifest["decoder"]["ci95"], "decoder")

    null = manifest["decoder"]["permutation_null"]
    fixed = np.asarray(predictions)
    observed = manifest["decoder"]["hits"]
    rng = np.random.default_rng(null["seed"])
    hits = np.empty(null["draws"], dtype=int)
    for start in range(0, len(hits), 200):
        batch = hits[start:start+200]
        labels = np.broadcast_to(np.arange(fixed.shape[1]), (len(batch), *fixed.shape))
        batch[:] = (rng.permuted(labels, axis=2) == fixed).sum(axis=(1, 2))
    exceed = int((hits >= observed).sum())
    check(exceed == null["simulated_at_least_observed"] and hits.max() == null["max_hits"],
          "Permutation counts")
    close(hits.mean(), null["mean_hits"], "Permutation mean")
    p_value = (exceed + 1) / (len(hits) + 1)
    close(p_value, null["p_one_sided_plus_one"], "Permutation p")
    print(f"permutation {exceed}/{len(hits)} as high as observed, plus-one p = {p_value:.9g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="replay archived resampling using NumPy")
    args = parser.parse_args()
    manifest = json.loads(verified_bytes("manifest.json", MANIFEST_HASH))
    pairs = native_contrasts(manifest)
    rates, predictions = decoder_predictions(manifest)
    if args.intervals:
        verify_intervals(manifest, pairs, rates, predictions)
    print("All requested replay checks passed.")


if __name__ == "__main__":
    main()
