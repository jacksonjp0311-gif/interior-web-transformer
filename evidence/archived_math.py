"""Audit frozen prediction records with only the Python standard library.

Run from any directory. By default the script reads the reviewed manifest and
the two archived JSONL files beside it. All output goes to standard output.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


MANIFEST_SHA256 = "192c218ec55cd0925256a2279f2ce343ad762b977fca1a30f8720c1a910e7461"


def read_pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch in {path.name}")
    return data


def _exceeds(value, bound):
    return value > bound and not math.isclose(value, bound, rel_tol=1e-12)


def check_vector_bound(initial, deposits, decay, cap):
    """Return (state norm, triangle bound, geometric bound) after each deposit.

    The cap applies to each deposit. The initial state may have a larger norm.
    Invalid inputs raise ValueError. A violated inequality raises AssertionError.
    """
    decay = float(decay)
    cap = float(cap)
    if not 0 <= decay < 1 or not math.isfinite(cap) or cap < 0:
        raise ValueError("Require 0 <= decay < 1 and a finite nonnegative cap.")
    state = tuple(map(float, initial))
    initial_norm = math.hypot(*state)
    if not state or not math.isfinite(initial_norm):
        raise ValueError("Require a nonempty initial vector with finite norm.")

    rows = []
    previous_norm = initial_norm
    for step, raw in enumerate(deposits, start=1):
        deposit = tuple(map(float, raw))
        if len(deposit) != len(state):
            raise ValueError(f"Deposit {step} differs in dimension from the initial vector.")
        deposit_norm = math.hypot(*deposit)
        if not math.isfinite(deposit_norm) or _exceeds(deposit_norm, cap):
            raise ValueError(f"Deposit {step} must have finite norm within the cap.")

        state = tuple(decay * x + (1 - decay) * u for x, u in zip(state, deposit))
        actual_norm = math.hypot(*state)
        triangle_rhs = decay * previous_norm + (1 - decay) * deposit_norm
        # expm1 preserves the small complement of decay**step near unit decay.
        complement = -math.expm1(step * math.log(decay)) if decay else 1.0
        geometric_bound = decay**step * initial_norm + complement * cap
        if _exceeds(actual_norm, triangle_rhs) or _exceeds(actual_norm, geometric_bound):
            raise AssertionError(f"Norm bound violated at update {step}.")
        rows.append((actual_norm, triangle_rhs, geometric_bound))
        previous_norm = actual_norm
    return rows


def fano_lower_bits(classes, error_rate):
    """Fano under the empirical uniform cue prior, in bits per cue."""
    if type(classes) is not int or classes < 2 or not 0 <= error_rate <= 1:
        raise ValueError("Require at least two classes and an error rate in [0, 1].")
    h2 = -sum(p * math.log2(p) for p in (error_rate, 1 - error_rate) if p)
    return math.log2(classes) - h2 - error_rate * math.log2(classes - 1)


def probe_summary(rows, classes, contexts):
    counts = Counter()
    per_context = defaultdict(Counter)
    triples = {}
    hits = 0
    if classes < 2 or contexts < 1:
        raise ValueError("Require at least two cue classes and one context.")
    for row in rows:
        cue, prediction, group = row["cue_id"], row["prediction"], row["group_id"]
        if row["split"] != "test":
            raise ValueError("Expected only held-out classifier predictions.")
        if any(type(value) is not int or not 0 <= value < limit
               for value, limit in ((cue, classes), (prediction, classes), (group, contexts))):
            raise ValueError("Invalid class, prediction, or context ID.")
        counts[cue] += 1
        per_context[group][cue] += 1
        triple = tuple(row["filler_ids"])
        if len(triple) != 3 or triples.setdefault(group, triple) != triple:
            raise ValueError("Expected one distractor triple within each context.")
        hits += prediction == cue

    expected = Counter(range(classes))
    if len(per_context) != contexts or any(group != expected for group in per_context.values()):
        raise ValueError("Each context must contain each cue exactly once.")
    if len(set(triples.values())) != contexts:
        raise ValueError("Expected different distractor triples across contexts.")
    trials = sum(counts.values())
    errors = trials - hits
    return {
        "classes": classes,
        "contexts": contexts,
        "cues_per_class": [counts[cue] for cue in range(classes)],
        "trials": trials,
        "hits": hits,
        "errors": errors,
        "error_rate": errors / trials,
        "cue_entropy_bits": math.log2(classes),
        "lower_bound_bits": fano_lower_bits(classes, errors / trials),
        "distribution": "Uniform over archived held-out rows; empirical plug-in only.",
    }


def paired_nll_ratio(rows, interval_nats):
    """Transform swapped-minus-correct NLL using natural logarithms."""
    pairs = defaultdict(list)
    seen = set()
    for row in rows:
        trial = row["trial_id"]
        if trial in seen:
            raise ValueError("Duplicate native trial ID.")
        seen.add(trial)
        pairs[row["pair_id"]].append(row)
    if not pairs:
        raise ValueError("Expected paired native predictions.")

    pair_deltas = []
    for twins in pairs.values():
        if len(twins) != 2 or {r["lane_id"] for r in twins} != {0, 1}:
            raise ValueError("Expected two lanes in each pair.")
        left, right = twins
        if left["cue_id"] == right["cue_id"] or left["filler_ids"] != right["filler_ids"]:
            raise ValueError("Twins must have different cues and matching distractors.")
        gaps = []
        for row, donor in ((left, right), (right, left)):
            if (row["donor_trial_id"], row["donor_cue_id"]) != (donor["trial_id"], donor["cue_id"]):
                raise ValueError("Broken reciprocal bank donor.")
            own = row["scores"]["correct"]["nll"]
            swapped = row["scores"]["swapped"]["nll"]
            if not all(math.isfinite(x) and x >= 0 for x in (own, swapped)):
                raise ValueError("Expected finite, nonnegative native NLLs.")
            gaps.append(swapped - own)  # log p_own(target) - log p_swapped(target)
        pair_deltas.append(mean(gaps))

    lo, hi = interval_nats
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid archived NLL interval.")
    delta = mean(pair_deltas)
    return {
        "pairs": len(pairs),
        "trials": len(seen),
        "delta_nats": delta,
        "interval_nats": [lo, hi],
        "ratio": math.exp(delta),
        "ratio_ci95": [math.exp(lo), math.exp(hi)],
        "ratio_from_rounded_nats": math.exp(round(delta, 4)),
        "ratio_ci95_from_rounded_nats": [math.exp(round(x, 4)) for x in (lo, hi)],
        "direction": "Geometric mean of correct-bank / swapped-bank target probabilities.",
    }


def audit(evidence_dir=None):
    evidence_dir = Path(evidence_dir) if evidence_dir is not None else Path(__file__).resolve().parent
    manifest = json.loads(read_pinned(evidence_dir / "manifest.json", MANIFEST_SHA256))

    def load_rows(name):
        raw = read_pinned(evidence_dir / name, manifest["row_file_sha256"][name])
        return [json.loads(line) for line in raw.splitlines()]

    probe = probe_summary(load_rows("decoder.jsonl"), classes=32, contexts=24)
    if (probe["trials"], probe["hits"]) != (768, 558):
        raise ValueError("Classifier counts differ from the reviewed result.")

    boot = manifest["bootstrap"]
    if (boot["native_unit"], boot["method"], boot["level"]) != ("whole twin pair", "percentile", 0.95):
        raise ValueError("Expected the archived whole-pair 95% percentile interval.")
    contrast = manifest["swapped_minus_correct"]["crossgrad"]
    native_rows = load_rows("recall-crossgrad.jsonl")
    native = paired_nll_ratio(native_rows, contrast["ci95"])
    if native["pairs"] != 50 or not math.isclose(native["delta_nats"], contrast["mean"], abs_tol=1e-12, rel_tol=0):
        raise ValueError("Pair count or contrast disagrees with the reviewed archive.")
    native["native_hits"] = {
        arm: sum(row["scores"][arm]["prediction"] == row["cue_id"] for row in native_rows)
        for arm in ("correct", "swapped", "untouched", "mean")
    }

    # Fixed vectors exercise alignment, an orthogonal write, and partial cancellation.
    trace = check_vector_bound((2, 0), [(1, 0), (0, 1), (-1, 0)], decay=0.5, cap=1)
    return {
        "probe": probe,
        "native": native,
        "vector": {"columns": ["actual_norm", "triangle_bound", "geometric_bound"], "trace": trace},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, help="directory containing the reviewed archive")
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence_dir), indent=2, allow_nan=False))
