"""Freeze synthetic input rows before scoring. Requires the original local copy_stream."""

import argparse
from collections import Counter
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import random


SEED = 20261213
ODD_FILLERS = tuple(range(33, 64, 2))
STREAMS = {
    "smoke_train": (3, 1, 8, 6, 64, 18),
    "smoke_eval": (2, 1, 8, 6, 64, 19),
    "adapter_train": (24, 4, 4, 5, 64, 18),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def stream_histories(copy_stream, args):
    # The last target extends the concatenated input by one actual training token.
    chunks = list(copy_stream(*args))
    rows = []
    for lane in range(args[1]):
        tokens = [x for inputs, _, _ in chunks for x in inputs[lane].tolist()]
        tokens.append(chunks[-1][1][lane, -1].item())
        for start in range(0, len(tokens), args[3] + 1):
            fillers = tokens[start + 1 : start + args[3]]
            if len(fillers) >= 3:
                rows.append((tokens[start], tuple(fillers)))
    return rows


def prior_sets(rows):
    if any(cue not in range(32) or len(fill) < 3 or
           any(x not in range(32, 64) for x in fill) for cue, fill in rows):
        raise ValueError("Malformed prior synthetic history.")
    # Also exclude any ordered triple shifted within a prior filler sequence.
    return {
        "filler_triples": {fill[i:i + 3] for _, fill in rows for i in range(len(fill) - 2)},
        "cue_histories": {(cue, *fill[:3]) for cue, fill in rows},
        "cue_history_queries": {(cue, *fill[:4]) for cue, fill in rows if len(fill) >= 4},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surgery", required=True, type=Path, help="Local surgery.py defining copy_stream")
    parser.add_argument("--native-detached", required=True, type=Path, help="First native cue JSONL")
    parser.add_argument("--native-crossgrad", required=True, type=Path, help="Second native cue JSONL")
    parser.add_argument("--probe-manifest", required=True, type=Path, help="Prior train and test inputs")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    inputs = args.out / "inputs.jsonl"
    receipt = args.out / "inputs-receipt.json"
    if inputs.exists() or receipt.exists():
        raise FileExistsError("Use an empty output destination to preserve existing evidence.")

    spec = importlib.util.spec_from_file_location("local_surgery", args.surgery)
    surgery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(surgery)
    sources = {name: stream_histories(surgery.copy_stream, params) for name, params in STREAMS.items()}
    for name, path in (("native_detached", args.native_detached), ("native_crossgrad", args.native_crossgrad)):
        sources[name] = [(r["cue_id"], tuple(r["filler_ids"])) for r in read_rows(path)]
    if len(sources["native_detached"]) != 100 or sources["native_detached"] != sources["native_crossgrad"]:
        raise ValueError("The two prior native panels must contain the same 100 trial inputs.")
    probe = read_rows(args.probe_manifest)
    if len(probe) != 1536:
        raise ValueError("Expected the original two-split classifier input manifest.")
    for split in ("train", "test"):
        rows = [(r["cue_id"], tuple(r["filler_ids"])) for r in probe if r["split"] == split]
        if len(set(rows)) != 768 or len({fill for _, fill in rows}) != 24:
            raise ValueError(f"Incomplete classifier {split} inputs.")
        sources["probe_" + split] = rows
    prior = {name: prior_sets(samples) for name, samples in sources.items()}
    excluded = set().union(*(sets["filler_triples"] for sets in prior.values()))

    rng = random.Random(SEED)
    # Three shuffled complete cue rounds plus four distinct extra cues. Pair
    # within each even-length round to guarantee distinct cues in every twin.
    pairs = []
    for count in (32, 32, 32, 4):
        order = rng.sample(range(32), count)
        pairs.extend(zip(order[::2], order[1::2]))
    rng.shuffle(pairs)
    available = [triple for triple in product(ODD_FILLERS, repeat=3) if triple not in excluded]
    triples = rng.sample(available, len(pairs))
    rows = []
    for pair_id, (cues, triple) in enumerate(zip(pairs, triples)):
        fillers = [*triple, rng.choice(ODD_FILLERS)]
        for lane_id, cue in enumerate(cues):
            rows.append(dict(pair_id=pair_id, lane_id=lane_id, trial_id=2 * pair_id + lane_id,
                             cue_id=cue, donor_cue_id=cues[1 - lane_id],
                             donor_trial_id=2 * pair_id + 1 - lane_id, filler_ids=fillers))
    cue_counts = Counter(row["cue_id"] for row in rows)
    panel = {
        "filler_triples": set(triples),
        "cue_histories": {(r["cue_id"], *r["filler_ids"][:3]) for r in rows},
        "cue_history_queries": {(r["cue_id"], *r["filler_ids"]) for r in rows},
    }
    overlap = {name: {key: len(panel[key] & values) for key, values in sets.items()}
               for name, sets in prior.items()}
    if (len(pairs) != 50 or len(panel["filler_triples"]) != 50 or len(panel["cue_histories"]) != 100
            or len(cue_counts) != 32 or set(cue_counts.values()) != {3, 4}
            or any(n for checks in overlap.values() for n in checks.values())):
        raise ValueError("Input panel failed balance, uniqueness or historical-overlap checks.")
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode()
    artifact_paths = {"surgery": args.surgery, "native_detached": args.native_detached,
                      "native_crossgrad": args.native_crossgrad, "probe_manifest": args.probe_manifest}
    summary = dict(seed=SEED, generator="CPython random.Random", pairs=len(pairs), trials=len(rows),
                   history_triples=len(triples), allowed_fillers=list(ODD_FILLERS),
                   cue_counts=[cue_counts[i] for i in range(32)], inputs_sha256=sha(data),
                   stream_arguments="steps, batch, length, gap, vocab, seed", streams=STREAMS,
                   prior_file_sha256={name: sha(path.read_bytes()) for name, path in artifact_paths.items()},
                   prior_counts={name: {"history_rows": len(sources[name]),
                                        **{key: len(val) for key, val in sets.items()}}
                                 for name, sets in prior.items()},
                   excluded_unique_triples=len(excluded), excluded_odd_triples=4096 - len(available),
                   overlap=overlap)
    args.out.mkdir(parents=True, exist_ok=True)
    with inputs.open("xb") as out:
        out.write(data)
    with receipt.open("xb") as out:
        out.write((json.dumps(summary, indent=2) + "\n").encode())
    print(summary["inputs_sha256"])


if __name__ == "__main__":
    main()
