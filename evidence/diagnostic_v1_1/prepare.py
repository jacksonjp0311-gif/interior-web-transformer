"""Freeze paired diagnostic inputs and independently sampled labeled reference contexts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent
KEY = 100
# seed, first unseen candidate, first evaluation neutral, first reference neutral
DESIGN = {"A": (20261231, 768, 2048, 2560), "B": (20270101, 800, 2304, 2816)}
DOMAINS = ("familiar", "unseen")
INPUT_FIELDS = {"trial_id", "replicate", "context_id", "domain", "lane", "cue_id",
                "donor_trial_id", "history", "delay1", "delay2", "query"}
REF_FIELDS = {"replicate", "domain", "ref_id", "role", "cue_id", "history"}
PRIOR_INPUTS = {
    "matched/inputs.jsonl": "2b1262c6d78a68579e0eb6369c0f70a3aeaa97cf8b6dd715475e4b8d9c4d6a6b",
    "unseen_v1/inputs.jsonl": "0b568e1746db3e27143ca55038a9e7e55551607de17bfe6aa8fbee42f04f694c",
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def build_design():
    inputs, references = [], []
    for rep_index, (name, (seed, unseen, evaluation, reference)) in enumerate(DESIGN.items()):
        rng = random.Random(seed)
        offsets = rng.sample(range(32), 32)
        neutral = rng.sample(range(evaluation, evaluation + 256), 16 * 6)
        ref_tokens = rng.sample(range(reference, reference + 256), 3 * 2)
        for local in range(16):
            ctx = rep_index * 16 + local
            n = neutral[6 * local:6 * local + 6]
            for domain in DOMAINS:
                for lane in range(2):
                    trial = len(inputs)
                    cue = offsets[2 * local + lane] + (unseen if domain == "unseen" else 0)
                    inputs.append(dict(trial_id=trial, replicate=name, context_id=ctx, domain=domain,
                                       lane=lane, cue_id=cue, donor_trial_id=trial ^ 1,
                                       history=[n[0], KEY, cue, n[1]], delay1=n[2:4], delay2=n[4:6],
                                       query=[KEY]))
        for local in range(3):
            first, last = ref_tokens[2 * local:2 * local + 2]
            for domain in DOMAINS:
                start = unseen if domain == "unseen" else 0
                for cue in range(start, start + 32):
                    references.append(dict(replicate=name, domain=domain, ref_id=rep_index * 3 + local,
                                           role="prototype" if local < 2 else "calibration", cue_id=cue,
                                           history=[first, KEY, cue, last]))
    return inputs, references


def valid_tokens(tokens, length):
    return isinstance(tokens, list) and len(tokens) == length and all(type(x) is int for x in tokens)


def audit_design(inputs, references):
    """Validate the frozen input and reference row lists without reading any scores."""
    require(len(inputs) == 128 and len(references) == 384, "Unexpected panel size")
    used_eval, used_ref = set(), set()
    counts = {}
    for rep_index, (name, (_, unseen, evaluation, reference)) in enumerate(DESIGN.items()):
        frequencies = {domain: Counter() for domain in DOMAINS}
        for local in range(16):
            ctx = rep_index * 16 + local
            context = None
            offsets = []
            for j, r in enumerate(inputs[ctx*4:ctx*4+4]):
                domain, lane = DOMAINS[j // 2], j % 2
                tid = ctx * 4 + j
                require(set(r) == INPUT_FIELDS and
                        all(type(r[k]) is int for k in ("trial_id", "context_id", "lane", "cue_id", "donor_trial_id")),
                        "Invalid trial schema")
                require((r["trial_id"], r["replicate"], r["context_id"], r["domain"], r["lane"], r["donor_trial_id"])
                        == (tid, name, ctx, domain, lane, tid ^ 1), "Incorrect trial ordering or donor")
                cue = r["cue_id"]
                offset = cue - (unseen if domain == "unseen" else 0)
                require(offset in range(32), "Wrong candidate domain")
                history = r["history"]
                require(valid_tokens(history, 4) and history[1:3] == [KEY, cue] and
                        valid_tokens(r["query"], 1) and r["query"] == [KEY] and
                        all(valid_tokens(r[k], 2) for k in ("delay1", "delay2")), "Invalid trial grammar")
                neutral = (history[0], history[-1], *r["delay1"], *r["delay2"])
                require(len(set(neutral)) == 6 and all(t in range(evaluation, evaluation+256) for t in neutral),
                        "Evaluation neutral leakage or reuse")
                if context is None:
                    context = neutral
                    require(not used_eval.intersection(context), "Evaluation contexts reuse tokens")
                    used_eval.update(context)
                require(neutral == context, "Twins or domains differ in neutral context")
                offsets.append(offset)
                frequencies[domain][cue] += 1
            require(offsets[:2] == offsets[2:] and offsets[0] != offsets[1], "Unmatched domain offsets or donor cue")
        for domain, freq in frequencies.items():
            start = unseen if domain == "unseen" else 0
            require(freq == Counter(range(start, start + 32)), "Evaluation must use every cue once")

        for local in range(3):
            ref_id = rep_index * 3 + local
            context = None
            for j, r in enumerate(references[ref_id * 64 : ref_id * 64 + 64]):
                domain = DOMAINS[j // 32]
                cue = j % 32 + (unseen if domain == "unseen" else 0)
                role = "prototype" if local < 2 else "calibration"
                require(set(r) == REF_FIELDS and type(r["ref_id"]) is int and type(r["cue_id"]) is int and
                        (r["replicate"], r["domain"], r["ref_id"], r["role"], r["cue_id"])
                        == (name, domain, ref_id, role, cue), "Incorrect reference role, order or label")
                history = r["history"]
                require(valid_tokens(history, 4) and history[1:3] == [KEY, cue], "Invalid reference grammar")
                neutral = (history[0], history[-1])
                require(neutral[0] != neutral[1] and all(t in range(reference, reference+256) for t in neutral),
                        "Reference neutral outside its pool")
                if context is None:
                    context = neutral
                    require(not used_ref.intersection(context), "Prototype/calibration contexts reuse tokens")
                    used_ref.update(context)
                require(neutral == context, "Reference context depends on the label or domain")
        counts[name] = dict(evaluation_contexts=16, evaluation_streams=64, reference_contexts=3,
                            reference_streams=192, prototype_contexts=2, calibration_contexts=1,
                            evaluation_cue_multiplicity_per_domain=1)
    require(used_eval.isdisjoint(used_ref), "Reference/evaluation neutral overlap")
    return dict(replicates=counts, evaluation_streams=len(inputs), reference_streams=len(references),
                distinct_evaluation_neutrals=len(used_eval), distinct_reference_neutrals=len(used_ref),
                reference_evaluation_neutral_overlap=0)


def audit_prior(evidence):
    """Check input-only archives and the preceding study's historical-domain receipt."""
    previous = set()
    sources = {}
    for name, expected in PRIOR_INPUTS.items():
        data = (evidence / name).read_bytes()
        digest = sha256(data).hexdigest()
        require(digest == expected, "Historical input checksum differs")
        sources[name] = digest
        for line in data.splitlines():
            r = json.loads(line)
            previous.add(r["cue_id"])
            for key in ("filler_ids", "history", "query", "delay"):
                previous.update(r.get(key, []))
    name = "unseen_v1/inputs-receipt.json"
    data = (evidence / name).read_bytes()
    receipt = json.loads(data)
    require(receipt["inputs_sha256"] == PRIOR_INPUTS["unseen_v1/inputs.jsonl"] and
            receipt["prior_domain"] == [0, 63], "Historical exclusion receipt differs")
    previous.update(range(64))
    sources[name] = sha256(data).hexdigest()
    for _, unseen, evaluation, reference in DESIGN.values():
        for start, length in ((unseen, 32), (evaluation, 256), (reference, 256)):
            require(previous.isdisjoint(range(start, start+length)), "New domain intersects prior study inputs")
    return dict(prior_input_sources_sha256=sources, old_domain_via_prior_receipt=[0, 63],
                previous_covered_token_ids=len(previous), unseen_candidate_overlap=0, fresh_neutral_overlap=0)


def encode_rows(rows):
    return "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    paths = [args.out / name for name in ("inputs.jsonl", "references.jsonl", "inputs-receipt.json")]
    require(not any(p.exists() for p in paths), "Use an empty destination to preserve the frozen files")
    rows, refs = build_design()
    checks = audit_design(rows, refs)
    history = audit_prior(args.evidence)
    inputs, references = encode_rows(rows), encode_rows(refs)
    receipt = dict(inputs_sha256=sha256(inputs).hexdigest(), references_sha256=sha256(references).hexdigest(),
                   seeds={k:v[0] for k,v in DESIGN.items()}, key=KEY, design=checks, historical_exclusion=history,
                   reference_access="Both domains' candidate labels are explicitly enrolled in prototype and calibration contexts.")
    args.out.mkdir(parents=True, exist_ok=True)
    for path, data in zip(paths, (inputs, references, (json.dumps(receipt, indent=2) + "\n").encode("utf-8"))):
        with path.open("xb") as stream:
            stream.write(data)
    print(receipt["inputs_sha256"], receipt["references_sha256"])


if __name__ == "__main__":
    main()
