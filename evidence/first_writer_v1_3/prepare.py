"""Generate the v1.3 first-writer panels from public, hash-pinned input files."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent
SEEDS = {"A": 20270311, "B": 20270312}
UNSEEN = {"A": 16384, "B": 16416}
ODD = tuple(range(33, 64, 2))
PRIOR_SHA = "2bb754d0ff75598fd9c5ce10319b4de52ac965e0afd644b58be2764eaed05cf8"
KEY = 100


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def historical_inputs(evidence):
    """The v1.2 panel pins earlier inputs and contains the original triple exclusion list."""
    source = "qualification_v1_2/panels.json"
    raw = (evidence / source).read_bytes()
    require(sha256(raw).hexdigest() == PRIOR_SHA, "Unexpected v1.2 panel")
    prior = json.loads(raw)
    exclusions = prior["metadata"]["positive_exclusions"]
    banned = set(map(tuple, exclusions["excluded_odd_triples"]))
    old_count = len(banned)
    banned.update(tuple(row["history"][1:]) for row in prior["positive"])
    require(len(banned) == old_count + 32, "Incomplete v1.2 control triples")

    # Archived initial training, decoder and copy-panel IDs are all in 0..63.
    used = set(range(64))
    hashes = dict(prior["metadata"]["historical_domains"]["input_sha256"])
    hashes.update({"matched/inputs.jsonl": exclusions["source_sha256"]["matched_inputs"]})
    studies = []
    for path, digest in sorted(hashes.items()):
        data = (evidence / path).read_bytes()
        require(sha256(data).hexdigest() == digest, "Historical input mismatch: " + path)
        studies.append([json.loads(line) for line in data.splitlines()])
    studies.extend(prior[key] for key in ("keyed", "positive", "references", "mqar", "language"))
    for rows in studies:
        for row in rows:
            for key in ("history", "query", "delay", "delay1", "delay2", "inputs", "tokens", "filler_ids", "labels"):
                used.update(v for v in row.get(key, []) if v >= 0)
            for key in ("cue_id", "other_cue_id", "donor_cue_id"):
                if row.get(key) is not None:
                    used.add(row[key])
    new_ids = set(range(UNSEEN["A"], UNSEEN["B"] + 32))
    require(used.isdisjoint(new_ids), "New cue identities overlap archived streams")
    receipt = dict(source_sha256={source: PRIOR_SHA, **hashes}, archived_id_count=len(used),
                   original_excluded_odd_triples=old_count, v12_excluded_odd_triples=32,
                   total_excluded_odd_triples=len(banned))
    return used, banned, receipt


def neutrals(replica, prior_ids):
    start = 20001 + 1024 * replica
    # Reference contexts and evaluation contexts occupy disjoint half-ranges.
    return ([n for n in range(start, start + 512) if n not in prior_ids],
            [n for n in range(start + 512, start + 1024) if n not in prior_ids])


def make_panels(prior_ids, excluded, receipt):
    keyed, references, positive = [], [], []
    taken = set(excluded)
    for i, (rep, seed) in enumerate(SEEDS.items()):
        rng = random.Random(seed)
        ev_pool, ref_pool = neutrals(i, prior_ids)
        order = rng.sample(range(32), 32)
        ev = rng.sample(ev_pool, 64)
        ref = rng.sample(ref_pool, 6)
        domains = (("familiar", 0), ("unseen", UNSEEN[rep]))
        for j in range(16):
            left, right, delay0, delay1 = ev[j*4:j*4+4]
            for domain, start in domains:
                for lane in (0, 1):
                    cue = start + order[2*j + lane]
                    tid = len(keyed)
                    keyed.append(dict(trial_id=tid, replicate=rep, context_id=16*i+j,
                                      domain=domain, lane=lane, cue_id=cue, donor_trial_id=tid^1,
                                      history=[left, KEY, cue, right], delay=[delay0, delay1], query=[KEY]))
        for j in range(3):
            for domain, start in domains:
                for cue in range(start, start+32):
                    references.append(dict(replicate=rep, domain=domain, ref_id=3*i+j,
                                           role="calibration" if j==2 else "prototype", cue_id=cue,
                                           history=[ref[2*j], KEY, cue, ref[2*j+1]]))
        rng = random.Random(seed + 10_000)
        order = rng.sample(range(32), 32)
        eligible = [t for t in product(ODD, repeat=3) if t not in taken]
        for j, triple in enumerate(rng.sample(eligible, 16)):
            taken.add(triple)
            query = [rng.choice(ODD)]
            for lane in (0, 1):
                cue, tid = order[2*j+lane], len(positive)
                positive.append(dict(trial_id=tid, replicate=rep, context_id=16*i+j, domain="familiar",
                                     lane=lane, cue_id=cue, donor_trial_id=tid^1, history=[cue,*triple], query=query))
    panel = dict(keyed=keyed, references=references, positive=positive,
                 metadata=dict(design="v1.3.0", seeds=SEEDS, unseen_starts=UNSEEN, historical_inputs=receipt))
    validate(panel, prior_ids, excluded)
    return panel


def validate(panel, prior_ids, excluded):
    keyed, references, positive = (panel[k] for k in ("keyed", "references", "positive"))
    require((len(keyed), len(references), len(positive)) == (128, 384, 64), "Panel counts")
    seen_neutrals, control_triples = set(), set(excluded)
    for rows in (keyed, positive):
        for i, row in enumerate(rows):
            twin = rows[i ^ 1]
            require((row["trial_id"], row["lane"], row["donor_trial_id"]) == (i, i % 2, i ^ 1)
                    and row["cue_id"] != twin["cue_id"]
                    and all(row[k] == twin[k] for k in ("replicate","domain","query","context_id")), "Twin alignment")
    for i, rep in enumerate(SEEDS):
        ev_pool, ref_pool = map(set, neutrals(i, prior_ids))
        for j in range(16):
            ctx = 16*i+j
            quartet = keyed[4*ctx:4*ctx+4]
            left, _, _, right = quartet[0]["history"]
            delay = quartet[0]["delay"]
            ns = {left, right, *delay}
            require(len(delay)==2 and len(ns)==4 and ns<=ev_pool and ns.isdisjoint(seen_neutrals), "Evaluation context leakage")
            seen_neutrals.update(ns)
            for lane, row in enumerate(quartet):
                require((row["replicate"], row["context_id"], row["domain"]) ==
                        (rep, ctx, "familiar" if lane<2 else "unseen"), "Keyed stratification")
                require(row["history"] == [left, KEY, row["cue_id"], right] and row["delay"] == delay
                        and row["query"] == [KEY] and (lane < 2 or row["cue_id"] - UNSEEN[rep] == quartet[lane-2]["cue_id"]),
                        "Unmatched keyed grammar or cue offsets")
            pair = positive[2*ctx:2*ctx+2]
            triple = tuple(pair[0]["history"][1:])
            require(len(triple)==3 and all(v in ODD for v in triple) and triple not in control_triples,
                    "Historical or duplicate original-grammar triple")
            control_triples.add(triple)
            for row in pair:
                require((row["replicate"],row["context_id"],row["domain"]) == (rep,ctx,"familiar")
                        and row["history"] == [row["cue_id"],*triple] and len(row["query"])==1
                        and row["query"][0] in ODD, "Positive-control grammar")
        for domain, start in (("familiar", 0), ("unseen", UNSEEN[rep])):
            expected = Counter(range(start, start+32))
            require(Counter(r["cue_id"] for r in keyed if (r["replicate"],r["domain"])==(rep,domain))==expected,
                    "Unbalanced keyed labels")
        require(Counter(r["cue_id"] for r in positive if r["replicate"]==rep)==Counter(range(32)), "Unbalanced control labels")
        for j in range(3):
            rid = 3*i+j
            group = references[64*rid:64*(rid+1)]
            sides = (group[0]["history"][0],group[0]["history"][3])
            ns = set(sides)
            require(len(ns)==2 and ns<=ref_pool and ns.isdisjoint(seen_neutrals), "Reference context leakage")
            seen_neutrals.update(ns)
            for k,row in enumerate(group):
                dom, start = ("familiar",0) if k<32 else ("unseen",UNSEEN[rep])
                cue = start+k%32
                require((row["replicate"],row["domain"],row["ref_id"],row["role"],row["cue_id"],row["history"]) ==
                        (rep,dom,rid,"calibration" if j==2 else "prototype",cue,[sides[0],KEY,cue,sides[1]]),
                        "Reference roles, labels or context depend on cue")


def encode(panel):
    return (json.dumps(panel, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh panel file to create")
    args = parser.parse_args()
    data = encode(make_panels(*historical_inputs(HERE.parent)))
    with args.out.open("xb") as stream:
        stream.write(data)
    print(sha256(data).hexdigest())


if __name__ == "__main__":
    main()
