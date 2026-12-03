"""Portable recount of role decisions. Operates only on recorded predictions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path

SEEDS = (201, 202)
GRID = set(itertools.product((0, 1), repeat=3))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _record(record, query):
    ids = record["ids"]
    words = record["text"].split()
    require(len(ids) == len(words) and all(type(t) is int and t >= 0 for t in ids),
            "Expected one token per recorded field")
    # Independently locate each training-grammar field in the annotated stimulus.
    # This is an after-the-fact scoring check. It cannot supply deployment roles.
    fields = []
    for options in (("owner","user"), ("field","slot"), ("value","entry")):
        found = [i for i, w in enumerate(words) if w in options]
        require(len(found) == 1, "Ambiguous panel field")
        fields.append(found[0]+1)
    k, r, start = fields
    stop = len(ids)-int(words[-1] == "today")
    vals = list(range(start, stop))
    require(k < len(ids) and r < len(ids) and k != r and
            (start == len(ids) if query else 1 <= len(vals) <= 4), "Invalid field positions")
    expected = [k, r, vals]
    require(expected == [record["key"],record["relation"],record["value"]],
            "Inconsistent panel annotation")
    return (query, tuple(ids)), expected


def _index(book):
    truth, occurrences = {}, []

    def add(record, query, group=None, factors=None):
        token_key, target = _record(record,query)
        require(truth.setdefault(token_key,target) == target, "Conflicting labels for same input")
        if group is not None:
            occurrences.append((token_key,group["group"],factors,group["length"]))

    for r in book["competitors"]:
        add(r,False)
    groups = set()
    for g in book["groups"]:
        require(g["group"] not in groups, "Duplicate twin group")
        groups.add(g["group"])
        add(g["absent"],True)
        factors = set()
        for v in g["variants"]:
            spec = (v["key_pos"], v["value_pos"], v["wording"])
            require(spec not in factors, "Duplicate intervention cell")
            factors.add(spec)
            require(len(v["questions"]) == 2 and set(v["facts"]) == {"0","1"}, "Incomplete twin")
            for i,prompt in enumerate(v["questions"]):
                add(prompt, True, g, spec)
                for a in (0,1):
                    pair = v["facts"][str(a)]
                    require(len(pair) == 2, "Missing reciprocal fact")
                    fact = pair[i]
                    add(fact, False, g, spec)
                    values = [fact["ids"][j] for j in fact["value"]]
                    require(values == g["values"][i^a] and len(values) == g["length"],
                            "Reciprocal value mismatch")
                    for name in ("key","relation"):
                        require(fact["ids"][fact[name]] == prompt["ids"][prompt[name]],
                                "Fact and query address disagree")
        require(factors == GRID, "Missing factorial intervention")
    return truth, occurrences


def _valid(pred, ids, query):
    if pred is None:
        return True
    if not isinstance(pred,list) or len(pred) != 3 or not isinstance(pred[2],list):
        return False
    k,r,vs = pred
    js = [k,r,*vs]
    if not all(type(i) is int and 0 <= i < len(ids) for i in js) or len(set(js)) != len(js):
        return False
    return not vs if query else 1 <= len(vs) <= 4 and vs == list(range(vs[0],vs[0]+len(vs)))


def _summary(records):
    z = Counter()
    for guess, target in records:
        z["n"] += 1
        z["exact"] += int(guess == target)
        z["rejected"] += int(guess is None)
        for j,kind in enumerate(("key","relation","span")):
            if j != 2 or target[2]:
                z[kind] += int(guess is not None and guess[j] == target[j])
    require(z["n"] > 0,"Empty role stratum")
    return {**z, "accuracy":z["exact"]/z["n"]}


def recount(archive, panels):
    rows = defaultdict(dict)
    raw = (archive/"roles.jsonl").read_bytes()
    for line in raw.splitlines():
        item = json.loads(line)
        split, seed, query = (item[k] for k in ("split","seed","query"))
        ids, pred, expected = (item[k] for k in ("ids","predicted","expected"))
        require(type(query) is bool and type(seed) is int and seed in SEEDS and
                all(type(i) is int for i in ids), "Invalid role input")
        key = (query,tuple(ids))
        bucket = rows[split, seed]
        require(key not in bucket, "Duplicate role prediction")
        require(_valid(pred,ids,query) and expected is not None and _valid(expected,ids,query),
                "Invalid role result")
        bucket[key] = (pred,expected)
    splits = {s for s, _ in rows}
    require(splits in ({"dev"},{"A","B"}), "Unexpected or incomplete role split")
    seal = "A" in splits
    require(set(rows) == set(itertools.product(splits,SEEDS)), "Incomplete seed coverage")
    if archive.name in ("fit","seal"):
        require(seal == (archive.name == "seal"), "Wrong stage for role book")
    manifest = _read(panels/"sha256.json")
    result, gates = {}, {}
    for s in sorted(splits):
        name = s+".json"
        data = (panels/name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == manifest[name], "Panel digest mismatch")
        book = json.loads(data)
        require(book["split"] == s,"Wrong panel book")
        truth, occurrences = _index(book)
        for seed in SEEDS:
            observed = rows[s,seed]
            require(set(observed) == set(truth), "Missing or extra role input")
            require(all(observed[k][1] == v for k,v in truth.items()),"Role annotation mismatch")
            unique = {}
            strata = defaultdict(list)
            for flag, kind in ((False,"store"),(True,"query")):
                unique[kind] = _summary(v for k,v in observed.items() if k[0] == flag)
            for key, group, factors, length in occurrences:
                mode = "query" if key[0] else "store"
                for factor,val in zip(("key_pos","value_pos","wording","length"),(*factors,length),strict=True):
                    strata[f"{mode}/{factor}/{val}"].append(observed[key])
                strata["%s/k%d_v%d_w%d/l%d" % (mode,*factors,length)].append(observed[key])
            label = f"{s}/{seed}"
            gates[label] = all(100*x["exact"] >= 95*x["n"] for x in unique.values())
            result[label] = dict(unique=unique, twin_groups=len(book["groups"]),
                                 repeated_variant_strata={k:_summary(v) for k,v in sorted(strata.items())})
    if seal:
        registered = _read(archive/"summary.json")["structural"]
        require(all(type(x) is bool for x in registered.values()) and registered == gates,
                "Structural decision disagrees with archived predictions")
    return dict(stage="seal" if seal else "fit", role_rows=sum(map(len,rows.values())),
                sha256=hashlib.sha256(raw).hexdigest(), structural=gates, results=result,
                scope="Unique query and STORE gates include absent queries and competing writes. "
                      "Variant strata include only factorial twin stimuli, with repeated question "
                      "inputs retained in their matched interventions. Length means associated "
                      "value length. These are descriptive counts, not independent observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","panels","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    report = recount(args.archive,args.panels)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,allow_nan=False,indent=2)
        f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("results","scope")}))
