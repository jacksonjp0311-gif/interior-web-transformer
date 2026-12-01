"""Independent diagnostic recount over released raw twin score rows and immutable inputs."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np


STAGES = ("store", "d1", "d2", "pre", "post_write", "post_readonly")
TRANS = (("store","d1"), ("d1","d2"), ("d2","pre"), ("pre","post_write"), ("pre","post_readonly"),
         ("store","d2"), ("store","pre"), ("store","post_write"))
MODES = ("own","swapped","zero")
NATIVE = ("write_own","write_swapped","write_zero","readonly_own","readonly_swapped","readonly_zero",
          "untouched","intact","oracle")
DOM = ("familiar", "unseen")


def require(value, label):
    if not value:
        raise ValueError(label)


def read(path):
    data = path.read_bytes()
    return [json.loads(line) for line in data.splitlines()], sha256(data).hexdigest()


def lookup(root, keys):
    for key in keys:
        root = root[key]
    return root


def score(pair, preds):
    margins = [p["a"] - p["b"] for p in preds]
    credit0 = 0.5 * (1 + np.sign(margins[0]))
    credit1 = 0.5 * (1 - np.sign(margins[1]))
    values = dict(M=(margins[0]-margins[1])/2, balanced_2afc=(credit0+credit1)/2)
    for field in ("c","v"):
        if field in preds[0]:
            values["exact_"+field] = sum(r["cue_id"] == p[field] for r,p in zip(pair,preds))/2
    return values


def context_values(rows):
    require(len(rows) == 4, "Incomplete matched context")
    obs = {}
    for d in DOM:
        pair = sorted((r for r in rows if r["domain"] == d), key=lambda r:r["lane"])
        require([r["lane"] for r in pair] == [0,1] and
                pair[0]["donor_trial_id"] == pair[1]["trial_id"] and pair[1]["donor_trial_id"] == pair[0]["trial_id"],
                "Invalid twins")
        head = ("domains", d)
        def put(key, preds):
            for field, value in score(pair, preds).items():
                obs[head + key + (field,)] = value

        readers = ["template","embed"] + (["ridge"] if d == "familiar" else [])
        for stage in STAGES:
            snapshots = [r["bank"][stage] for r in pair]
            D = snapshots[0]["D"]
            require(D == snapshots[1]["D"] and D >= 0, "Within-twin D mismatch")
            obs[head + ("bank",stage,"D")] = D
            for reader in readers:
                left, right = (s[reader] for s in snapshots)
                require(left["own"] == right["swapped"] and right["own"] == left["swapped"]
                        and left["zero"] == right["zero"], "Reciprocal donor or zero control")
                for mode in MODES:
                    put(("bank",stage,reader,mode), [p[mode] for p in (left,right)])
                fields = ("M","balanced_2afc","exact_c","exact_v") if reader=="embed" else ("M","balanced_2afc","exact_c")
                for control in ("swapped","zero"):
                    for field in fields:
                        root = head+("bank",stage,reader)
                        obs[root+("own_minus_"+control,field)] = obs[root+("own",field)] - obs[root+(control,field)]
        require(all(r["bank"]["d2"] == r["bank"]["pre"] == r["bank"]["post_readonly"] for r in pair),
                "Immutable-stage snapshots differ")
        native = [r["native"] for r in pair]
        for prefix in ("write","readonly"):
            require(all(native[i][prefix+"_own"] == native[1-i][prefix+"_swapped"] for i in (0,1))
                    and native[0][prefix+"_zero"] == native[1][prefix+"_zero"], "Native donor/zero control")
        require(native[0]["untouched"] == native[1]["untouched"], "Matched reset controls")
        for arm in NATIVE:
            put(("native",arm), [p[arm] for p in native])
        pairs = [(p+"_own",p+"_"+c) for p in ("write","readonly") for c in ("swapped","zero")]
        pairs += [("intact","write_own"),("intact","untouched"),("oracle","intact")]
        for left,right in pairs:
            for field in ("M","balanced_2afc","exact_c","exact_v"):
                obs[head+("native_paired_controls",left+"_minus_"+right,field)] = (
                    obs[head+("native",left,field)] - obs[head+("native",right,field)])
        for early,late in (*TRANS,("post_readonly","post_write")):
            for reader in readers:
                obs[head+("paired_2afc_differences",reader,early+"_minus_"+late)] = (
                    obs[head+("bank",early,reader,"own","balanced_2afc")] -
                    obs[head+("bank",late,reader,"own","balanced_2afc")])
        for mode in MODES:
            for field in ("M","balanced_2afc","exact_c","exact_v"):
                obs[head+("native_readonly_minus_standard","readonly_"+mode+"_minus_write_"+mode,field)] = (
                    obs[head+("native","readonly_"+mode,field)] - obs[head+("native","write_"+mode,field)])
    for stage in STAGES:
        for reader in ("template","embed"):
            key = ("bank",stage,reader,"own","balanced_2afc")
            obs[("domain_contrasts",stage,reader)] = obs[("domains","familiar")+key] - obs[("domains","unseen")+key]
    for arm in NATIVE:
        key = ("native",arm,"balanced_2afc")
        obs[("domain_contrasts","native",arm)] = obs[("domains","familiar")+key] - obs[("domains","unseen")+key]
    return obs


def stats(observations, groups, expected):
    # Generate the original indices, then average the gathered per-context scores.
    # No production analyzer utilities, score matrices, or multiplicity weights are used.
    rng = np.random.default_rng(25011)
    blocks = [rng.choice(group, size=(20_000, len(group)), replace=True) for group in groups]
    draws = np.concatenate(blocks, axis=1)
    combined = [c for g in groups for c in g]
    columns = {}
    n_intervals = 0
    for key in observations[combined[0]]:
        vector = np.full(32, np.nan)
        vector[combined] = [observations[c][key] for c in combined]
        values = vector[combined]
        avg = float(np.mean(values))
        source = lookup(expected,key)
        require(isclose(avg,source["mean"],rel_tol=1e-11,abs_tol=1e-12), "Mean mismatch: "+str(key))
        if key[-1] in ("exact_c","exact_v") and "hits" in source:
            require(source["hits"] == round(2*sum(values)) and source["streams"] == 2*len(values),
                    "Exact count mismatch: "+str(key))
        ci = np.percentile(vector[draws].mean(axis=1), [2.5,97.5])
        require(np.allclose(ci,source["ci95"],rtol=1e-10,atol=1e-12),"Interval mismatch: "+str(key))
        n_intervals += 1
        if "quantiles" in source:
            q = np.percentile(values,[0,25,50,75,100])
            require(np.allclose(q,[source["quantiles"][k] for k in ("min","q25","median","q75","max")]),
                    "Raw distribution mismatch: "+str(key))
            require(source["positive_zero_negative"] == [int((values>0).sum()), int((values==0).sum()),
                                                          int((values<0).sum())], "Sign count mismatch")
        columns[key] = (avg, ci)
    return columns,n_intervals


def gates(cols):
    def strong(root):
        acc, ci = cols[root+("balanced_2afc",)]
        return bool(acc>=0.65 and ci[0]>.5 and cols[root+("M",)][1][0]>0)
    def material(key):
        avg, ci = cols[key]
        return bool(avg>=.10 and ci[0]>0)
    out = {"by_domain":{}, "familiar_minus_unseen":{}}
    for domain in DOM:
        h = ("domains",domain)
        readers = ("template","embed","ridge") if domain=="familiar" else ("template","embed")
        bank = {s:{r:strong(h+("bank",s,r,"own")) for r in readers} for s in STAGES}
        native = {a:strong(h+("native",a)) for a in NATIVE}
        losses = {e+"_minus_"+l:bank[e]["template"] and material(h+("paired_2afc_differences","template",e+"_minus_"+l))
                  for e,l in TRANS}
        interference = losses["pre_minus_post_write"] and material(h+("paired_2afc_differences","template",
                                                                         "post_readonly_minus_post_write"))
        readout = bool(all(b["template"] for b in bank.values()) and not native["write_own"] and
                       cols[h+("native","write_own","balanced_2afc")][1][1]<.65)
        out["by_domain"][domain] = dict(strong_bank=bank, strong_native=native, material_template_decline=losses,
                                        query_interference=interference,native_readout_failure=readout)
    for stage in (*STAGES,"native"):
        names = NATIVE if stage=="native" else ("template","embed")
        out["familiar_minus_unseen"][stage] = {r:material(("domain_contrasts",stage,r)) for r in names}
    return out


def combine(a,b):
    return {k:combine(v,b[k]) for k,v in a.items()} if isinstance(a,dict) else a and b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?", default=Path(__file__).resolve().parent,
                        help="Completed diagnostic evidence directory (defaults to this package)")
    args = parser.parse_args()
    rows, digest = read(args.package/"predictions.jsonl")
    ins, in_digest = read(args.package/"inputs.jsonl")
    report = json.loads((args.package/"summary.json").read_bytes())
    require(digest == report["predictions_sha256"] and in_digest == report["inputs_sha256"], "Input/outcome digest")
    require(len(rows) == 128 and report["status"]=="complete", "This recount expects a complete fixed panel")
    require({r["trial_id"] for r in rows} == set(range(128)), "Duplicate or missing trial ID")
    ctx = defaultdict(list)
    for row in rows:
        require(all(row[k]==v for k,v in ins[row["trial_id"]].items()), "Outcome input mismatch")
        ctx[row["context_id"]].append(row)
    vectors = {c:context_values(v) for c,v in ctx.items()}
    groups = [list(range(16)), list(range(16,32))]
    flags, result = {}, {}
    for name, blocks in (("A",groups[:1]),("B",groups[1:]),("pooled",groups)):
        expected = report["pooled_exploratory"] if name=="pooled" else report["by_replicate"][name]
        cols, nci = stats(vectors,blocks,expected)
        highlight = {}
        for dom in DOM:
            head = ("domains",dom)
            highlight[dom] = {
                "D": [cols[head+("bank",s,"D")][0] for s in STAGES],
                "template_2afc":[cols[head+("bank",s,"template","own","balanced_2afc")][0] for s in STAGES],
                "template_M":[cols[head+("bank",s,"template","own","M")][0] for s in STAGES],
                "template_exact_c":[cols[head+("bank",s,"template","own","exact_c")][0] for s in STAGES],
                "native": {a:[cols[head+("native",a,m)][0] for m in ("balanced_2afc","exact_c","exact_v")]
                           for a in ("write_own","readonly_own","untouched","intact","oracle")},
            }
        result[name]=dict(means_checked=len(cols),intervals_checked=nci,results=highlight)
        if name != "pooled":
            flags[name] = gates(cols)
            raw = report["qualification"]["per_replicate"][name]
            for dom, measures in flags[name]["by_domain"].items():
                source = raw["by_domain"][dom]
                for s, methods in measures["strong_bank"].items():
                    require(all(source["strong_bank"][s][r]["met"] == value for r,value in methods.items()),
                            "Replicate bank gate mismatch")
                for label in ("strong_native","material_template_decline"):
                    require(all(source[label][k]["met"] == v for k,v in measures[label].items()),"Replicate gate mismatch")
                for gate in ("native_readout_failure","query_interference"):
                    require(source[gate]["met"] == measures[gate],"Replicate diagnosis mismatch")
            require(raw["familiar_minus_unseen"] == flags[name]["familiar_minus_unseen"], "Replicate domain gate")
    result["replicated"] = combine(flags["A"], flags["B"])
    require(report["qualification"]["both_replicates"] == result["replicated"],"Replicated decisions mismatch")
    print(json.dumps({
        "means_checked": sum(result[group]["means_checked"] for group in ("A", "B", "pooled")),
        "intervals_checked": sum(result[group]["intervals_checked"] for group in ("A", "B", "pooled")),
        "replication_decisions_match": True,
    }))


if __name__ == "__main__":
    main()
