"""Replay the v1.2.0 decision rules from the sealed inputs and archived observations."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
STAGES = [f"s{i}_{kind}" for i in range(1, 6) for kind in ("input", "deposit", "bank")]
DOMAINS = ("familiar", "unseen")
NATIVE = ("own", "swapped", "zero", "reset", "intact")
MQAR = ("web16", "web64", "reset", "intact", "dictionary")
LANG = ("web", "reset", "intact")
DRAWS, SEED = 20000, 120211


def require(condition, message):
    if not condition:
        raise ValueError(message)


def outcomes(x, y, a, b):
    left, right = x["a"] - x["b"], y["a"] - y["b"]
    def credit(m):
        return float(m > 0) + 0.5 * (m == 0)
    values = {"M": (left-right)/2, "two": (credit(left)+credit(-right))/2}
    for field in ("c", "v"):
        if field in x:
            values[field] = (int(x[field] == a) + int(y[field] == b))/2
    require(all(math.isfinite(v) for v in values.values()), "Nonfinite pair score")
    return values


def record(metrics, prefix, values):
    metrics.update({prefix + "/" + key:float(value) for key, value in values.items()})


def contrast(metrics, prefix, lhs, rhs):
    record(metrics, prefix, {k:lhs[k]-rhs[k] for k in lhs})


def same_ids(rows, inputs):
    expected = {r["trial_id"]:r for r in inputs}
    saved = {r["trial_id"]:r for r in rows}
    require(len(rows) == len(saved) and saved.keys() == expected.keys(), "Trial identities or coverage")
    for i, ref in expected.items():
        require(all(saved[i][k] == v for k,v in ref.items()), "Prediction does not match sealed input")
    return saved


def twin_scores(out, prefix, arms, first, second, cues):
    a,b = cues
    require(set(first) == set(second) == set(arms), "Unexpected scored conditions")
    require(first["own"] == second["swapped"] and second["own"] == first["swapped"] and
            first["zero"] == second["zero"], "Donor or zero control mismatch")
    if "reset" in arms:
        require(first["reset"] == second["reset"], "Query-only control mismatch")
    results = {arm:outcomes(first[arm],second[arm],a,b) for arm in arms}
    for arm, metrics in results.items():
        record(out, prefix+"/"+arm, metrics)
    for control in ("swapped", "zero", "reset"):
        if control in results:
            contrast(out, prefix+"/own-"+control, results["own"], results[control])
    if "intact" in results:
        contrast(out, prefix+"/intact-own", results["intact"], results["own"])


def writer_units(rows, inputs, positive=False):
    saved = same_ids(rows, inputs)
    clusters = defaultdict(dict)
    for i, x in sorted(saved.items()):
        if x["lane"]:
            continue
        y = saved[x["donor_trial_id"]]
        require(y["donor_trial_id"] == i and y["lane"] == 1 and x["cue_id"] != y["cue_id"] and
                all(x[k] == y[k] for k in ("context_id","replicate","domain")), "Incomplete twin")
        core = clusters[x["replicate"]].setdefault(x["context_id"], {})
        dom = x["domain"]
        cues = [x["cue_id"],y["cue_id"]]
        if positive:
            twin_scores(core, "ridge", ("own","swapped","zero"), x["scores"], y["scores"], cues)
            continue
        require(set(x["stages"]) == set(y["stages"]) == set(STAGES), "Incomplete writer observation")
        for stage in STAGES:
            sx, sy = x["stages"][stage], y["stages"][stage]
            require(sx["D"] == sy["D"] and math.isfinite(sx["D"]) and sx["D"] >= 0, "Invalid distance")
            prefix = dom+"/"+stage
            core[prefix+"/D"] = sx["D"]
            twin_scores(core, prefix, ("own","swapped","zero"), {k:v for k,v in sx.items() if k!="D"},
                        {k:v for k,v in sy.items() if k!="D"}, cues)
        twin_scores(core, dom+"/native", NATIVE, x["native"], y["native"], cues)
        twin_scores(core, dom+"/transfer", ("own","swapped","zero"), x["transfer"], y["transfer"], cues)
        for early,late in zip(STAGES,STAGES[1:]):
            core[dom+"/"+early+"-"+late+"/two"] = core[dom+"/"+early+"/own/two"]-core[dom+"/"+late+"/own/two"]
    if not positive:
        for group in clusters.values():
            for c in group.values():
                for stage in STAGES+["native","transfer"]:
                    for field in ("two","c"):
                        c["familiar-unseen/"+stage+"/"+field]=c["familiar/"+stage+"/own/"+field]-c["unseen/"+stage+"/own/"+field]
    return clusters


def summarize(groups, sizes, draws):
    require(all(len(g)==n for g,n in zip(groups,sizes,strict=True)), "Missing independent units")
    flat = [r for g in groups for _,r in sorted(g.items())]
    names = sorted(flat[0])
    require(all(set(r)==set(names) for r in flat),"Unbalanced measurement coverage")
    values = np.array([[r[k] for k in names] for r in flat],dtype=float)
    require(np.isfinite(values).all(),"Nonfinite statistic")
    rng=np.random.default_rng(SEED)
    weights=[]
    for n in sizes:
        idx=rng.integers(n,size=(draws,n))
        counts=np.zeros((draws,n))
        np.add.at(counts,(np.arange(draws)[:,None],idx),1)
        weights.append(counts)
    weights=np.concatenate(weights,axis=1)/len(flat)
    report={}
    for offset in range(0,len(names),24):
        block=values[:,offset:offset+24]
        boot=np.einsum("ij,jk->ik",weights,block,optimize=False)
        limits=np.percentile(boot,[2.5,97.5],axis=0)
        dist=np.percentile(block,[0,25,50,75,100],axis=0)
        for j,k in enumerate(names[offset:offset+24]):
            report[k]={"mean":float(block[:,j].mean()),"ci95":limits[:,j].tolist(),
                       "five_number":dist[:,j].tolist()}
    return {"units":len(flat),"metrics":report}


def family(groups,n,draws):
    require(set(groups)=={"A","B"}, "Missing replication")
    by={r:summarize([groups[r]],[n],draws) for r in ("A","B")}
    by["pooled"]=summarize([groups["A"],groups["B"]],[n,n],draws)
    return by


def mqar_units(rows, cases, facts):
    group=defaultdict(dict)
    references={(r["replicate"],r["context_id"]):r for r in cases if r["fact_count"]==facts}
    indexed={}
    for r in rows:
        if r["facts"]!=facts:
            continue
        key=(r["replicate"],r["context_id"],r["delay"],r["position"])
        require(key not in indexed, "Duplicate MQAR label")
        indexed[key]=r
    consumed=set()
    for (rep,ctx),ref in references.items():
        metrics=group[rep][ctx]={}
        positions=[(i,v) for i,v in enumerate(ref["labels"]) if v!=-100]
        require(len(positions)==facts,"Unexpected MQAR label count")
        for delay in (0,1):
            samples=[]
            for pos,target in positions:
                key=(rep,ctx,delay,pos)
                row=indexed[key]
                require(row["target"]==target and set(row["arms"])==set(MQAR),"MQAR label or arms")
                require(row["boundary_bytes"]["web16"]==16*2048*4 and
                        row["boundary_bytes"]["web64"]==64*2048*4 and
                        row["boundary_bytes"]["intact"]==(2*facts+2*delay)*8, "MQAR carry budget mismatch")
                consumed.add(key)
                samples.append(row)
            by={arm:{s:sum(r["arms"][arm][s]==r["target"] for r in samples)/facts
                     for s in ("c","v")} for arm in MQAR}
            for arm, observed in by.items():
                record(metrics,f"d{delay}/{arm}",observed)
            for arm in ("web16","web64"):
                for ctrl in ("reset","intact"):
                    contrast(metrics,f"d{delay}/{arm}-{ctrl}",by[arm],by[ctrl])
            contrast(metrics,f"d{delay}/web64-web16",by["web64"],by["web16"])
        for arm in MQAR:
            for s in ("c","v"):
                metrics[f"d0-d1/{arm}/{s}"]=metrics[f"d0/{arm}/{s}"]-metrics[f"d1/{arm}/{s}"]
    require(set(indexed)==consumed, "Unexpected MQAR observation")
    return group


def language_units(rows, timings, cases):
    refs={(r["replicate"],r["trial_id"]):r for r in cases}
    require(len(rows)==len(refs)==16 and {(r["replicate"],r["id"]) for r in rows}==set(refs),"Language IDs")
    groups=defaultdict(dict)
    clocks={(r["replicate"],r["batch_id"],r["arm"]):r for r in timings}
    require(len(clocks)==len(timings)==24,"Latency coverage")
    batches=defaultdict(list)
    for row in rows:
        rep=row["replicate"]
        ref=refs[rep,row["id"]]
        require(ref["tokens"]==row["token_ids"] and ref["split"]==row["split"],"Language token mismatch")
        pos=list(range(ref["split"]+1,len(ref["tokens"])))
        require(row["positions"]==pos and row["targets"]==[ref["tokens"][p] for p in pos],"Language target alignment")
        batches[rep,row["batch_id"]].append(row)
    for (rep,batch),ss in batches.items():
        require(len(ss)==2,"Incomplete timing pair")
        out=groups[rep][batch]={}
        for arm in LANG:
            elapsed=clocks[rep,batch,arm]["seconds"]
            require(elapsed>0,"Invalid timing")
            losses=[l for r in ss for l in r["arms"][arm]["nll"]]
            hits=[pred==t for r in ss for pred,t in zip(r["arms"][arm]["v"],r["targets"],strict=True)]
            require(len(losses)==len(hits)==sum(len(r["targets"]) for r in ss) and min(losses)>=0,"Invalid NLL")
            out[arm+"/nll"]=sum(losses)/len(losses)
            out[arm+"/acc"]=sum(hits)/len(hits)
            out[arm+"/seconds"]=elapsed
            out[arm+"/boundary_bytes"]=clocks[rep,batch,arm]["boundary_bytes"]
            out[arm+"/sampled_rss_bytes"]=clocks[rep,batch,arm]["sampled_peak_rss"]
        for ctrl in ("reset","intact"):
            for metric in ("nll","acc"):
                out["web-"+ctrl+"/"+metric]=out["web/"+metric]-out[ctrl+"/"+metric]
            out["web/"+ctrl+"/log_time_ratio"]=math.log(out["web/seconds"]/out[ctrl+"/seconds"])
    return groups


def gates(families):
    results={}
    def add(name, group, rule):
        if group not in families:
            results[name]={"status":"BLOCKED","reason":"measurement incomplete"}
            return
        checks={r:bool(rule(families[group][r]["metrics"])) for r in ("A","B")}
        results[name]={"replications":checks,"status":"PASS" if all(checks.values()) else "FAIL"}
    def strong(m,p):
        return (m[p+"/own/two"]["mean"]>=.65 and m[p+"/own/two"]["ci95"][0]>.5
                and m[p+"/own/M"]["ci95"][0]>0)
    def lift(m,p,field,base,delta):
        return (m[p+"/own/"+field]["mean"]>=base and m[p+"/own/"+field]["ci95"][0]>(1/32 if field=="c" else 0)
                and all(m[p+"/own-"+k+"/"+field]["mean"]>=delta and
                        m[p+"/own-"+k+"/"+field]["ci95"][0]>0 for k in ("swapped","zero")))
    add("original_grammar","positive",lambda m:lift(m,"ridge","c",.40,.20))
    for d in DOMAINS:
        for s in STAGES:
            add("writer/"+d+"/"+s,"writer",lambda m:strong(m,d+"/"+s))
        for early,late in zip(STAGES,STAGES[1:]):
            k=d+"/"+early+"-"+late+"/two"
            add("drop/"+d+"/"+early+"-"+late,"writer",lambda m:strong(m,d+"/"+early) and
                m[k]["mean"]>=.10 and m[k]["ci95"][0]>0)
        add("enrolled/"+d,"writer",lambda m:strong(m,d+"/s5_bank") and lift(m,d+"/s5_bank","c",.20,.10))
        add("no_enrollment/"+d,"writer",lambda m:strong(m,d+"/transfer") and lift(m,d+"/transfer","c",.20,.10))
        for field in ("c","v"):
            add("native/"+d+"/"+field,"writer",lambda m:lift(m,d+"/native",field,.20,.10))
            add("intact/"+d+"/"+field,"writer",lambda m:m[d+"/native/intact/"+field]["mean"]>=.20 and
                m[d+"/native/intact/"+field]["ci95"][0]>(1/32 if field=="c" else 0))
    for stage in STAGES:
        add("familiar_advantage/"+stage,"writer",lambda m:m["familiar-unseen/"+stage+"/two"]["mean"]>=.10
            and m["familiar-unseen/"+stage+"/two"]["ci95"][0]>0)
    cells=[]
    for facts in (2,4):
        fam=f"mqar{facts}"
        add(f"dictionary/{fam}",fam,lambda m:all(m[f"d{delay}/dictionary/v"]["mean"]==1 for delay in (0,1)))
        for delay in (0,1):
            for size in (16,64):
                for scope in ("c","v"):
                    name=f"capacity/{facts}/d{delay}/web{size}/{scope}"
                    p=f"d{delay}/web{size}"
                    add(name,fam,lambda m:m[p+"/"+scope]["mean"]>=.25 and
                        m[p+"-reset/"+scope]["mean"]>=.10 and m[p+"-reset/"+scope]["ci95"][0]>0)
                    cells.append(name)
    for ctrl in ("reset","intact"):
        add("language_quality/"+ctrl,"utility",lambda m:m["web-"+ctrl+"/nll"]["ci95"][1]<=.25
            and m["web-"+ctrl+"/acc"]["ci95"][0]>=-.10)
        add("language_latency/"+ctrl,"utility",lambda m:m["web/"+ctrl+"/log_time_ratio"]["ci95"][1]<=math.log(1.25))
    add("language_carry_bytes","utility",lambda m:m["web/boundary_bytes"]["mean"]<=m["intact/boundary_bytes"]["mean"])
    # These higher-level statements require their specified constituent measurements.
    def dependent(name,requirements):
        missing=[k for k in requirements if results[k]["status"]!="PASS"]
        results[name]={"status":"BLOCKED" if missing else "PASS","unmet":missing}
    dependent("transferable_packet_recall",["original_grammar","no_enrollment/familiar","no_enrollment/unseen"])
    dependent("native_transfer",["transferable_packet_recall","native/familiar/c","native/unseen/c",
                                  "native/familiar/v","native/unseen/v"])
    dependent("capacity_across_grid",["dictionary/mqar2","dictionary/mqar4",*cells])
    dependent("practical_utility",["native_transfer","capacity_across_grid","language_quality/reset",
              "language_quality/intact","language_latency/reset","language_latency/intact","language_carry_bytes"])
    first={d:next((s for s in STAGES if results["writer/"+d+"/"+s]["status"]!="PASS"),None) for d in DOMAINS}
    return results,first


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def analyze(folder, sealed, draws=DRAWS, partial=False):
    panels=json.loads(sealed.read_bytes())
    hashes={"panels.json":hashlib.sha256(sealed.read_bytes()).hexdigest()}
    require(hashes["panels.json"]==(HERE/"panels.sha256").read_text().strip(),"Unexpected sealed data")
    def rows(name):
        file=folder/(name+".jsonl")
        hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
        return read_jsonl(file)
    requests={
        "writer":(16,lambda:writer_units(rows("writer_predictions"),panels["keyed"])),
        "positive":(16,lambda:writer_units(rows("positive_predictions"),panels["positive"],True)),
        "mqar2":(4,lambda:mqar_units(rows("mqar_predictions"),panels["mqar"],2)),
        "mqar4":(4,lambda:mqar_units(rows("mqar_predictions"),panels["mqar"],4)),
        "utility":(4,lambda:language_units(rows("utility_predictions"),rows("utility_timings"),panels["language"])),
    }
    families,errors={},{}
    for name,(n,calc) in requests.items():
        try:
            families[name]=family(calc(),n,draws)
        except (FileNotFoundError,ValueError,KeyError) as exc:
            if not partial:
                raise
            errors[name]=type(exc).__name__
    decisions,first=gates(families)
    return dict(status="partial" if errors else "complete",unavailable=errors,sha256=hashes,
                draws=draws,seed=SEED,families=families,gates=decisions,first_unqualified_stage=first)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=HERE)
    parser.add_argument("--panels",type=Path,default=HERE/"panels.json")
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    print(json.dumps(analyze(args.folder,args.panels,partial=args.allow_partial),allow_nan=False,indent=2))
