"""Independent score recount. It uses the raw synthetic score arrays and no study analysis code."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL_SHA = "e2292915694be87cb37500e0d994b96c0a3e4628fcca52c9f683a9f472098cc3"
ARMS = ("own", "swapped", "zero")

def check(ok, text):
    if not ok:
        raise ValueError(text)

def close(a, b, label):
    if not np.allclose(a, b, rtol=2e-8, atol=2e-9, equal_nan=False):
        raise ValueError(label)

def json_file(path):
    return json.loads(path.read_bytes())

def score(row, twin, record):
    start = row["cue_id"] // 32 * 32
    i = row["cue_id"] - start
    j = twin["cue_id"] - start
    values = np.asarray(record["scores"], dtype=float)
    check(values.shape == (32,) and np.all(np.isfinite(values)), "Candidate vector")
    left, right = (j, i) if row["lane"] else (i, j)
    close(values[[left, right]], [record["a"], record["b"]], "Twin score order")
    winner = int(np.argmax(values))
    check(start + winner == record["c"], "Candidate winner")
    gap = values[i] - values[j]
    top = values.max()
    loss = top - values[i] + np.log(np.exp(values - top).sum())
    answer = dict(M=gap, two=(1 + np.sign(gap)) / 2, c=float(i == winner), ce=loss, true_logit=values[i])
    if "v" in record:
        answer["v"] = float(record["v"] == row["cue_id"])
        answer["full_ce"] = record["logsumexp"] - values[i]
    return answer

def scores_for(row, twin, positive):
    result = {}
    def add(path, rec):
        result.update({path+"/"+k: v for k, v in score(row, twin, rec).items()})
    def three(path, rec):
        for arm in ARMS:
            add(path+"/"+arm, rec[arm])
        measures = [k.rsplit("/", 1)[-1] for k in result if k.startswith(path+"/own/")]
        for arm in ARMS[1:]:
            for m in measures:
                result[path+"/own-"+arm+"/"+m] = result[path+"/own/"+m] - result[path+"/"+arm+"/"+m]
    if positive:
        three("ridge",row["scores"])
        return result
    domain = row["domain"]+"/"
    for section in ("stages", "components", "intervention_stages", "native"):
        for name, rec in row[section].items():
            three(domain+section+"/"+name,rec)
    for name in ("intact","reset"):
        add(domain+name,row[name])
    for name, data in row["delays"].items():
        for which in ("bank","native"):
            three(domain+"delay/"+name+"/"+which,data[which])
        if "intact" in data:
            add(domain+"delay/"+name+"/intact",data["intact"])
    def delta(path, earlier, later, fields):
        for m in fields:
            result[domain+path+"/"+m] = result[domain+earlier+"/own/"+m]-result[domain+later+"/own/"+m]
    chain=("pre","post","mix","projected","injected","residual")
    for a,b in (*zip(chain,chain[1:]),("pre","injected")):
        delta("source/"+a+"-"+b,"stages/"+a,"stages/"+b,("M","two","c","ce"))
    for a,b in (("d0","frozen2"),("d0","update2"),("frozen2","update2")):
        for which in ("bank","native"):
            fields=("M","two","c","ce")+(("v","full_ce") if which=="native" else ())
            delta("delay_delta/"+a+"-"+b+"/"+which,"delay/"+a+"/"+which,"delay/"+b+"/"+which,fields)
    for name in row["native"]:
        if name.startswith("ordinary_"): continue
        baseline="ordinary_"+name.split("_")[-1]
        for sec in ("intervention_stages","native"):
            fields=("M","two","c","ce")+(("v","full_ce") if sec=="native" else ())
            delta("vs_ordinary/"+sec+"/"+name,sec+"/"+name,sec+"/"+baseline,fields)
    return result

def context_rows(raw, cases, positive):
    by = {r["trial_id"]:r for r in raw}
    check(len(by)==len(cases)==len(raw),"Lane count")
    out=defaultdict(lambda:defaultdict(dict))
    for c in cases:
        r=by[c["trial_id"]]
        check(all(r[k]==v for k,v in c.items()),"Manifest mismatch")
        if r["lane"]: continue
        t=by[c["donor_trial_id"]]
        left=scores_for(r,t,positive)
        right=scores_for(t,r,positive)
        check(left.keys()==right.keys(),"Twin score coverage")
        item=out[r["replicate"]][r["context_id"]]
        check(not (set(left)&set(item)),"Duplicate context")
        item.update({k:(left[k]+right[k])/2 for k in left})
    return out

def quantile_check(groups, expected, draws):
    rows=[u for rep in groups for _,u in sorted(rep.items())]
    fields=sorted(rows[0])
    check(all(set(u)==set(fields) for u in rows),"Cluster measurement count")
    rng=np.random.default_rng(150511)
    # Index each resampled context by multiplicity; both lanes already stay together.
    n=len(rows)
    ix = np.concatenate([rng.integers(0,16,(draws,16)) + offset for offset in range(0,n,16)],axis=1)
    weights = np.stack([(ix==j).sum(axis=1) for j in range(n)],axis=1)/n
    for offset in range(0,len(fields),32):
        names=fields[offset:offset+32]
        data=np.array([[u[k] for k in names] for u in rows])
        intervals=np.quantile(np.einsum("ij,jk->ik",weights,data,optimize=False),[.025,.975],axis=0)
        close(data.mean(axis=0),[expected[k]["mean"] for k in names],"Mean from raw lanes")
        close(intervals.T,[expected[k]["ci95"] for k in names],"Paired percentile interval")
        close(np.percentile(data,[0,25,50,75,100],axis=0).T,[expected[k]["five_number"] for k in names],"Distributions")
    return len(fields)

def entropy_error(p):
    return -sum(q*math.log2(q) for q in (p,1-p) if q)

def verify_bounds(summary, fam, key, reps, groups):
    count=0
    for path,obs in summary["derived"][fam][key]["bounds"].items():
        fano=[]; ll=[]
        for rep in reps:
            block=list(groups[rep].values())
            acc=sum(u[path+"/c"] for u in block)/len(block)
            ce=sum(u[path+"/ce"] for u in block)/len(block)
            fano.append(5-entropy_error(acc)-(1-acc)*math.log2(31))
            ll.append(5-ce/math.log(2))
        close(np.mean(fano),obs["fano_bits"]["value"],"Fano plug-in")
        close(np.mean(ll),obs["logloss_bits"]["value"],"Log-loss plug-in")
        count+=2
    return count

def verify_decisions(summary):
    gates=summary["gates"]
    def observed(key, rep):
        family=summary["families"]["positive" if key=="original_grammar" else "writer"][rep]["metrics"]
        def metric(path): return family[path]
        def positive(path): return metric(path)["ci95"][0] > 0
        def advantage(path, floor):
            return metric(path)["mean"] >= floor and positive(path)
        def strong(path):
            return (metric(path+"/own/two")["mean"] >= .65 and metric(path+"/own/two")["ci95"][0] > .5
                    and positive(path+"/own/M"))
        def arm_gains(path, measure, floor):
            return all(advantage(path+"/own-"+arm+"/"+measure,floor) for arm in ("swapped","zero"))
        if key == "original_grammar":
            return metric("ridge/own/c")["mean"]>=.4 and metric("ridge/own/c")["ci95"][0]>1/32 and arm_gains("ridge","c",.2)
        kind,domain,*args=key.split("/")
        stage=domain+"/stages/"
        if kind=="first_control":
            p=stage+"first"
            return strong(p) and metric(p+"/own/c")["mean"]>=.4 and arm_gains(p,"c",.2)
        if kind=="strong": return strong(stage+args[0])
        if kind=="drop":
            source=args[0].split("-")[0]
            return strong(stage+source) and advantage(domain+"/source/"+args[0]+"/two",.1)
        if kind=="delay_bank": return strong(domain+"/delay/"+args[0]+"/bank")
        mode=args[0]
        if kind=="reader_gain":
            p=domain+"/intervention_stages/"+mode
            return strong(p) and advantage(domain+"/vs_ordinary/intervention_stages/"+mode+"/two",.1) and arm_gains(p,"two",0)
        name=domain+"/native/"+mode
        if kind=="native_bank":
            return positive(name+"/own/M") and metric(name+"/own/"+args[1])["mean"] >= .2 and arm_gains(name,args[1],.1)
        if kind=="native_gain": return advantage(domain+"/vs_ordinary/native/"+mode+"/"+args[1],.1)
        raise ValueError("Unexpected independent gate "+key)
    def dependencies(key):
        name,domain,*rest=key.split("/")
        if name=="baseline_reproduced": return ["original_grammar","first_control/"+domain,"drop/"+domain+"/pre-injected"]
        if name=="reader_rescue": return ["baseline_reproduced/"+domain,"reader_gain/"+domain+"/"+rest[0]]
        if name=="native_rescue":
            tail="/".join([domain,*rest])
            return ["baseline_reproduced/"+domain,"native_bank/"+tail,"native_gain/"+tail]
        raise ValueError("Unknown dependent claim "+key)
    for key,record in gates.items():
        if "replications" in record:
            if record["status"]=="INCOMPLETE":
                check(not record["replications"],key)
                continue
            votes={r:bool(observed(key,r)) for r in ("A","B")}
            check(votes==record["replications"] and ("PASS" if all(votes.values()) else "FAIL")==record["status"],key)
        else:
            missing=[item for item in dependencies(key) if gates[item]["status"]!="PASS"]
            check(missing==record["unmet"] and ("BLOCKED" if missing else "PASS")==record["status"],key)
    for d,diag in summary["diagnosis"].items():
        chain=["pre","post","mix","projected","injected","residual"]
        changes=[a+"-"+b for a,b in zip(chain,chain[1:])]
        first_drop=next((x for x in changes if gates["drop/"+d+"/"+x]["status"]=="PASS"),None)
        first_miss=next((x for x in chain if gates["strong/"+d+"/"+x]["status"]!="PASS"),None)
        check(diag==dict(first_unqualified=first_miss,earliest_replicated_drop=first_drop),d)
    return dict(Counter(r["status"] for r in gates.values()))

def verify(folder):
    manifest=json_file(folder/"archive_sha256.json")
    for name, sha in manifest.items():
        check(Path(name).name==name,"Path in manifest")
        data=(folder/name).read_bytes()
        if name.endswith(".md"): data=data.replace(b"\r\n",b"\n")
        check(hashlib.sha256(data).hexdigest()==sha,"Hash mismatch "+name)
    check(manifest["panels.json"]==PANEL_SHA,"Input digest")
    panel=json_file(folder/"panels.json")
    summary=json_file(folder/"summary.json")
    check(summary["draws"]==20000 and summary["seed"]==150511,"Sampling receipt")
    checked=bounds=0
    for fam,name,sub in (("writer","writer_predictions.jsonl","keyed"),("positive","positive_predictions.jsonl","positive")):
        if fam not in summary["families"]: continue
        raw=[json.loads(line) for line in (folder/name).read_bytes().splitlines()]
        strata=defaultdict(Counter)
        for r in raw: strata[r["replicate"],r["domain"]][r["cue_id"]]+=1
        check(all(sorted(c.values())==[1]*32 for c in strata.values()),"Nonuniform identity prior")
        group=context_rows(raw,panel[sub],fam=="positive")
        for key,reps in (("A",("A",)),("B",("B",)),("pooled",("A","B"))):
            metrics=summary["families"][fam][key]["metrics"]
            checked+=quantile_check([group[r] for r in reps],metrics,20000)
            bounds+=verify_bounds(summary,fam,key,reps,group)
    return dict(archive_hashes=len(manifest),score_means=checked,interval_endpoints=checked*2,
                distribution_quantiles=checked*5,information_point_estimates=bounds,
                gate_status_counts=verify_decisions(summary))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder",type=Path,default=HERE)
    print(json.dumps(verify(ap.parse_args().folder),indent=2))
