"""Offline paired analysis of the prespecified bank transport experiment."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, SHUFFLE_SEED, DRAWS = 140411, 140412, 20_000
REPS = ("A", "B")
DOMAINS = ("familiar", "unseen")
SITES = (1, 3, 5)
ARMS = ("own", "swapped", "zero")
CORE = ("M", "two", "c")
BANKS = tuple(f"bank{i}" for i in range(1, 6))
INJECTIONS = tuple(f"inj{i}" for i in SITES)
RESIDUALS = tuple(f"res{i}" for i in SITES)
STAGES = ("first", *BANKS, *INJECTIONS, *RESIDUALS)
LENSES = tuple(f"{method}{i}" for method in ("logit", "jac") for i in SITES) + ("native",)
BANK_PATH = ("first", *BANKS)
PRIMARY_PATH = (*BANK_PATH, "inj1", "res1", "native")
EDGES = tuple(dict.fromkeys([*zip(PRIMARY_PATH, PRIMARY_PATH[1:]),
                            *((f"inj{i}", f"res{i}") for i in SITES),
                            *((f"res{i}", "native") for i in SITES),
                            ("res1", "res3"), ("res3", "res5")]))
# Share the proven twin and bootstrap definitions; isolate this instance's seed.
spec = importlib.util.spec_from_file_location("v14_prior", HERE.parent/"first_writer_v1_3"/"analyze.py")
v13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v13)
old = v13.previous
old.SEED = SEED
require = old.require


def checked_score(score, allowed, cues, full):
    require(set(score) == ({"a","b","c","v","scores"} if full else {"a","b","c"}),
            "Missing score or unexpected outcome")
    require(type(score["c"]) is int and score["c"] in allowed and
            all(isinstance(score[k],(int,float)) and math.isfinite(score[k]) for k in ("a","b")),
            "Malformed candidate record")
    if full:
        vector = np.asarray(score["scores"], dtype=float)
        require(vector.shape == (32,) and np.isfinite(vector).all() and
                score["c"] == allowed[vector.argmax()] and type(score["v"]) is int and score["v"] >= 0,
                "Inconsistent candidate logits or winners")
        require(all(vector[allowed.index(cue)] == score[k] for cue,k in zip(cues,("a","b"))),
                "Twin logit ordering")
        if score["v"] in allowed:
            require(score["v"] == score["c"], "Full and restricted winners conflict")


def checked_arms(metrics, prefix, left, right, cues, allowed, full):
    for rec in (left,right):
        require(set(rec) == set(ARMS), "Wrong arm set")
        for score in rec.values(): checked_score(score, allowed, cues, full)
    old.twin_scores(metrics,prefix,ARMS,left,right,cues)
    if full:
        for scope in ("c","v"):
            for ctrl in ("swapped","zero"):
                # Hit-level contingency distinguishes equal counts from equal lane decisions.
                wins = [(lane["own"][scope] == cue,lane[ctrl][scope] == cue)
                        for lane,cue in zip((left,right),cues)]
                for name, pair in (("common_correct",(True,True)),("own_only",(True,False)),
                                   ("control_only",(False,True))):
                    metrics[f"{prefix}/own-{ctrl}/{scope}_{name}"] = wins.count(pair)/2
                metrics[f"{prefix}/own-{ctrl}/{scope}_winner_changed"] = sum(
                    rec["own"][scope] != rec[ctrl][scope] for rec in (left,right))/2


def eval_units(rows, inputs, positive=False):
    indexed = old.same_ids(rows,inputs)
    groups = defaultdict(dict)
    alphabets = defaultdict(set)
    for row in inputs:
        alphabets[row["replicate"],row["domain"]].add(row["cue_id"])
    seen = set()
    for tid,left in sorted(indexed.items()):
        if left["lane"] != 0: continue
        right = indexed[left["donor_trial_id"]]
        rep,dom,cid = left["replicate"],left["domain"],left["context_id"]
        require(right["lane"] == 1 and right["donor_trial_id"] == tid and
                all(right[k] == left[k] for k in ("replicate","domain","context_id")) and
                (rep,dom,cid) not in seen and dom in DOMAINS, "Invalid twin pairing")
        seen.add((rep,dom,cid))
        u = groups[rep].setdefault(cid,{})
        cues = (left["cue_id"],right["cue_id"])
        allowed = sorted(alphabets[rep,dom])
        require(cues[0] != cues[1] and len(allowed)==32, "Invalid cue universe")
        if positive:
            checked_arms(u,"ridge",left["scores"],right["scores"],cues,allowed,False)
            continue
        for family,items in (("stages",STAGES),("lenses",LENSES)):
            require(set(left[family]) == set(right[family]) == set(items), "Incomplete stage coverage")
            for name in items:
                prefix = f"{dom}/{name}"
                one,two = left[family][name],right[family][name]
                if family == "stages":
                    distance = one["D"]
                    require(distance == two["D"] and math.isfinite(distance) and distance >= 0,
                            "Mismatched twin distance")
                    u[prefix+"/D"] = distance
                    one,two = ({k:v for k,v in row.items() if k != "D"} for row in (one,two))
                checked_arms(u,prefix,one,two,cues,allowed,family=="lenses")
        for arm in ("intact","reset"):
            one,two = left[arm],right[arm]
            for rec in (one,two): checked_score(rec,allowed,cues,True)
            if arm == "reset": require(one==two,"Reset query differs between twins")
            old.record(u,f"{dom}/{arm}",old.outcomes(one,two,*cues))
            for metric in (*CORE,"v"):
                u[f"{dom}/native-{arm}/{metric}"] = u[f"{dom}/native/own/{metric}"] - u[f"{dom}/{arm}/{metric}"]
        # At an identical query, swapping whole banks exchanges twin logits.
        # The symmetric native margin equals the mean own-minus-donor true-token logit.
        native_a,native_b = (r["lenses"]["native"] for r in (left,right))
        target_shift = ((native_a["own"]["a"]-native_a["swapped"]["a"]) +
                        (native_b["own"]["b"]-native_b["swapped"]["b"]))/2
        require(math.isclose(target_shift,u[f"{dom}/native/own/M"],rel_tol=1e-9,abs_tol=1e-9),
                "Native counterfactual paired logit identity")
        u[f"{dom}/native/own-swapped/true_logit"] = target_shift
        for a,b in EDGES:
            for k in CORE:
                u[f"{dom}/{a}-{b}/{k}"] = u[f"{dom}/{a}/own/{k}"] - u[f"{dom}/{b}/own/{k}"]
    require(len(seen)*2 == len(rows),"Missing twin")
    if not positive:
        for rep,contexts in groups.items():
            for cid,u in contexts.items():
                require(all((rep,d,cid) in seen for d in DOMAINS),"Unmatched familiar/unseen context")
    return groups


def components(pred, actual):
    p,y = np.asarray(pred,dtype=float),np.asarray(actual,dtype=float)
    require(p.shape == y.shape == (32,) and np.isfinite([p,y]).all(), "Invalid candidate delta")
    return np.array([np.dot(y,y),np.dot(p,p),np.dot(p,y),np.dot(p-y,p-y),len(y)])


def ratio_values(sums):
    obs,pred,dot,err,count = np.asarray(sums).T
    with np.errstate(divide="ignore",invalid="ignore"):
        return {"nrmse":np.sqrt(err/obs), "cosine":dot/np.sqrt(obs*pred),
                "rmse_logits":np.sqrt(err/count),"actual_rms_logits":np.sqrt(obs/count),
                "pred_rms_logits":np.sqrt(pred/count)}


def ratio_report(parts, draws, bootstrap):
    flat = np.vstack(parts)
    total = flat.sum(axis=0)
    stats = {k:{"value":float(v) if np.isfinite(v) else None,"ci95":None}
             for k,v in ratio_values(total).items()}
    if bootstrap:
        rng = np.random.default_rng(SEED)
        sampled = np.zeros((draws,5))
        for block in parts:
            sampled += block[rng.integers(len(block),size=(draws,len(block)))].sum(axis=1)
        for k,v in ratio_values(sampled).items():
            valid = v[np.isfinite(v)]
            stats[k]["defined_draws"] = int(len(valid))
            if len(valid) == draws:
                stats[k]["ci95"] = np.percentile(valid,[2.5,97.5]).tolist()
    return {"clusters":len(flat),"sum_actual_squared":float(total[0]),"sum_predicted_squared":float(total[1]),
            "sum_product":float(total[2]),"sum_squared_error":float(total[3]),"candidate_logits":int(total[4]),
            "metrics":stats}


def fidelity(rows, validation, draws):
    accumulated = defaultdict(dict)
    seen = set()
    for row in rows:
        rep,dom = row["replicate"],row["domain"]
        cid = row["ref_id"] if validation else row["context_id"]
        key = (rep,dom,cid,row["cue_id"])
        require(key not in seen and dom in DOMAINS and rep in REPS,"Duplicate fidelity lane")
        seen.add(key)
        require(set(row["fidelity"]) == {str(i) for i in SITES},"Fidelity site coverage")
        for site in SITES:
            values = row["fidelity"][str(site)]
            for target in ("clamp","natural"):
                triples = {"jac":values["pred_delta"]}
                if not validation:
                    arm = row["lenses"][f"logit{site}"]
                    triples["logit"] = np.asarray(arm["own"]["scores"])-arm["zero"]["scores"]
                for method,pred in triples.items():
                    comp = components(pred,values[target+"_delta"])
                    by = accumulated[dom,site,target,method,rep]
                    by[cid] = by.get(cid,np.zeros(5))+comp
    result = {}
    for dom in DOMAINS:
        for site in SITES:
            for target in ("clamp","natural"):
                for method in (("jac",) if validation else ("logit","jac")):
                    blocks = [np.array([v for _,v in sorted(accumulated[dom,site,target,method,rep].items())])
                              for rep in REPS]
                    expected = 1 if validation else 16
                    require(all(b.shape == (expected,5) for b in blocks),"Fidelity group incomplete")
                    result[f"{dom}/{site}/{target}/{method}"] = {
                        r:ratio_report([block],draws,not validation) for r,block in zip(REPS,blocks)}
                    result[f"{dom}/{site}/{target}/{method}"]["pooled"] = ratio_report(blocks,draws,not validation)
    return result


def search_data(rows, method, arm):
    cases = sorted(rows,key=lambda r:(r["context_id"],r["lane"]))
    require(len(cases) == 32 and all(r["lane"]==i%2 for i,r in enumerate(cases)), "Search balance")
    candidates = sorted(r["cue_id"] for r in cases)
    require(len(set(candidates))==32,"Search labels unbalanced")
    logits = np.array([[r["lenses"][f"{method}{i}"][arm]["scores"] for i in SITES] for r in cases])
    require(logits.shape==(32,3,32) and np.isfinite(logits).all(),"Search window scores")
    higher = logits[:,:,:,None] > logits[:,:,None,:]
    tied = logits[:,:,:,None] == logits[:,:,None,:]
    midranks = (higher.sum(-1)+0.5*tied.sum(-1))/32
    labels = np.asarray([candidates.index(r["cue_id"]) for r in cases]).reshape(16,2)
    winners = np.argmax(logits,axis=2)
    hit = (np.arange(32)[None,None,:] == winners[:,:,None]).any(axis=1)
    return hit.reshape(16,2,32), midranks.max(axis=1).reshape(16,2,32), labels


def shuffle_null(rows, indices, method, arm):
    hit,rank,y = search_data(rows,method,arm)
    def mean(x,ids):
        return x[np.arange(16)[None,:,None],np.arange(2)[None,None,:],ids].mean(axis=(1,2))
    selected = y[indices]
    return {k:(float(mean(x,y[None])[0]),mean(x,selected)) for k,x in (("hit",hit),("max_midrank",rank))}


def describe_null(point, null):
    return {"observed":point,"null_mean":float(null.mean()),"null95":np.percentile(null,[2.5,97.5]).tolist(),
            "p_ge_plus_one":float((1+np.count_nonzero(null>=point))/(1+len(null)))}


def search(rows, draws):
    rng = np.random.default_rng(SHUFFLE_SEED)
    idx = {rep:np.stack([rng.permutation(16) for _ in range(draws)]) for rep in REPS}
    result = {}
    for d in DOMAINS:
        for method in ("logit","jac"):
            for arm in ARMS:
                key = f"{d}/{method}/{arm}"
                by = [shuffle_null([r for r in rows if r["domain"]==d and r["replicate"]==rep],idx[rep],method,arm)
                      for rep in REPS]
                result[key] = {rep:{metric:describe_null(*stat) for metric,stat in b.items()}
                               for rep,b in zip(REPS,by)}
                result[key]["pooled"] = {k:describe_null((by[0][k][0]+by[1][k][0])/2,
                                                         (by[0][k][1]+by[1][k][1])/2) for k in by[0]}
    return result


def gates(families, calibration, evaluation):
    out = {}
    def register(name,values):
        ok = all(values.get(r,False) for r in REPS)
        out[name] = {"replications":values,"status":("PASS" if ok else "FAIL") if len(values)==2 else "INCOMPLETE"}
    def raw(name,family,fn):
        register(name,{r:bool(fn(families[family][r]["metrics"])) for r in REPS} if family in families else {})
    def condition(name,keys):
        missing = [k for k in keys if out[k]["status"]!="PASS"]
        out[name] = {"status":"BLOCKED" if missing else "PASS","unmet":missing}
    raw("original_grammar","positive",v13.original)
    for d in DOMAINS:
        raw(f"first_control/{d}","writer",lambda m:v13.strong(m,d+"/first") and
            m[d+"/first/own/c"]["mean"]>=.40 and all(v13.gain(m,f"{d}/first/own-{a}/c",.20)
                                                       for a in ("swapped","zero")))
        for s in (*STAGES,*LENSES):
            raw(f"strong/{d}/{s}","writer",lambda m:v13.strong(m,f"{d}/{s}"))
        for a,b in EDGES:
            raw(f"drop/{d}/{a}-{b}","writer",lambda m:v13.strong(m,f"{d}/{a}") and
                v13.gain(m,f"{d}/{a}-{b}/two",.10))
        for site in SITES:
            for label,suite in (("cal",calibration),("eval",evaluation)):
                passes = {}
                if suite is not None:
                    for r in REPS:
                        metrics = suite[f"{d}/{site}/clamp/jac"][r]["metrics"]
                        nrmse,cosine = metrics["nrmse"]["value"],metrics["cosine"]["value"]
                        passes[r] = nrmse is not None and cosine is not None and nrmse<=.50 and cosine>=.80
                register(f"fidelity/{d}/{site}/{label}",passes)
            condition(f"validated_transport/{d}/{site}",[f"fidelity/{d}/{site}/{s}" for s in ("cal","eval")])
        for scope in ("c","v"):
            raw(f"native_cue_effect/{d}/{scope}","writer",lambda m:m[f"{d}/native/own/M"]["ci95"][0]>0 and
                m[f"{d}/native/own/{scope}"]["mean"]>=.20 and all(v13.gain(m,f"{d}/native/own-{a}/{scope}",.10)
                                                                     for a in ("swapped","zero")))
        raw(f"native_logit_direction/{d}","writer",lambda m:m[f"{d}/native/own/M"]["ci95"][0]>0 and
            m[f"{d}/native/own-swapped/true_logit"]["ci95"][0]>0)
        base = ["original_grammar",f"first_control/{d}"]
        condition(f"bank_readable/{d}",base+[f"strong/{d}/bank5"])
        condition(f"fixed_lens_readable/{d}",base+[f"validated_transport/{d}/5",f"strong/{d}/jac5"])
        for scope in ("c","v"):
            condition(f"bank_dependent_native/{d}/{scope}",base+[f"native_cue_effect/{d}/{scope}"])
    evidence = {}
    for d in DOMAINS:
        def stage_result(path):
            weak = next((s for s in path if out[f"strong/{d}/{s}"]["status"]!="PASS"),None)
            drop = next((f"{a}-{b}" for a,b in zip(path,path[1:]) if out[f"drop/{d}/{a}-{b}"]["status"]=="PASS"),None)
            return {"first_unqualified":weak,"first_replicated_decline":drop}
        evidence[d] = ({"bank":stage_result(BANK_PATH),"first_read_to_head":stage_result(PRIMARY_PATH),
                        "fixed_residuals":stage_result(("res1","res3","res5","native"))}
                       if "writer" in families else {})
    return out,evidence


def read_raw(path):
    data = path.read_bytes()
    return data,hashlib.sha256(data).hexdigest()


def analyze(folder, panels_path, draws=DRAWS, partial=False):
    raw,h = read_raw(panels_path)
    require(h==(HERE/"panels.sha256").read_text().strip(),"Unsealed inputs")
    panels = json.loads(raw)
    hashes = {"panels.json":h}
    families, unavailable = {},{}
    ev = cal = window = None
    for family,subset,name in (("writer","keyed","writer_predictions.jsonl"),
                               ("positive","positive","positive_predictions.jsonl")):
        inp = panels[subset]
        path = folder/name
        if partial and not path.exists():
            unavailable[family]="No completed observations"
            continue
        data,hashes[name] = read_raw(path)
        rows = [json.loads(line) for line in data.splitlines()]
        if partial and len(rows)<len(inp):
            ids = {r["trial_id"] for r in rows}
            old.same_ids(rows,[r for r in inp if r["trial_id"] in ids])
            unavailable[family]=f"{len(rows)} of {len(inp)} lanes"
            continue
        units = eval_units(rows,inp,family=="positive")
        families[family] = old.family(units,16,draws)
        if family=="writer":
            ev = fidelity(rows,False,draws)
            window = search(rows,draws)
    if (folder/"calibration.json").exists():
        data,hashes["calibration.json"] = read_raw(folder/"calibration.json")
        held = json.loads(data)["validation"]
        expected = {(r["replicate"],r["domain"],r["ref_id"],r["cue_id"]) for r in panels["references"]
                    if r["role"]=="calibration" and r["cue_id"]%32<4}
        require(len(held)==len(expected)==16 and {(r["replicate"],r["domain"],r["ref_id"],r["cue_id"]) for r in held}==expected,
                "Held-reference validation identities")
        cal = fidelity(held,True,draws)
    elif partial: unavailable["calibration"]="No receipt"
    else: raise ValueError("Missing calibration")
    decisions,diagnosis = gates(families,cal,ev)
    return dict(version="1.4.0",status="partial" if unavailable else "complete",unavailable=unavailable,
                sha256=hashes,draws=draws,seed=SEED,shuffle_seed=SHUFFLE_SEED,
                families=families,fidelity={"calibration":cal,"evaluation":ev},
                any_layer=window,gates=decisions,diagnosis=diagnosis)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=HERE)
    p.add_argument("--panels",type=Path,default=HERE/"panels.json")
    p.add_argument("--allow-partial",action="store_true")
    args=p.parse_args()
    print(json.dumps(analyze(args.folder,args.panels,partial=args.allow_partial),indent=2,allow_nan=False))
