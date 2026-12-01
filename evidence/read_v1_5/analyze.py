"""Replay the frozen context-paired packet-read attribution analysis without model access."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, DRAWS = 150511, 20_000
REPS = ("A", "B")
DOMAINS = ("familiar", "unseen")
ARMS = ("own", "swapped", "zero")
STAGES = ("first","pre","write_logits","mask","write_weights","deposit","post","read_logits",
          "alpha","mix","projected","injected","residual")
CONTENT_PATH = ("pre","post","mix","projected","injected","residual")
EDGES = (*zip(CONTENT_PATH,CONTENT_PATH[1:]),("pre","injected"))
MODES = ("ordinary","shared","uniform","oracle","no_write","identity","patch")
SCALES = ("raw","matched")
DELAY = ("d0","frozen2","update2")
VARIANTS = tuple(f"{m}_{s}" for m in MODES for s in SCALES)
spec = importlib.util.spec_from_file_location("read_v15_paired",HERE.parent/"qualification_v1_2"/"analyze.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
prior.SEED = SEED
require = prior.require


def xlogx(x):
    a = np.asarray(x,dtype=float)
    with np.errstate(divide="ignore",invalid="ignore"):
        return np.where(a>0,a*np.log2(a),0.0)


def fano(accuracy, h=5.0):
    p = np.clip(np.asarray(accuracy,dtype=float),0,1)
    return h+xlogx(p)+xlogx(1-p)-(1-p)*math.log2(31)


def cross_entropy(scores, index):
    a = np.asarray(scores,dtype=float)
    require(a.shape==(32,) and np.isfinite(a).all() and 0<=index<32, "Invalid candidate scores")
    return float(np.logaddexp.reduce(a-a[index]))


def lane(score, cue, other, first_lane, ids, full):
    values = np.asarray(score["scores"],dtype=float)
    i,j = ids.index(cue),ids.index(other)
    loss = cross_entropy(values,i)
    left,right = (i,j) if first_lane else (j,i)
    require(np.isclose(score["a"],values[left],rtol=1e-6,atol=1e-8) and
            np.isclose(score["b"],values[right],rtol=1e-6,atol=1e-8) and
            score["c"]==ids[values.argmax()], "Score ordering or candidate winner")
    margin = values[i]-values[j]
    out = dict(M=margin,two=1.0 if margin>0 else (0.5 if margin==0 else 0.0),
               c=float(score["c"]==cue),ce=loss,true_logit=values[i])
    if full:
        full_loss = score["logsumexp"]-values[i]
        require(isinstance(score["v"],int) and score["v"]>=0 and math.isfinite(full_loss) and
                full_loss>=loss-1e-4,"Invalid full-vocabulary prediction or log partition")
        out.update(v=float(score["v"]==cue),full_ce=full_loss)
    require(all(math.isfinite(v) for v in out.values()),"Nonfinite lane statistic")
    return out


def add_score(unit,prefix,rec,cues,ids,full):
    observed=[lane(s,cues[i],cues[1-i],i==0,ids,full) for i,s in enumerate(rec)]
    result={k:(observed[0][k]+observed[1][k])/2 for k in observed[0]}
    prior.record(unit,prefix,result)
    return result


def arm_scores(unit,prefix,rec,cues,ids,full,mirror=True):
    left,right=rec
    vals={arm:add_score(unit,f"{prefix}/{arm}",[s[arm] for s in rec],cues,ids,full) for arm in ARMS}
    if mirror:
        for a,b in (("own","swapped"),("swapped","own"),("zero","zero")):
            require(np.allclose(left[a]["scores"],right[b]["scores"],rtol=1e-5,atol=1e-6) and
                    left[a]["c"]==right[b]["c"] and (not full or left[a]["v"]==right[b]["v"]),
                    "Nonreciprocal bank controls at "+prefix)
    for arm in ("swapped","zero"):
        prior.contrast(unit,f"{prefix}/own-{arm}",vals["own"],vals[arm])
    if "D" in left:
        D=(left["D"]+right["D"])/2
        require(all(r["D"]>=0 and math.isfinite(r["D"]) for r in rec) and
                (not mirror or np.isclose(left["D"],right["D"],rtol=1e-5,atol=1e-7)),
                "Invalid representation twin distance at "+prefix)
        unit[prefix+"/D"]=D
        norm=sum(r["norm"] for r in rec)/2
        require(norm>=0 and math.isfinite(norm),"Nonfinite feature norm")
        unit[prefix+"/norm"]=norm
        # A zero pair contributes zero normalized separation by convention.
        norm_pair=sum(r["control_norms"][a] for r in rec for a in ("own","swapped"))/4
        require(norm_pair>0 or D==0,"Nonzero separation for zero vectors")
        unit[prefix+"/relative_D"]=D/norm_pair if norm_pair>0 else 0.0
        unit[prefix+"/zero_norm_pair"]=float(norm_pair==0)
        for arm in ARMS:
            unit[f"{prefix}/{arm}_norm"]=sum(r["control_norms"][arm] for r in rec)/2


def geometry(unit,domain,rows):
    for arm in ("donor","zero"):
        values=[r["geometry"][arm] for r in rows]
        keys=set(values[0])
        require(set(values[1])==keys,"Unbalanced geometry")
        prefix=f"{domain}/geometry/{arm}"
        vals={k:sum(r[k] for r in values)/2 for k in keys if all(type(r[k]) in (int,float) for r in values)}
        for k,v in vals.items(): require(math.isfinite(v),"Nonfinite geometry: "+k)
        prior.record(unit,prefix,vals)
        for pre,total_field in (("","delta_mix_norm"),("projected_","delta_projected_norm")):
            denom=[r[pre+"content_norm"]*r[pre+"routing_norm"] for r in values]
            norms=[r[pre+"content_norm"]+r[pre+"routing_norm"] for r in values]
            for target,numerator,denominator in (
                    ("alignment",[r["projected_cross_dot" if pre else "mix_cross_dot"] for r in values],denom),
                    ("cancellation",[n-r[total_field] for n,r in zip(norms,values)],norms)):
                # Aggregate as ratio of sums across lanes; equal-twin clustering is retained.
                unit[f"{prefix}/{pre}{target}_num"]=sum(numerator)/2
                unit[f"{prefix}/{pre}{target}_den"]=sum(denominator)/2
        for key,outside,inside in (("projection_norm_gain","delta_projected_norm","delta_mix_norm"),
                                   ("projected_content_gain","projected_content_norm","content_norm"),
                                   ("projected_routing_gain","projected_routing_norm","routing_norm")):
            unit[f"{prefix}/{key}_num"]=vals[outside]
            unit[f"{prefix}/{key}_den"]=vals[inside]


def pair_diff(unit,name,first,second,fields):
    for k in fields: unit[f"{name}/{k}"]=unit[f"{first}/{k}"]-unit[f"{second}/{k}"]


def units(raw,inputs,positive=False):
    by=prior.same_ids(raw,inputs)
    groups=defaultdict(dict)
    grouped=defaultdict(set)
    for row in inputs:grouped[row["replicate"],row["domain"]].add(row["cue_id"])
    seen=set()
    for key,x in sorted(by.items()):
        if x["lane"]:continue
        y=by[x["donor_trial_id"]]
        rep,d,cid=x["replicate"],x["domain"],x["context_id"]
        require(rep in REPS and d in DOMAINS and (rep,d,cid) not in seen and
                all(x[j]==y[j] for j in ("replicate","domain","context_id")) and
                y["donor_trial_id"]==key and y["lane"]==1 and x["cue_id"]!=y["cue_id"],"Invalid twin")
        seen.add((rep,d,cid))
        u=groups[rep].setdefault(cid,{})
        rows=(x,y);ids=sorted(grouped[rep,d]);cues=tuple(r["cue_id"] for r in rows)
        require(len(ids)==32,"Unbalanced candidate panel")
        if positive:
            arm_scores(u,"ridge",[r["scores"] for r in rows],cues,ids,False)
            continue
        for section,names,native in (("stages",STAGES,False),("components",("content","routing"),False),
                                     ("intervention_stages",VARIANTS,False),("native",VARIANTS,True)):
            require(all(set(r[section])==set(names) for r in rows),"Wrong coverage: "+section)
            for n in names:
                rec=[r[section][n] for r in rows]
                # The oracle can hold recipient-side identity fixed while changing banks.
                # Patch uses intact-history information. Neither has a donor-mirror requirement.
                mirror=section!="components" and not n.startswith(("oracle_","patch_"))
                arm_scores(u,f"{d}/{section}/{n}",rec,cues,ids,native,mirror)
        for n in ("intact","reset"):
            add_score(u,f"{d}/{n}",[r[n] for r in rows],cues,ids,True)
        for delay in DELAY:
            cond=[r["delays"][delay] for r in rows]
            for s in ("bank","native"):
                arm_scores(u,f"{d}/delay/{delay}/{s}",[r[s] for r in cond],cues,ids,s=="native")
            if all("intact" in r for r in cond):add_score(u,f"{d}/delay/{delay}/intact",[r["intact"] for r in cond],cues,ids,True)
        geometry(u,d,rows)
        for a,b in EDGES:
            pair_diff(u,f"{d}/source/{a}-{b}",f"{d}/stages/{a}/own",f"{d}/stages/{b}/own",("M","two","c","ce"))
        for a,b in (("d0","frozen2"),("d0","update2"),("frozen2","update2")):
            for s in ("bank","native"):
                fields=("M","two","c","ce")+(("v","full_ce") if s=="native" else ())
                pair_diff(u,f"{d}/delay_delta/{a}-{b}/{s}",f"{d}/delay/{a}/{s}/own",f"{d}/delay/{b}/{s}/own",fields)
        for n in VARIANTS:
            scale=n.rsplit("_",1)[-1]
            if n.startswith("ordinary_"):continue
            for section in ("intervention_stages","native"):
                fields=("M","two","c","ce")+(("v","full_ce") if section=="native" else ())
                pair_diff(u,f"{d}/vs_ordinary/{section}/{n}",f"{d}/{section}/{n}/own",
                          f"{d}/{section}/ordinary_{scale}/own",fields)
    require(len(seen)*2==len(inputs),"Missing twin")
    for rep in REPS:
        require(len(groups[rep])==16,"Independent context count")
        if not positive:require(all((rep,d,cid) in seen for d in DOMAINS for cid in groups[rep]),"Missing matched domain")
    return groups


def draw_weights(rng,draws):
    ix=rng.integers(16,size=(draws,16))
    w=np.zeros((draws,16))
    np.add.at(w,(np.arange(draws)[:,None],ix),1/16)
    return w


def interval(value,boots):
    defined=np.isfinite(boots)
    return {"value":float(value) if np.isfinite(value) else None,"defined_draws":int(defined.sum()),
            "ci95":np.percentile(boots,[2.5,97.5]).tolist() if np.all(defined) else None}


def extra(groups,draws):
    # With each cue once per replication and two distinct cues per context,
    # bootstrap entropy is one bit plus entropy of the sampled context weights.
    keys=sorted(next(iter(groups["A"].values())))
    eligible=[k[:-3] for k in keys if k.endswith("/ce") and not any(
        t in k for t in ("/oracle_","own-swapped","own-zero","/source/","/vs_ordinary/","/delay_delta/"))]
    geom=[k[:-4] for k in keys if k.endswith("_num") and "/geometry/" in k]
    table={rep:sorted(groups[rep].items()) for rep in REPS}
    def raw(rep,key):return np.array([u[key] for _,u in table[rep]])
    out={}
    for group in (*REPS,"pooled"):
        reps=REPS if group=="pooled" else (group,)
        rng=np.random.default_rng(SEED)
        ws={r:draw_weights(rng,draws) for r in reps}
        ent={r:1-xlogx(w).sum(axis=1) for r,w in ws.items()}
        out[group]={"bounds":{},"geometry_ratios":{}}
        for prefix in eligible:
            points=[]; boot=[]; emp=[]
            for r in reps:
                prob,loss=raw(r,prefix+"/c"),raw(r,prefix+"/ce")
                # Design-uniform H(C|domain,rep) is exactly 5; treat each replication separately.
                w=ws[r]
                acc=np.einsum("ij,j->i",w,prob)
                ll=np.einsum("ij,j->i",w,loss)/np.log(2)
                p=[fano(prob.mean()),5-loss.mean()/np.log(2)]
                b=np.array([fano(acc),5-ll])
                points.append(p);boot.append(b);emp.append(b+ent[r]-5)
            pts=np.mean(points,axis=0);bs=np.mean(boot,axis=0);se=np.mean(emp,axis=0)
            rec={}
            for i,n in enumerate(("fano_bits","logloss_bits")):
                rec[n]=interval(pts[i],bs[i])
                rec[n]["nonnegative_value"]=max(0.,float(pts[i]))
                rec[n]["empirical_resample_ci95"]=np.percentile(se[i],[2.5,97.5]).tolist()
            out[group]["bounds"][prefix]=rec
        for prefix in geom:
            num=[];den=[];pnum=[];pden=[]
            for r in reps:
                n,v=raw(r,prefix+"_num"),raw(r,prefix+"_den")
                num.append(np.einsum("ij,j->i",ws[r],n));den.append(np.einsum("ij,j->i",ws[r],v))
                pnum.append(n.mean());pden.append(v.mean())
            with np.errstate(divide="ignore",invalid="ignore"):
                ratio=np.mean(num,axis=0)/np.mean(den,axis=0)
                val=np.mean(pnum)/np.mean(pden)
            out[group]["geometry_ratios"][prefix]=interval(val,ratio)
    return out


def strong(m,p):
    return m[p+"/own/two"]["mean"]>=.65 and m[p+"/own/two"]["ci95"][0]>.5 and m[p+"/own/M"]["ci95"][0]>0


def gain(m,k,floor):
    return m[k]["mean"]>=floor and m[k]["ci95"][0]>0


def gates(families):
    rec={};diagnosis={}
    def add(k,family,pred):
        votes={r:bool(pred(families[family][r]["metrics"])) for r in REPS} if family in families else {}
        rec[k]={"replications":votes,"status":("PASS" if all(votes.values()) else "FAIL") if votes else "INCOMPLETE"}
    def dep(k,deps):
        unmet=[d for d in deps if rec[d]["status"]!="PASS"]
        rec[k]={"status":"BLOCKED" if unmet else "PASS","unmet":unmet}
    add("original_grammar","positive",lambda m:m["ridge/own/c"]["mean"]>=.4 and m["ridge/own/c"]["ci95"][0]>1/32
        and all(gain(m,"ridge/own-"+a+"/c",.2) for a in ("swapped","zero")))
    for d in DOMAINS:
        stage=d+"/stages/"
        add("first_control/"+d,"writer",lambda m:strong(m,stage+"first") and m[stage+"first/own/c"]["mean"]>=.40
            and all(gain(m,f"{stage}first/own-{a}/c",.2) for a in ("swapped","zero")))
        for s in STAGES:
            add(f"strong/{d}/{s}","writer",lambda m:strong(m,stage+s))
        for a,b in EDGES:
            add(f"drop/{d}/{a}-{b}","writer",lambda m:strong(m,stage+a) and gain(m,f"{d}/source/{a}-{b}/two",.10))
        for delay in DELAY:
            add(f"delay_bank/{d}/{delay}","writer",lambda m:strong(m,f"{d}/delay/{delay}/bank"))
        base=["original_grammar","first_control/"+d,"drop/"+d+"/pre-injected"]
        dep("baseline_reproduced/"+d,base)
        for v in VARIANTS:
            p=f"{d}/intervention_stages/{v}";n=f"{d}/native/{v}"
            if not v.startswith("ordinary_"):
                add(f"reader_gain/{d}/{v}","writer",lambda m:strong(m,p) and
                    gain(m,f"{d}/vs_ordinary/intervention_stages/{v}/two",.10) and
                    all(m[f"{p}/own-{a}/two"]["ci95"][0]>0 for a in ("swapped","zero")))
                dep(f"reader_rescue/{d}/{v}",[f"baseline_reproduced/{d}",f"reader_gain/{d}/{v}"])
            for scope in ("c","v"):
                def native(m):
                    return m[n+"/own/M"]["ci95"][0]>0 and m[f"{n}/own/{scope}"]["mean"]>=.20 and all(
                        gain(m,f"{n}/own-{a}/{scope}",.10) for a in ("swapped","zero"))
                add(f"native_bank/{d}/{v}/{scope}","writer",native)
                if not v.startswith("ordinary_"):
                    add(f"native_gain/{d}/{v}/{scope}","writer",lambda m:gain(m,f"{d}/vs_ordinary/native/{v}/{scope}",.10))
                    dep(f"native_rescue/{d}/{v}/{scope}",[f"baseline_reproduced/{d}",f"native_bank/{d}/{v}/{scope}",
                                                           f"native_gain/{d}/{v}/{scope}"])
        if "writer" in families:
            path_edges=list(zip(CONTENT_PATH,CONTENT_PATH[1:]))
            diagnosis[d]={"first_unqualified":next((s for s in CONTENT_PATH if rec[f"strong/{d}/{s}"]["status"]!="PASS"),None),
                          "earliest_replicated_drop":next((f"{a}-{b}" for a,b in path_edges
                                                           if rec[f"drop/{d}/{a}-{b}"]["status"]=="PASS"),None)}
    for name,result in rec.items():
        tokens=name.split("/")
        if len(tokens)>=3 and tokens[2] in VARIANTS:
            mode,scale=tokens[2].rsplit("_",1)
            result["scale_role"]="primary" if scale=="matched" else "descriptive_raw"
            result["access"]="intact_history_ceiling" if mode=="patch" else ("labelled_ceiling" if mode=="oracle" else "unlabelled")
    return rec,diagnosis


def analyze(folder,sealed,draws=DRAWS,partial=False):
    data=sealed.read_bytes()
    hashes={"panels.json":hashlib.sha256(data).hexdigest()}
    require(hashes["panels.json"]==(HERE/"panels.sha256").read_text().strip(),"Panel digest")
    panel=json.loads(data);families={};extras={};unavailable={}
    for fam,rows_name,sub in (("writer","writer_predictions.jsonl","keyed"),("positive","positive_predictions.jsonl","positive")):
        path=folder/rows_name
        if partial and not path.exists():unavailable[fam]="No rows";continue
        raw=path.read_bytes();hashes[rows_name]=hashlib.sha256(raw).hexdigest()
        rows=[json.loads(l) for l in raw.splitlines()]
        if partial and len(rows)<len(panel[sub]):
            ids={r["trial_id"] for r in rows}
            prior.same_ids(rows,[r for r in panel[sub] if r["trial_id"] in ids])
            unavailable[fam]=f"{len(rows)} of {len(panel[sub])} rows";continue
        grouped=units(rows,panel[sub],fam=="positive")
        families[fam]=prior.family(grouped,16,draws)
        extras[fam]=extra(grouped,draws)
    dec,diag=gates(families)
    return dict(version="1.5.0",status="partial" if unavailable else "complete",unavailable=unavailable,
                seed=SEED,draws=draws,sha256=hashes,families=families,derived=extras,gates=dec,diagnosis=diag,
                bound_scope="Conditional empirical decoder bounds. Label-informed oracle excluded; intact and patch include ordinary history. Component representations include twin side information.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder",type=Path,default=HERE)
    ap.add_argument("--panels",type=Path,default=HERE/"panels.json")
    ap.add_argument("--allow-partial",action="store_true")
    args=ap.parse_args()
    print(json.dumps(analyze(args.folder,args.panels,DRAWS,args.allow_partial),indent=2,allow_nan=False))
