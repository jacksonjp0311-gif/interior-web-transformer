"""Independent offline v2 recount from native candidate logits and recorded unrestricted winners.

No model, optimizer, fitted reader or qualification scorer import. The remaining vocabulary logits
and residual vectors are not archived. Their winners, scalar products and resource timings are receipts.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


def must(test,msg):
    if not test:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


@lru_cache(maxsize=None)
def multiplicities(n):
    rng=np.random.default_rng(200901)
    sampled=rng.integers(n,size=(10000,n))
    return np.column_stack([(sampled==i).sum(1) for i in range(n)])/n


def estimate(values):
    x=np.asarray(values,dtype=float)
    must(len(x)>0 and np.isfinite(x).all(),"Invalid context means")
    bootstrap=(multiplicities(len(x))*x[None,:]).sum(axis=1)
    return {"mean":float(x.mean()),"ci95":np.percentile(bootstrap,[2.5,97.5]).tolist()}


def equals(left,right,label):
    if isinstance(left,dict):
        for k,v in left.items():
            must(k in right,"Missing "+label+"/"+k)
            equals(v,right[k],label+"/"+k)
    elif isinstance(left,(float,int,list)) and not isinstance(left,bool):
        must(np.allclose(left,right,rtol=1e-8,atol=1e-8),"Numerical discrepancy "+label)
    else:
        must(left==right,"Decision discrepancy "+label)


def read_panels(folder, splits):
    pins=read(folder/"panel_sha256.json") if (folder/"panel_sha256.json").exists() else read(folder/"sha256.json")
    panels={}
    for s in splits:
        f=folder/(s+".json")
        must(sha(f)==pins[f.name],"Input manifest mismatch")
        panels[s]=read(f)
    return panels


def confirm_row(row,group):
    condition=row["type"]
    q,a=row["query"],row["assignment"]
    must(group["group"]==row["group"] and a in (0,1) and q in range(row["facts"]),"Invalid lane")
    # Determine which key is being asked in semantic order, irrespective of statement order.
    bound={i:(group["values"][i] if a==0 or i>1 else group["values"][1-i]) for i in range(row["facts"])}
    y=bound[q]
    statement=group["facts"][str(a)][q]
    must(statement[-1]==y and statement[1]==group["questions"][q][1], "Queried key or answer disagrees with stored statement")
    f=group["values"][group["values"].index(y)^1]
    must(row["target"]==y and row["foil"]==f and row["v0"]==group["values"][0] and row["v1"]==group["values"][1],
         "Target/foil changed across a bank/control")
    cand=row["candidates"]
    must(cand==group["candidates"] and len(cand)==len(set(cand))==32,"Candidate list mismatch")
    arms=row["scores"]
    if condition=="trial":
        must(set(arms)=={"correct","swapped","zero","none"},"Unknown or absent bank control")
    else:
        must("intact" in arms and "replay" in arms,"Missing ordinary context comparator")
    effects={}
    for name,s in arms.items():
        z=dict(zip(cand,s["candidate_logits"],strict=True))
        winners=[i for i in cand if z[i]==max(z.values())]
        must(winners[0]==s["restricted_winner"],"Candidate argmax mismatch")
        must(s["winner"] not in cand or s["winner"] in winners,"Global argmax contradicts saved candidate")
        lse=s["log_partition"]
        must(np.isfinite(list(z.values())).all() and np.isfinite(lse) and lse>=max(z.values())-1e-4,"Invalid logits")
        effects[name]=np.array([s["winner"]==y,winners[0]==y,z[y]-z[f],lse-z[y],z[row["v0"]]-z[row["v1"]]],float)
    if condition=="trial":
        for control in ("swapped","zero","none"):
            raw=row["geometry"][control]
            dot=raw["head_dot"]; mag=raw["post_sqnorm"]; v=raw["head_sqnorm"]
            must(min(mag,v,raw["pre_sqnorm"])>=0 and abs(dot)<=np.sqrt(mag*v)+1e-6, "Invalid Gram witness")
            must(np.isclose(dot,effects["correct"][2]-effects[control][2],rtol=2e-4,atol=.002),
                 "Native contrast disagrees with the post-norm head projection")
    return effects


def rebuild(data,facts):
    sort=sorted({g for g,a,q in data})
    must(set(data)=={(g,a,q) for g in sort for a in (0,1) for q in range(facts)}, "Incomplete matched cell")
    names=set(data[next(iter(data))])
    stats={}
    numer={}
    for name in names:
        arr=np.array([[[data[g,a,q][name] for q in range(facts)] for a in (0,1)] for g in sort])
        numer[name]=arr
        avg=arr.mean(axis=(1,2))
        stats[name]={metric:estimate(avg[:,i]) for i,metric in enumerate(("full","restricted","margin","nll"))}
    result={"groups":sort,"trials":len(data),"arms":stats}
    if "correct" not in names:
        return result
    own=numer["correct"].mean(axis=(1,2)); gains={}
    for ctrl in ("swapped","zero","none"):
        delta=(numer["correct"]-numer[ctrl]).mean(axis=(1,2))
        gains.update({ctrl+"_"+name:estimate(delta[:,j]) for j,name in enumerate(("full","restricted","margin"))})
    primary=stats["correct"]
    d=None
    if facts>=2:
        M=numer["correct"][:,:,:2,4]
        d=estimate(((M[:,0,0]-M[:,1,0])-(M[:,0,1]-M[:,1,1]))/4)
    positive=all(gains[k+"_"+v]["ci95"][0]>0 for k in ("zero","swapped") for v in ("restricted","full"))
    initial=bool(positive and primary["full"]["mean"]>=.25 and primary["restricted"]["mean"]>=.5)
    full=bool(initial and primary["full"]["mean"]>=.8 and (d is None or d["ci95"][0]>0)
              and min(gains["zero_margin"]["ci95"][0],gains["swapped_margin"]["ci95"][0])>0)
    result.update(initial_pass=initial, full_pass=full,D=d, own_full=primary["full"],own_restricted=primary["restricted"],
                  mean_own_nll=primary["nll"]["mean"],group_full=own[:,0].tolist(),group_restricted=own[:,1].tolist(),
                  gains=gains,own_minus_swapped_margin=gains["swapped_margin"],own_minus_zero_margin=gains["zero_margin"])
    return result


def aggregate(panels,path,partial):
    groups={s:{g["group"]:g for g in b["groups"]} for s,b in panels.items()}
    metric,language=defaultdict(dict),defaultdict(dict)
    geometry=defaultdict(lambda:defaultdict(dict))
    count=Counter()
    for r in rows(path):
        kind=r["type"]
        count[kind]+=1
        if kind=="language":
            key=(r["split"],r["tag"],r["model"],r["bank"])
            target=panels[r["split"]]["language"][r["item"]]
            ids=target.get("ids",target.get("tokens"))
            must(r["target"]==ids[-1] and r["item"] not in language[key],"Mislabelled or duplicated language observation")
            language[key][r["item"]]=(r["log_partition"]-r["target_logit"])-(r["base_log_partition"]-r["base_target_logit"])
        elif kind in ("trial","reference"):
            key=(r["split"],r["tag"],r["facts"],r["delay"],r["interference"],r.get("model","references"))
            case=(r["group"],r["assignment"],r["query"])
            must(case not in metric[key],"Duplicate paired observation")
            metric[key][case]=confirm_row(r,groups[r["split"]][r["group"]])
            if kind=="trial":
                for ctrl,w in r["geometry"].items():
                    geometry[key][ctrl][case]=w
        elif kind=="timing":
            must(r["seconds"]>=0 and r["decisions"]>0 and r["groups"]>0 and r["state_bytes"]>0,
                 "Invalid cost receipt")
        else:
            raise ValueError("Unknown raw row type: "+kind)
    cells={}
    for key,vals in metric.items():
        n=key[2]
        if len(vals)!=len({c[0] for c in vals})*2*n and partial:
            continue
        cells[key]=rebuild(vals,n)
        if key not in geometry:
            continue
        dist={}
        group_ids=cells[key]["groups"]
        for ctrl,values in geometry[key].items():
            norms=[];dots=[];cos=[]
            for group in group_ids:
                part=[w for case,w in values.items() if case[0]==group]
                norms.append(np.mean([np.sqrt(w["post_sqnorm"]) for w in part]))
                dots.append(np.mean([w["head_dot"] for w in part]))
                cos.extend(w["head_dot"]/np.sqrt(w["post_sqnorm"]*w["head_sqnorm"]) for w in part
                           if w["post_sqnorm"]*w["head_sqnorm"]>0)
            dist[ctrl]={"mean_norm":estimate(norms),"head_dot":estimate(dots),"cosine_defined_trials":len(cos),
                        "mean_defined_cosine":float(np.mean(cos)) if cos else None}
        cells[key]["matched_geometry"]=dist
    langs={}
    for (s,tag,model,arm),v in language.items():
        if partial and len(v)!=8:
            continue
        must(set(v)==set(range(8)),"Incomplete language panel")
        e=estimate([v[i] for i in range(8)])
        langs.setdefault((s,tag,model),{})[arm]={**e,"pass":bool(e["ci95"][1]<=.25)}
    for v in langs.values():
        v["pass"]=all(v.get(k,{}).get("pass",False) for k in ("zero","carried"))
    return cells,langs,dict(count)


def verify_seal(folder,panels):
    document=read(folder/"summary.json")
    raw=folder/"qualification.jsonl"
    must(sha(raw)==document["predictions_sha256"],"Changed predictions")
    cells,langs,count=aggregate(panels,raw,not document["complete"])
    complete=bool(document["complete"]); safe=True; intact=True; delayed=True; native=True; count_checked=0
    for split in ("A","B"):
        book=document["panels"].get(split,{})
        for n in (1,2,4):
            cell=book.get("immediate",{}).get(str(n))
            if cell is None:
                must(not complete,"Missing required immediate cell")
                if n==1:intact=False
                native=False;continue
            for model in ("201","202"):
                r=cells[split,"frozen",n,0,"immediate",model]
                exp_groups=[g["group"] for g in panels[split]["groups"][:4 if n==4 else 16]]
                must(r["groups"]==exp_groups,"Wrong immediate sample")
                equals(r,cell["cells"][model],"immediate")
                count_checked+=1
                if n==1:intact &= r["initial_pass"]
                if n in (1,2):native &= r["full_pass"]
        for n in (1,2,4,"8/unrelated","8/competing"):
            entry=book.get("references",{}).get(str(n))
            if entry is None:
                must(not complete,"Missing native comparator")
                continue
            is_delay=isinstance(n,str)
            key=(split,"frozen",2 if is_delay else n,8 if is_delay else 0,n.split("/")[1] if is_delay else "immediate","references")
            ref=cells[key]
            must(len(ref["groups"])==(1 if is_delay else 4),"Wrong comparator sample")
            expected={"intact","replay"}
            if not is_delay and n<=2:
                expected.update({"historical_correct","historical_swapped","historical_zero"})
            must(set(ref["arms"])==expected,"Missing comparator")
            equals(ref,entry,"references")
        for model in ("201","202"):
            v=langs.get((split,"frozen",model))
            if v is None:
                must(not complete,"Missing preservation test")
                safe=False;continue
            equals(v,book["language"][model],"language")
            safe &= v["pass"]
    must(isinstance(document["development_eligible"],bool),"Missing development eligibility metadata")
    for split in ("A","B"):
        book=document["panels"].get(split,{})
        for d in (2,8,32):
            for noise in ("unrelated","competing"):
                entry=book.get("delays",{}).get(str(d)+"/"+noise)
                if entry is None:
                    must(not complete,"Missing delay characterization")
                    delayed=False;continue
                full_sample=intact
                must(entry["scope"]==("qualification" if full_sample else "four_group_characterization"),"Unlicensed scope")
                for model in ("201","202"):
                    r=cells[split,"frozen",2,d,noise,model]
                    must(r["groups"]==[g["group"] for g in panels[split]["groups"][:16 if full_sample else 4]],"Wrong delay sample")
                    equals(r,entry["cells"][model],"delayed")
                    imm=cells[split,"frozen",2,0,"immediate",model]
                    for name in ("full","restricted"):
                        baseline=np.array([imm["group_"+name][imm["groups"].index(i)] for i in r["groups"]])
                        stat=estimate(np.array(r["group_"+name])-.8*baseline)
                        stat["pass"]=bool(baseline.mean()>0 and stat["ci95"][0]>=-1e-12)
                        equals(stat,entry["retention"][model][name],"retention")
                        delayed &= stat["pass"]
                    delayed &= bool(full_sample and r["initial_pass"] and r["D"]["ci95"][0]>0)
                    count_checked+=1
    reset=document["reset_receipt"]; tol=reset["tolerance"]
    reset_ok=(document["reset_validated"] and reset["reference_frames_valid"] and reset["status"]=="PASS" and
              reset["between_histories_max_logit_difference"]<=tol and len(reset["history_comparisons"])==2 and
              all(x["trace_valid"] and x["same_unrestricted_winner"] and all(x[k] is not None and x[k]<=tol for k in
                  ("max_logit_error","attention_max_error","convolution_max_error")) for x in reset["history_comparisons"]))
    immediate_present=all((s,"frozen",1,0,"immediate",m) in cells and "1" in document["panels"].get(s,{}).get("immediate",{})
                          for s in ("A","B") for m in ("201","202"))
    status="BLOCKED" if not(reset_ok and immediate_present) else "HOLD" if not intact else (
           "FULL" if complete and native and safe and delayed else "PARTIAL")
    must(status==document["status"],"Campaign decision differs from independent observations")
    return {"observations":count,"completed_cells_verified":count_checked,"status":status,"complete":complete,
            "raw_sha256":sha(raw),"summary_sha256":sha(folder/"summary.json")}


def verify_dev(folder,panels):
    raw=folder/"development.jsonl"
    selection=read(folder/"selection.json")
    cells,langs,count=aggregate(panels,raw,selection["status"]=="BLOCKED")
    checked=0
    for decision in rows(folder/"fits.jsonl"):
        step="step"+str(decision["step"])
        for model,receipt in decision.get("cells",{}).items():
            equals(cells["dev",step,decision["fact_count"],0,"immediate",model], receipt, "development")
            checked+=1
        for model,receipt in decision.get("language",{}).items():
            equals(langs["dev",step,model],receipt,"development language")
    if selection["status"]!="BLOCKED":
        options=[]
        for rank,kind in enumerate(("delta-linear","delta-gated","additive-gated","ungated-write")):
            ids=[kind+"."+s for s in ("201","202")]
            one=[cells["dev","step64",1,0,"immediate",m] for m in ids]
            two=[cells.get(("dev","step64",2,0,"immediate",m),{}) for m in ids]
            passes=all(c["initial_pass"] and langs["dev","step64",m]["pass"] for c,m in zip(one,ids))
            full=passes and all(c["full_pass"] for c in one) and all(c.get("full_pass",False) for c in two)
            options.append((not full,not passes,sum(c["mean_own_nll"] for c in one)/2,rank,kind))
        unfull,uninit,_,_,chosen=min(options)
        must(selection["selected_kind"]==chosen and selection["initial_eligible"]== (not uninit) and
             selection["full_eligible"]== (not unfull) and selection["status"]==("HOLD" if uninit else "PASS"),
             "Development candidate or gate differs")
    return {"observations":count,"completed_dev_cells_verified":checked,"status":selection["status"],
            "selected_kind":selection.get("selected_kind"),"raw_sha256":sha(raw),"decision_sha256":sha(folder/"selection.json")}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panels",type=Path,required=True)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--stage",choices=("fit","seal"),required=True)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    panel=read_panels(args.panels, ("dev",) if args.stage=="fit" else ("A","B"))
    resp=(verify_dev if args.stage=="fit" else verify_seal)(args.archive,panel)
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as handle:
            json.dump(resp,handle,indent=2,allow_nan=False);handle.write("\n")
    print(json.dumps(resp))


if __name__=="__main__":
    main()
