"""Registered estimators for clustered native recall, crossed binding, causal restoration and language."""
from collections import defaultdict,Counter
from itertools import product
import hashlib
import json
from math import exp,log
from pathlib import Path
import argparse
import numpy as np

HERE=Path(__file__).resolve().parent
def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}
def summary(xs):
    x=np.asarray(xs,dtype=float)
    if len(x)!=4:raise ValueError("Need all four independent context families")
    idx=np.array(list(product(range(4),repeat=4)))
    return {"mean":float(x.mean()),"ci95":np.quantile(x[idx].mean(axis=1),[.025,.975]).tolist()}
def row_scores(x,z):
    book=x["candidates"]; scores=np.array(z["scores"],dtype=float)
    i,j=book.index(x["target"]),book.index(x["foil"])
    if len(book)!=32 or len(set(book))!=32 or z["c"]!=book[int(scores.argmax())] or i==j:raise ValueError("Head or target mismatch")
    ce=float(np.logaddexp.reduce(scores-scores[i]))
    nll=z["logsumexp"]-scores[i]
    if not np.isfinite([ce,nll]).all() or nll+1e-4<ce:raise ValueError("Invalid native partition")
    return {"restricted":int(z["c"]==x["target"]),"unrestricted":int(z["v"]==x["target"]),
            "margin":float(scores[i]-scores[j]),"nll":float(nll),"candidate_ce":ce,"target_logit":float(scores[i])}
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def cluster(group,selected,baselines):
    native=defaultdict(dict); order=defaultdict(dict)
    for r in group:
        uid=r["context"],r["assignment"],r["query"]
        if uid in order[r["context"]]: raise ValueError("Duplicate row")
        order[r["context"]][uid]=True
        arms={a:row_scores(r,z) for a,z in r["arms"].items()}
        plain=baselines.get((r["replicate"],r["context"],r["tier"],r["delay"],r["condition"],r["assignment"],r["query"]))
        if plain:
            for a in ("intact","untouched_reset"): arms[a]=row_scores(plain,plain[a])
        for a,metrics in arms.items():
            for key,val in metrics.items():native[r["context"]].setdefault(a+"/"+key,[]).append(val)
    per_context={}
    need=2 if group[0]["tier"]=="single" else 4
    if len(order)!=4 or any(len(v)!=need for v in order.values()):return None,None
    for c,g in sorted(native.items()):
        if any(len(v)!=need for v in g.values()):raise ValueError("Incomplete scored cell")
        means={k:float(np.mean(vals)) for k,vals in g.items()}
        # In the crossed design the average signed true-minus-foil over A1,C1,A2,C2 is D.
        # With one key only this quantity is a bank contrast and does not identify binding.
        for arm in ("swapped","zero","reset","donor_restore_recipient"):
            if arm+"/margin" not in means:continue
            for field in ("restricted","unrestricted","margin","nll","candidate_ce","target_logit"):
                means["own-"+arm+"/"+field]=means["own/"+field]-means[arm+"/"+field]
        if "donor_restore_recipient/margin" in means:
            means["restore-swapped/margin"]=means["donor_restore_recipient/margin"]-means["swapped/margin"]
        per_context[c]=means
    keys=next(iter(per_context.values())).keys()
    return {k:summary([v[k] for v in per_context.values()]) for k in keys},per_context

def analyze(folder):
    sel=read(folder/"development"/"selection.json")
    selected=sel.get("selected"); licensed=sel.get("tier")
    obs=records(folder/"native"/"native.jsonl")
    baserows=records(folder/"native"/"context.jsonl")
    base={(r["replicate"],r["context"],r["tier"],r["delay"],r["condition"],r["assignment"],r["query"]):r for r in baserows}
    if len(base)!=len(baserows):raise ValueError("Duplicate baseline")
    grouped=defaultdict(list)
    for r in obs:
        key=(r["replicate"],r["tier"],r["delay"],r["condition"],r["model"])
        grouped[key].append(r)
    cells={}; vectors={}
    for key,group in sorted(grouped.items()):
        s,v=cluster(group,selected,base)
        if s is not None:cells["/".join(map(str,key))]=s; vectors[key]=v
    gates={}
    def register(name,value):
        gates[name]="BLOCKED" if value is None else "PASS" if value else "FAIL"
    reps=["A","B"]
    benchmark=records(folder/"native/competence.jsonl")
    competence={}
    for rep in reps:
        for tier,n in (("single",8),("crossed",16)):
            subset=[r for r in benchmark if (r["replicate"],r["tier"])==(rep,tier)]
            if len(subset)==n:
                competence[rep+"/"+tier]={a:{"n":n,"restricted":sum(r[a]["c"]==r["target"] for r in subset),
                       "unrestricted":sum(r[a]["v"]==r["target"] for r in subset)} for a in ("intact","untouched_reset")}
    dev_intact=sel.get("intact_development_qualified",False)
    for rep in reps:
        for tier,n,kind in [("single",0,"immediate"),("crossed",0,"immediate")]+[("crossed",n,c) for n in (2,8,32) for c in ("unrelated","competing")]:
            stem=f"{rep}/{tier}/{n}/{kind}"
            key=(rep,tier,n,kind,selected)
            cell=cells.get(stem+"/"+str(selected))
            native_entry=key in vectors
            intact=(cell["intact/unrestricted"]["mean"]>=.8) if cell and "intact/unrestricted" in cell else None
            if n==0 and rep+"/"+tier in competence:
                b=competence[rep+"/"+tier]["intact"];intact=b["unrestricted"]/b["n"]>=.80
            register(stem+"/intact_competence",intact)
            for far,minimum in (("restricted",.5),("unrestricted",.25)):
                success=None
                if cell and (far=="restricted" or intact and (dev_intact.get(tier,False) if isinstance(dev_intact,dict) else dev_intact)):
                    success=(cell["own/"+far]["mean"]>=minimum and
                             all(cell["own-"+a+"/"+far]["ci95"][0]>0 for a in ("swapped","zero")))
                register(stem+"/"+far,success)
            reg=cell["own/margin"]["ci95"][0]>0 if cell else None
            register(stem+("/crossed_D" if tier=="crossed" else "/single_bank_margin"),reg)
            if n==0:
                v=vectors.get(key); mediation=None
                if v and cell["own-swapped/margin"]["mean"]>0:
                    restored=summary([x["restore-swapped/margin"]-.5*x["own-swapped/margin"] for x in v.values()])
                    cell["restore_above_half_contrast"]=restored
                    mediation=cell["restore-swapped/margin"]["ci95"][0]>0 and restored["mean"]>=0
                register(stem+"/first_read_mediation",mediation)
            if n:
                for m in ("restricted","unrestricted"):
                    k0=(rep,tier,0,"immediate",selected)
                    v0=vectors.get(k0); vk=vectors.get(key)
                    if v0 and vk:
                        counts=[v0[c]["own/"+m] for c in sorted(v0)]
                        diff=summary([vk[c]["own/"+m]-.8*v0[c]["own/"+m] for c in sorted(v0)])
                        ok=bool(sum(counts)>0 and diff["mean"]>=-1e-12)
                        cells[stem+"/"+selected]["retained_minus_80pct/"+m]=diff
                    else:ok=None
                    register(stem+"/retention_"+m,ok if m=="restricted" or intact and (dev_intact.get(tier,False) if isinstance(dev_intact,dict) else dev_intact) else None)
    lang=records(folder/"native/language.jsonl"); language={}
    for form in ("intact","reset"):
        rr=[r for r in lang if r["form"]==form]
        if len(rr)==8 and selected is not None:
            for name in dict.fromkeys(["historical",selected]):
                def loss(z):return z["logsumexp"]-z["target_logit"]
                diff=np.array([loss(r["models"][name])-loss(r["untouched"]) for r in rr])
                ids=np.random.default_rng(170740).integers(8,size=(20000,8))
                language[form+"/"+name]={"mean":float(diff.mean()),"ci95":np.quantile(diff[ids].mean(1),[.025,.975]).tolist()}
        it=language.get(form+"/"+str(selected));register("language/"+form,None if it is None else it["mean"]<=.25)
    edits={}
    for row in records(folder/"native/development_edits.jsonl"):
        model=row["model"]
        for scope,k in (("restricted","c"),("unrestricted","v")):
            cell=edits.setdefault(model+"/"+scope,dict(collateral_queries=0,collateral_at_risk=0,collateral_breaks=0,
                       edited_queries=0,old_correct=0,new_correct=0,preference_shift_sum=0.))
            before,after=row["before"],row["after"]
            if row["query"]!=row["changed_key"]:
                cell["collateral_queries"]+=1
                if before[k]==row["target"]:
                    cell["collateral_at_risk"]+=1
                    cell["collateral_breaks"]+=int(after[k]!=row["target"])
            else:
                cell["edited_queries"]+=1
                cell["old_correct"]+=int(before[k]==row["old_target"])
                cell["new_correct"]+=int(after[k]==row["target"])
                i,j=[row["candidates"].index(row[x]) for x in ("replacement","original_changed_value")]
                cell["preference_shift_sum"]+=(after["scores"][i]-after["scores"][j])-(before["scores"][i]-before["scores"][j])
    for v in edits.values():
        denom=v["collateral_at_risk"]
        v["break_rate"]=v["collateral_breaks"]/denom if denom else None
        v["target_preference_shift"]=v["preference_shift_sum"]/v["edited_queries"] if v["edited_queries"] else None
    for stage in ("development","native","audit"):
        res=read(folder/stage/"resource.json");job=read(folder/stage/"execution.json")
        register("integrity/"+stage, bool(res.get("status")=="complete" and job.get("complete") and job.get("frozen_before")==job.get("frozen_after")) if res else None)
    return dict(version="1.7.0",selected=selected,tier=licensed,decision="PASS" if gates and len(reps)==2 and all(x=="PASS" for x in gates.values()) else "HOLD",gates=gates,
         counts=dict(native_rows=len(obs),context_rows=len(baserows),language_rows=len(lang)),cells=cells,language=language,competence=competence,development_edits=edits)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--campaign",type=Path,default=HERE);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();report=analyze(args.campaign)
    with args.out.open("x",encoding="utf8",newline="\n") as sink:json.dump(report,sink,indent=1,allow_nan=False);sink.write("\n")
    print(report["decision"],report["counts"],dict(Counter(report["gates"].values())))
