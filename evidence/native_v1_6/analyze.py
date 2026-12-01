"""Paired native endpoint replay. Reads archived predictions only, with independent context as sampling unit."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
import panels

HERE=Path(__file__).resolve().parent
SEED=160621
DRAWS=20_000
REPS=("A","B")
ARMS=("own","swapped","zero","reset")
READ=("original","selected")
WRITE=("ordinary","gated","frozen_before_second","frozen_after_both")
CELLS=((0,"immediate"),*((n,c) for n in (2,8,32) for c in ("unrelated","competing")))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()] if path.exists() else []
def stable_nll(values,i):
    a=np.asarray(values,dtype=float)
    return float(np.logaddexp.reduce(a-a[i]))
def lane(row):
    target=row["cue"]
    cands=row["candidates"]
    i=cands.index(target)
    result={}
    for name in ARMS:
        arm=row["arms"][name]
        logits=np.asarray(arm["scores"])
        require(logits.shape==(32,) and np.isfinite(logits).all() and int(arm["c"])==cands[int(logits.argmax())],"Candidate score order")
        require(abs(float(logits[i])-arm["true_logit"])<1e-4,"True candidate score")
        metrics=dict(c=float(arm["c"]==target),v=float(arm["v"]==target),
                     ce=stable_nll(logits,i),nll=arm["logsumexp"]-arm["true_logit"],
                     M=arm["true_logit"]-arm["donor_logit"],target_logit=arm["true_logit"],
                     binding=arm["true_logit"]-arm["other_logit"])
        require(np.isfinite(list(metrics.values())).all() and metrics["nll"]+1e-4>=metrics["ce"],"Native partition")
        result.update({name+"/"+k:v for k,v in metrics.items()})
    for arm in ARMS[1:]:
        for field in metrics:
            result["own-"+arm+"/"+field]=result["own/"+field]-result[arm+"/"+field]
    return result
def clusters(rows):
    grouped=defaultdict(lambda:defaultdict(list))
    for row in rows:
        data=lane(row)
        for group in ("all","fact"+str(row["fact"])):
            key=(row["replicate"],row["delay"],row["condition"],row["write"],row["read"],group)
            grouped[key][row["context_id"]].append(data)
    out={}
    for key,ctx in grouped.items():
        if len(ctx)!=6 or any(len(v)!=(4 if key[-1]=="all" else 2) for v in ctx.values()): continue
        ordered=[ctx[i] for i in sorted(ctx)]
        out[key]={m:np.array([np.mean([u[m] for u in units]) for units in ordered]) for m in ordered[0][0]}
    return out
def weights(n,draws,seed=SEED):
    idx=np.random.default_rng(seed).integers(n,size=(draws,n))
    return np.stack([(idx==j).sum(axis=1) for j in range(n)],axis=1)/n
def stat(vector,w):
    x=np.asarray(vector,dtype=float)
    draws=np.einsum("ij,j->i",w,x)
    return dict(mean=float(x.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())
def compact(cells,w):
    result={}
    for key,metrics in cells.items():
        result["/".join(map(str,key))]={f:stat(v,w) for f,v in metrics.items()}
    return result
def evaluate(cells,w,language,prereqs):
    gates={}
    def gate(name,ok,**extra):
        gates[name]=dict(status="INCOMPLETE" if ok is None else "PASS" if ok else "FAIL",**extra)
    def has(rep,n,c,wr,read,scope="all"):
        return cells.get((rep,n,c,wr,read,scope))
    def passed(r):
        return r is not None and r["mean"]>=.10 and r["ci95"][0]>0
    def native(cell):
        if cell is None: return None
        return (cell["own/c"].mean()>=.50 and cell["own/v"].mean()>=.25 and
                all(stat(cell["own-"+arm+"/"+m],w)["ci95"][0]>0 for m in ("c","v") for arm in ("swapped","zero")))
    for rep in REPS:
        for n,c in ((0,"immediate"),(32,"unrelated"),(32,"competing")):
            gate(f"{rep}/native/{n}/{c}",native(has(rep,n,c,"gated","selected")))
        a=has(rep,0,"immediate","ordinary","original")
        b=has(rep,0,"immediate","ordinary","selected")
        d=stat(b["own/v"]-a["own/v"],w) if a is not None and b is not None else None
        gate(f"{rep}/read_repair",None if d is None else native(b) and passed(d),full_gain=d)
        for cond in ("unrelated","competing"):
            o=has(rep,32,cond,"ordinary","original")
            g=has(rep,32,cond,"gated","original")
            g0=has(rep,0,"immediate","gated","original")
            f2=has(rep,32,cond,"frozen_before_second","original","fact1")
            g2=has(rep,32,cond,"gated","original","fact1")
            g1=has(rep,32,cond,"gated","original","fact0")
            if any(x is None for x in (a,o,g,g0,f2,g2,g1)):
                gate(f"{rep}/retention/{cond}",None); continue
            gain=stat(g["own/c"]-o["own/c"],w)
            diff=stat((g["own/c"]-g0["own/c"])-(o["own/c"]-a["own/c"]),w)
            new=stat(g2["own/c"]-f2["own/c"],w)
            old=stat(g1["own/c"],w)
            gate(f"{rep}/retention/{cond}",passed(gain) and diff["ci95"][0]>0 and passed(new) and old["mean"]>=.25,
                 gated_minus_ordinary=gain,relative_retention=diff,second_fact_minus_frozen=new,first_fact=old)
    for form in ("intact","reset"):
        r=language.get(form,{}).get("selected-untouched/nll")
        gate("language/"+form,None if r is None else r["mean"]<=.25,excess_nats=r)
    for k,val in prereqs.items(): gate("integrity/"+k,val)
    return gates
def language_report(rows,draws):
    result={}
    for form in ("intact","reset","carried"):
        cases=sorted((r for r in rows if r["form"]==form),key=lambda r:r["trial_id"])
        if len(cases)!=8: continue
        require(len({r["trial_id"] for r in cases})==8,"Repeated language trial")
        w=weights(8,draws)
        record={};store={}
        for arm in ("untouched","original","selected"):
            nll=np.array([r["arms"][arm]["logsumexp"]-r["arms"][arm]["target_logit"] for r in cases])
            require(np.allclose(nll,[r["arms"][arm]["nll"] for r in cases],atol=1e-5),"Language loss")
            store[arm]=nll
            record[arm+"/nll"]=stat(nll,w)
            record[arm+"/v"]=stat([r["arms"][arm]["v"]==r["target"] for r in cases],w)
        for reference in ("untouched","original"):
            record["selected-"+reference+"/nll"]=stat(store["selected"]-store[reference],w)
        result[form]=record
    return result
def control_report(rows):
    groups=defaultdict(list)
    for r in rows:
        for arm in ("intact","untouched_reset"):
            rec=r.get(arm)
            if rec is None: continue
            groups[f"{r['replicate']}/{r['delay']}/{r['condition']}/{arm}"].append((r["cue"],rec))
    return {k:dict(n=len(values),c=sum(t==s["c"] for t,s in values),v=sum(t==s["v"] for t,s in values),
                   nll=float(np.mean([s["logsumexp"]-s["true_logit"] for _,s in values]))) for k,values in groups.items()}
def verify_rows(rows,manifest):
    raw={(r["replicate"],r["trial_id"]):r for group in manifest["replications"].values() for r in group}
    ids=set()
    for r in rows:
        key=(r["replicate"],r["trial_id"])
        src=raw[key]; fact=r["fact"]
        uid=(*key,fact,r["delay"],r["condition"],r["write"],r["read"])
        require(uid not in ids and fact in (0,1) and r["context_id"]==src["context_id"] and
                r["lane"]==src["lane"] and r["cue"]==src["cues"][fact] and r["other_cue"]==src["cues"][1-fact] and
                r["candidates"]==src["candidates"][fact] and r["query"]==src["queries"][fact] and r["donor_trial_id"]==src["donor_trial_id"] and
                (r["delay"],r["condition"]) in CELLS and r["write"] in WRITE and r["read"] in READ,"Raw/manifest mismatch")
        donor=raw[(r["replicate"],r["donor_trial_id"])]["cues"][fact]
        ix=r["candidates"].index(donor)
        require(all(abs(a["scores"][ix]-a["donor_logit"])<1e-4 for a in r["arms"].values()),"Foil mismatch")
        ids.add(uid)
    return len(ids)==len(raw)*2*len(CELLS)*len(WRITE)*len(READ)
def optional(path):
    return json.loads(path.read_bytes()) if path.exists() else {}
def analyze(development,qualification,draws=DRAWS):
    raw=lines(qualification/"qualification_predictions.jsonl")
    pin=json.loads((HERE/"manifest_sha256.json").read_bytes())
    manifest=panels.load(HERE/"holdout.json",pin["holdout.json"])
    complete=verify_rows(raw,manifest)
    cells=clusters(raw); w=weights(6,draws)
    lang=language_report(lines(qualification/"language_predictions.jsonl"),draws)
    a=optional(development/"phase_a.json");sel=optional(development/"phase_b_selection.json")
    import hashlib
    proof=optional(qualification/"execution.json")
    receipt=development/"phase_b_selection.json"
    controls=lines(qualification/"context_controls.jsonl")
    cg=lines(development/"retention_geometry.jsonl"); qg=lines(qualification/"qualification_geometry.jsonl")
    for path,expected in ((development,{"geometry","read_development","retention_isolation"}),(qualification,{"closed_loop_qualification"})):
        receipt_data=optional(path/"execution.json")
        complete=complete and set(receipt_data.get("statuses",{}))==expected and all(v=="complete" for v in receipt_data.get("statuses",{}).values()) and receipt_data.get("before")==receipt_data.get("after")
    complete=complete and len(cg)==56 and len(qg)==336 and len(controls)==336 and sum(r["intact"] is not None for r in controls)==96 and len(lang)==3
    gates=evaluate(cells,w,lang,dict(
        geometry=a.get("replay",{}).get("passes_tolerance"),
        selection=bool(sel) and proof.get("selected_receipt_sha256")==hashlib.sha256(receipt.read_bytes()).hexdigest(),
        completeness=complete and all(optional(path/"resource.json").get("status")=="complete" for path in (development,qualification))))
    pooled={}
    first=weights(6,draws)
    rng=np.random.default_rng(SEED)
    rng.integers(6,size=(draws,6))
    idx=rng.integers(6,size=(draws,6))
    second=np.stack([(idx==i).sum(axis=1) for i in range(6)],axis=1)/6
    for k,left in cells.items():
        if k[0]!="A" or k[-1]!="all": continue
        right=cells.get(("B",*k[1:]))
        if right is None: continue
        obs={field:stat(np.concatenate((value,right[field])),np.concatenate((first,second),axis=1)/2)
             for field,value in left.items()}
        pooled["/".join(map(str,k[1:]))]=obs
    return dict(version="1.6.0",decision="PASS" if all(x["status"]=="PASS" for x in gates.values()) else "HOLD",
                draws=draws,seed=SEED,native_rows=len(raw),selected=sel.get("selected"),cells=compact(cells,w),pooled=pooled,
                ordinary_context=control_report(lines(qualification/"context_controls.jsonl")),language=lang,gates=gates)
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--development",type=Path,default=HERE/"development")
    ap.add_argument("--qualification",type=Path,default=HERE/"qualification")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    summary=analyze(args.development,args.qualification)
    with args.out.open("xb") as out: out.write(panels.encoded(summary))
    print(summary["decision"],summary["native_rows"])
