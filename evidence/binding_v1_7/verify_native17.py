"""Independent replay of published native scores. No torch, model access or native scorer imports."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement,product
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np


MODELS=("historical","novelty","plain","delta","projection_only","writer_only","combined")
BOOKS={"train":"train.json","dev":"dev.json","A":"qualification_A.json","B":"qualification_B.json"}
ASSIGN={"single":("single","single_donor"),"crossed":("A","C")}
SLOTS=(("single",0,"immediate"),("crossed",0,"immediate"),
       *(("crossed",k,s) for k in (2,8,32) for s in ("unrelated","competing")))
METRICS=("restricted","unrestricted","margin","nll","candidate_ce","target_logit")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def check(actual,expected,path):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),"Different fields at "+path)
        for k,v in expected.items():check(actual[k],v,path+"/"+k)
    elif isinstance(expected,(list,tuple)):
        require(len(actual)==len(expected),"Different shape at "+path)
        for i,v in enumerate(expected):check(actual[i],v,f"{path}/{i}")
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        require(math.isclose(float(actual),float(expected),abs_tol=1e-9,rel_tol=1e-9),"Numerical mismatch at "+path)
    else:
        require(actual==expected,"Value mismatch at "+path)


def exact(xs):
    """Enumerate the 35 occupancy patterns with their multinomial multiplicities, yielding 256 draws."""
    require(len(xs)==4,"Require four independent contexts")
    draws=[]
    for indices in combinations_with_replacement(range(4),4):
        multiplicity=24//math.prod(math.factorial(n) for n in Counter(indices).values())
        draws.extend([fmean(xs[i] for i in indices)]*multiplicity)
    require(len(draws)==256,"Unexpected number of resamples")
    draws.sort()
    def percentile(p):
        rank=255*p; k=math.floor(rank)
        return draws[k]+(rank-k)*(draws[k+1]-draws[k])
    return dict(mean=fmean(xs),ci95=[percentile(.025),percentile(.975)])


def compute_head(z,ids,target,foil):
    scores=z["scores"]
    require(len(ids)==len(set(ids))==len(scores)==32 and all(math.isfinite(v) for v in scores),
            "Invalid restricted scores")
    peak=max(scores); restricted_winner=ids[scores.index(peak)]
    require(z["c"]==restricted_winner and type(z["v"]) is int and z["v"]>=0,"Invalid recorded winner")
    if z["v"] in ids:
        require(scores[ids.index(z["v"])]==peak,"Vocabulary winner loses to a recorded candidate")
    lse=z["logsumexp"]; target_score=scores[ids.index(target)]
    part=peak+math.log(math.fsum(math.exp(x-peak) for x in scores))
    require(math.isfinite(lse) and lse+1e-4>=part,"Invalid full-vocabulary normalization")
    return dict(restricted=int(restricted_winner==target),unrestricted=int(z["v"]==target),nll=lse-target_score,
                candidate_ce=part-target_score,margin=target_score-scores[ids.index(foil)],target_logit=target_score)


def four_logit_interaction(grid,ids,values):
    a,b=(ids.index(i) for i in values[:2])
    def preference(assignment,query):
        row=grid[assignment,query]["scores"]
        return row[a]-row[b]
    return ((preference("A",0)-preference("C",0))-(preference("A",1)-preference("C",1)))/4


def load_json(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()] if path.is_file() else []


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def object_sha(obj):
    raw=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()
    return sha256(raw).hexdigest()


def unique(rows,key):
    result={key(r):r for r in rows}
    require(len(result)==len(rows),"Repeated raw observation")
    return result


def fixed(existing,k,value):
    if k in existing:
        require(existing[k]==value,"Repeated identical query/bank has inconsistent readings")
    else:
        existing[k]=value


def row_key(r):
    return (r["replicate"],r["tier"],r.get("delay",0),r.get("condition","immediate"),
            r["context"],r["assignment"],r["query"])


def audit_metadata(r,books):
    rep,tier,d,kind,c,form,q=row_key(r)
    require(rep in ("A","B") and (tier,d,kind) in SLOTS,"Invalid split or stage")
    fs=ASSIGN[tier]; ctx=books[rep]["contexts"][c]
    require(ctx["context_id"]==c and form in fs and q in range(1 if tier=="single" else 2),"Invalid query")
    donor=fs[1-fs.index(form)]
    require(r["target"]==ctx["form"][form]["answers"][q] and r["foil"]==ctx["form"][donor]["answers"][q]
            and r["candidates"]==books[rep]["candidates"],"Incorrect target, donor or candidate ordering")
    return ctx


def planned(tier,selected):
    stages=SLOTS[:1] if tier=="single" else SLOTS[:2] if tier=="crossed" else SLOTS
    plain=set(); native=set(); competence=set()
    for r,c in product(("A","B"),range(4)):
        for t,n,k in SLOTS[:2]:
            for form,q in product(ASSIGN[t],range(1 if t=="single" else 2)):
                competence.add((r,t,n,k,c,form,q))
        if tier is None:
            continue
        for t,n,k in stages:
            for form,q in product(ASSIGN[t],range(1 if t=="single" else 2)):
                key=(r,t,n,k,c,form,q)
                plain.add(key)
                for m in (MODELS if n==0 else dict.fromkeys((selected,"historical","plain"))):
                    native.add((*key,m))
    return competence,plain,native


def grid_records(folder,books,selected,tier,complete):
    obs=unique(lines(folder/"native.jsonl"),lambda r:(*row_key(r),r["model"]))
    plain=unique(lines(folder/"context.jsonl"),row_key)
    competence=unique(lines(folder/"competence.jsonl"),row_key)
    scheduled=planned(tier,selected)
    for actual,expected in zip((competence,plain,obs),scheduled,strict=True):
        require(set(actual)<=expected,"Raw score outside licensed tier or manifest")
        if complete:require(set(actual)==expected,"Missing scheduled rows after reported completion")
    bare={}
    for dataset in (competence,plain):
        for key,r in dataset.items():
            audit_metadata(r,books)
            rep,t,n,c,context,f,q=key
            for arm in ("intact","untouched_reset"):
                compute_head(r[arm],r["candidates"],r["target"],r["foil"])
            fixed(bare,(rep,context,q),r["untouched_reset"])
            if dataset is plain and n==0:
                require(key in competence and r["intact"]==competence[key]["intact"],"Immediate intact replay mismatch")
    cache={}; clusters=defaultdict(lambda:defaultdict(dict))
    for key,r in obs.items():
        ctx=audit_metadata(r,books)
        rep,tier,n,kind,c,form,q,model=key
        require(key[:-1] in plain,"Missing paired ordinary baseline")
        fs=ASSIGN[tier]; twin=fs[1-fs.index(form)]
        partner=obs.get((rep,tier,n,kind,c,twin,q,model))
        scored=r["arms"]
        require(set(scored)==({"own","swapped","zero","reset","donor_restore_recipient"} if model==selected else
                              {"own","swapped","zero","reset"}),"Unexpected native control")
        if partner:
            require(scored["swapped"]==partner["arms"]["own"],"Donor score is inconsistent with reciprocal record")
            for field in ("donor_bank_distance","donor_read_distance"):
                require(math.isfinite(r[field]) and r[field]>=0 and r[field]==partner[field],"Donor distance mismatch")
        for a in ("zero","reset"):
            fixed(cache,(rep,tier,c,q,model,a),scored[a])
        arms={**scored,**{a:plain[key[:-1]][a] for a in ("intact","untouched_reset")}}
        cluster=clusters[(rep,tier,n,kind,model)][c]
        cluster[form,q]=(r,{a:compute_head(z,r["candidates"],r["target"],r["foil"]) for a,z in arms.items()},arms)
    cells={}; vectors={}
    for g,by_ctx in clusters.items():
        rep,tier,n,kind,model=g
        expected=set(product(ASSIGN[tier],range(1 if tier=="single" else 2)))
        if set(by_ctx)!=set(range(4)) or any(set(x)!=expected for x in by_ctx.values()):continue
        stats=defaultdict(list)
        for c,entries in sorted(by_ctx.items()):
            names=next(iter(entries.values()))[1].keys()
            for a in names:
                for m in METRICS:
                    vals=[z[1][a][m] for z in entries.values()]
                    stats[a+"/"+m].append(fmean(vals))
                if tier=="crossed":
                    matrix={k:z[2][a] for k,z in entries.items()}
                    d=four_logit_interaction(matrix,books[rep]["candidates"],books[rep]["contexts"][c]["values"])
                    require(abs(d-stats[a+"/margin"][-1])<1e-9,"Signed crossed interaction differs from four logits")
            for a in ("zero","reset","swapped","donor_restore_recipient"):
                if a not in names:continue
                for m in METRICS:
                    stats["own-"+a+"/"+m].append(stats["own/"+m][-1]-stats[a+"/"+m][-1])
            if "donor_restore_recipient" in names:
                stats["restore-swapped/margin"].append(stats["donor_restore_recipient/margin"][-1]-stats["swapped/margin"][-1])
        vectors[g]=stats
        cells["/".join(map(str,g))]={k:exact(v) for k,v in stats.items()}
    comp={}
    for rep,tier in product(("A","B"),ASSIGN):
        given=[r for k,r in competence.items() if k[:2]==(rep,tier)]
        if len(given)!=(8 if tier=="single" else 16):continue
        comp[rep+"/"+tier]={a:dict(n=len(given),restricted=sum(r[a]["c"]==r["target"] for r in given),
                                     unrestricted=sum(r[a]["v"]==r["target"] for r in given))
                              for a in ("intact","untouched_reset")}
    return obs,plain,competence,cells,vectors,comp


def language_replay(folder,selected,examples,complete):
    raw=lines(folder/"language.jsonl");indexed=unique(raw,lambda r:(r["form"],r["index"]))
    expected=set(product(("intact","reset"),range(8)))
    require(set(indexed)<=expected and (not complete or set(indexed)==expected),"Invalid language coverage")
    contrasts=defaultdict(list)
    for row in raw:
        target=examples[row["index"]]["tokens"][-1]
        require(row["target"]==target and set(row["models"])=={"historical",selected},"Language target/model mismatch")
        def nll(z):
            loss=z["logsumexp"]-z["target_logit"]
            require(math.isfinite(loss) and loss>=-1e-5 and type(z["v"])==int,"Invalid language head")
            return loss
        for m,z in row["models"].items():
            contrasts[row["form"]+"/"+m].append(nll(z)-nll(row["untouched"]))
    # The primary analysis uses archived row order for the seeded language Monte Carlo bootstrap.
    result={}
    for k,arr in contrasts.items():
        if len(arr)==8:
            # Independent multinomial-count representation for the same seeded draws.
            draws=np.random.default_rng(170740).integers(0,8,(20000,8))
            freq=np.stack([(draws==i).sum(1) for i in range(8)],1)
            dist=np.einsum("ij,j->i",freq,np.array(arr))/8
            result[k]=dict(mean=fmean(arr),ci95=np.percentile(dist,[2.5,97.5]).tolist())
    return raw,result


def edit_replay(rows,dev,selected,complete):
    names=set(("historical","novelty","plain","delta","writer_only","combined",selected))-{None}
    indexed=unique(rows,lambda r:(r["context"],r["model"],r["changed_key"],r["query"]))
    expected=set(product(range(2),names,(0,1),(0,1)))
    require(set(indexed)<=expected and (not complete or set(indexed)==expected),"Unexpected edit coverage")
    grouped=defaultdict(dict); bases={}; distances={}
    for (c,m,edited,q),r in indexed.items():
        book=dev["candidates"];ctx=dev["contexts"][c];before=ctx["form"]["A"]["answers"];after=ctx["form"]["change"+str(edited+1)]["answers"]
        require([r["old_target"],r["target"],r["original_changed_value"],r["replacement"]]==
                [before[q],after[q],before[edited],after[edited]] and r["candidates"]==book,"Edit metadata mismatch")
        fixed(bases,(c,m,q),r["before"]);fixed(distances,(c,m,edited),r["bank_edit_norm"])
        require(all(math.isfinite(r[k]) and r[k]>=0 for k in ("bank_edit_norm","read_edit_norm")),"Invalid edit norms")
        for event,values in (("before",before),("after",after)):
            compute_head(r[event],book,values[q],values[q^1])
        grouped[m][c,edited,q]=r
    estimates={}
    for model,items in grouped.items():
        direct=[r for (c,j,q),r in items.items() if j==q]; collateral=[r for (c,j,q),r in items.items() if j!=q]
        for name,field in (("restricted","c"),("unrestricted","v")):
            at_risk=[r for r in collateral if r["before"][field]==r["target"]]
            broken=sum(r["after"][field]!=r["target"] for r in at_risk)
            def change(r):
                b=r["candidates"];p=b.index(r["replacement"]);q=b.index(r["original_changed_value"])
                def gap(x):return x["scores"][p]-x["scores"][q]
                return gap(r["after"])-gap(r["before"])
            shifts=[change(r) for r in direct]
            estimates[model+"/"+name]=dict(collateral_queries=len(collateral),collateral_at_risk=len(at_risk),
                collateral_breaks=broken,break_rate=broken/len(at_risk) if at_risk else None,edited_queries=len(direct),
                old_correct=sum(r["before"][field]==r["old_target"] for r in direct),
                new_correct=sum(r["after"][field]==r["target"] for r in direct),preference_shift_sum=math.fsum(shifts),
                target_preference_shift=fmean(shifts) if shifts else None)
    return estimates


def gate_register(v):
    return "BLOCKED" if v is None else ("PASS" if v else "FAIL")


def decisions(cells,vectors,comp,lang,selection,integrity):
    gates={};chosen=selection.get("selected")
    for rep in ("A","B"):
        for tier,n,cond in SLOTS:
            key=(rep,tier,n,cond,chosen);stem=f"{rep}/{tier}/{n}/{cond}"
            cell=cells.get(stem+"/"+str(chosen)); data=vectors.get(key)
            intact=None if not cell else cell["intact/unrestricted"]["mean"]>=.8
            sample=comp.get(f"{rep}/{tier}")
            if sample and n==0:intact=sample["intact"]["unrestricted"]>=.8*sample["intact"]["n"]
            dev_ok=selection.get("intact_development_qualified",{})
            full_ok=intact and (dev_ok.get(tier,False) if isinstance(dev_ok,dict) else dev_ok)
            gates[stem+"/intact_competence"]=gate_register(intact)
            for scope,minimum in (("restricted",.5),("unrestricted",.25)):
                eligible=cell is not None and (scope=="restricted" or full_ok)
                passed=None
                if eligible:
                    passed=(cell["own/"+scope]["mean"]>=minimum and
                            min(cell["own-swapped/"+scope]["ci95"][0],cell["own-zero/"+scope]["ci95"][0])>0)
                gates[stem+"/"+scope]=gate_register(passed)
            gates[stem+("/crossed_D" if tier=="crossed" else "/single_bank_margin")]=gate_register(
                None if cell is None else cell["own/margin"]["ci95"][0]>0)
            if n==0:
                passed=None
                if data and fmean(data["own-swapped/margin"])>0:
                    restore=exact([y-.5*x for x,y in zip(data["own-swapped/margin"],data["restore-swapped/margin"],strict=True)])
                    cell["restore_above_half_contrast"]=restore
                    passed=restore["mean"]>=0 and cell["restore-swapped/margin"]["ci95"][0]>0
                gates[stem+"/first_read_mediation"]=gate_register(passed)
            else:
                prior=vectors.get((rep,tier,0,"immediate",chosen))
                for scope in ("restricted","unrestricted"):
                    passed=None
                    if data and prior:
                        x0=prior["own/"+scope]; x1=data["own/"+scope]
                        diff=exact([b-.8*a for a,b in zip(x0,x1,strict=True)])
                        cell["retained_minus_80pct/"+scope]=diff
                        if scope=="restricted" or full_ok:
                            passed=sum(x0)>0 and diff["mean"]>=-1e-12
                    gates[stem+"/retention_"+scope]=gate_register(passed)
    for form in ("intact","reset"):
        r=lang.get(f"{form}/{chosen}")
        gates["language/"+form]=gate_register(None if r is None else r["mean"]<=.25)
    for name,val in integrity.items():
        gates["integrity/"+name]=gate_register(val)
    return gates


def verify(campaign,package,summary):
    files={s:package/name for s,name in BOOKS.items()}
    pins=load_json(package/"panel_sha256.json")
    for path in files.values():require(file_sha(path)==pins[path.name],"Manifest digest mismatch")
    books={s:load_json(path) for s,path in files.items()}
    language_book=load_json(package.parent/"qualification_v1_2"/"panels.json")["language"]
    source=campaign/"development"/"selection.json"; selection=load_json(source)
    chosen=selection.get("selected"); tier=selection.get("tier")
    if selection:
        require(chosen in MODELS and tier in ("single","crossed","delays") and selection["selected_sha256"]==
                selection["candidate_sha256"][chosen],"Malformed frozen selection")
        for k,v in (("training",books["train"]),("dev",books["dev"]),("language",language_book[:4])):
            require(selection[k+"_sha256"]==object_sha(v),"Development input hash mismatch")
        controls=selection["intact_development_controls"];eligibility=selection["intact_development_qualified"]
        for key,d in controls.items():
            require(eligibility[key]==(sum(r["winner"]==r["target"] for r in d)/len(d)>=.8),"Development competence mismatch")
    status={};native_complete=False
    for stage in ("development","native","audit"):
        path=campaign/stage; job=load_json(path/"execution.json"); resource=load_json(path/"resource.json")
        status[stage]=bool(resource.get("status")=="complete" and job.get("complete") and job.get("frozen_before")==job.get("frozen_after")) if resource else None
        if job:
            require(job["stage"]==stage,"Execution stage mismatch")
            if stage=="native":
                require(source.is_file() and job["selection_sha256"]==file_sha(source),"Native selection receipt mismatch")
                native_complete=bool(job.get("tasks",{}).get("licensed_native")=="complete")
    folder=campaign/"native"
    obs,plain,comprows,cells,vectors,comp=grid_records(folder,books,chosen,tier,native_complete)
    languages,lang=language_replay(folder,chosen,language_book[8:16],native_complete)
    edit_rows=lines(folder/"development_edits.jsonl")
    edits=edit_replay(edit_rows,books["dev"],chosen,load_json(folder/"execution.json").get("tasks",{}).get("matched_writer_edits")=="complete")
    gates=decisions(cells,vectors,comp,lang,selection,status)
    out=dict(version="1.7.0",selected=chosen,tier=tier,decision="PASS" if all(v=="PASS" for v in gates.values()) else "HOLD",
             gates=gates,counts=dict(native_rows=len(obs),context_rows=len(plain),language_rows=len(languages)),
             cells=cells,language=lang,competence=comp,development_edits=edits)
    check(out,summary,"frozen summary")
    provenance={p.name:file_sha(p) for p in files.values()}
    for path in sorted(x for x in folder.glob("*.json*") if x.is_file()):
        provenance["native/"+path.name]=file_sha(path)
    if source.is_file(): provenance["development/selection.json"]=file_sha(source)
    return dict(version="1.7.0",decision=out["decision"],raw_counts={**out["counts"],"competence_rows":len(comprows),
                "development_edit_rows":len(edit_rows)},complete_cells=len(cells),gates=dict(Counter(gates.values())),
                summary_matches=True,provenance=provenance,bootstrap="all 256 whole-context resamples per four-context panel",
                vocabulary_limit="Recorded unrestricted argmax and log partition are replayed. Candidate logits can disprove inconsistent winners; the omitted remaining logits preclude independent full-head argmax reconstruction.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--campaign",type=Path)
    ap.add_argument("--summary",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    report=verify(args.campaign or args.package,args.package,load_json(args.summary))
    report["summary_sha256"]=file_sha(args.summary)
    with args.out.open("x",encoding="utf8",newline="\n") as out:
        json.dump(report,out,indent=2,allow_nan=False);out.write("\n")
    print(report["decision"],report["raw_counts"])


if __name__=="__main__": main()
