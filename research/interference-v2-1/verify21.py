"""Portable numeric replay from the native prediction archive. Requires only NumPy."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def must(ok, why):
    if not ok:
        raise ValueError(why)


def same(actual, expected, where):
    if isinstance(expected, dict):
        must(isinstance(actual,dict) and set(actual)==set(expected), where+" fields")
        for k,v in expected.items():
            same(actual[k],v,where+"."+str(k))
    elif isinstance(expected,list):
        must(isinstance(actual,list) and len(actual)==len(expected),where+" length")
        for i,v in enumerate(expected):
            same(actual[i],v,where+"["+str(i)+"]")
    elif isinstance(expected,bool) or expected is None:
        must(actual is expected, where)
    elif isinstance(expected,(int,float,np.number)):
        must(math.isclose(actual,expected,rel_tol=2e-10,abs_tol=2e-10),where)
    else:
        must(actual==expected,where)


@lru_cache(maxsize=16)
def draws(n):
    return np.random.Generator(np.random.PCG64(210901)).integers(0,n,(10000,n))


def interval(values):
    x=np.array(values,dtype=np.float64)
    must(len(x)>0 and np.isfinite(x).all(),"Invalid bootstrap vector")
    bs=x[draws(len(x))].mean(1)
    return {"mean":float(x.mean()),"ci95":[float(v) for v in np.percentile(bs,(2.5,97.5))]}


def check_score(s, target, foil, cands):
    v,n=s["vocab_size"],len(cands)
    w,r,rank=s["winner"],s["rival"],s["rank"]
    must(all(type(x) is int for x in (v,w,r,rank,target)) and 0<=w<v and 0<=r<v and r!=target
         and 1<=rank<=v and (w==target)==(rank==1) and (w==target or r==w),"Full winner/rival/rank")
    logits=s["candidate_logits"]
    must(n==32 and len(set(cands))==n and len(logits)==n and all(0<=c<v for c in cands),"Candidate alphabet")
    y=logits[cands.index(target)]
    rival=s["rival_logit"]
    must(all(math.isfinite(x) for x in [*logits,s["target_logit"],rival,s["log_partition"]]),"Native scores")
    same(s["target_logit"],y,"target logit")
    same(s["full_margin"],y-rival,"native margin")
    restricted=cands[max(range(n),key=logits.__getitem__)]
    must(restricted==s["restricted_winner"],"Candidate winner")
    candidate_rank=1+sum(z>y or (z==y and t<target) for t,z in zip(cands,logits,strict=True))
    must(rank>=candidate_rank,"Impossible native rank")
    must(all(rival>=z for t,z in zip(cands,logits,strict=True) if t!=target),"Impossible rival")
    if r in cands:
        same(rival,logits[cands.index(r)],"rival logit")
    must((rank==1 and (y>rival or (y==rival and target<r))) or
         (rank>1 and (y<rival or (y==rival and target>r))),"Native argmax tie order")
    must(s["log_partition"]>=max(y,rival)-1e-5,"Partition below maximum")
    return {"full":int(w==target),"restricted":int(restricted==target),"nll":s["log_partition"]-y,
            "rank":rank,"full_margin":y-rival,"cue_margin":y-logits[cands.index(foil)]}


def check_storage(r, group):
    x=r["storage"]
    n=r["facts"]; d=r["delay"]; length=n+d
    step=[k for k in group["order"] if k<n].index(r["query"])
    must(x["fact_step"]==step and all(len(x[k])==length for k in ("alphas","local_scales","betas","abs_overlap_query"))
         and len(x["later_abs_overlap_target_key"])==length-step-1,"Trace lengths")
    must(all(0<a<=1 for a in x["alphas"]) and all(0<=a<=1 for a in x["local_scales"]+x["betas"]),"Write bounds")
    for a in x["abs_overlap_query"]+x["later_abs_overlap_target_key"]:
        must(0<=a<=1.00001,"Normalized address overlap")
    later=x["alphas"][step+1:]
    same(x["later_log_cap_product"],sum(math.log(a) for a in later),"Log attenuation")
    same(x["cap_product"],math.prod(later),"Product attenuation")
    must(x["read_norm"]>=0 and x["state_norm"]>=0 and abs(x["read_anchor_cosine"])<=1.00001,"Storage scalars")
    must(x["cap_product_applicable"] is r["writer"].startswith("additive"),"Cap-product interpretation")
    if r["writer"] in ("selective62","ridge62"):
        must(all(a==1 for a in x["alphas"]),"Unexpected global rescale")
    if r["writer"]=="ridge62":
        ridge=x["ridge"]
        must(len(ridge["denominators"])==length and all(a>0 for a in ridge["denominators"]) and
             ridge["max_asymmetry"]>=0 and 0<ridge["min_eigenvalue"]<=ridge["max_eigenvalue"],"Ridge diagnostics")
    else:
        must("ridge" not in x,"Misclassified ridge trace")
    expected={"additive64":524288,"additive62":507904,"selective62":507904,"ridge62":523280}
    must(r["state_bytes"]==expected[r["writer"]],"Persistent state size")


def check_trial(r, group):
    a,q,n=r["assignment"],r["query"],r["facts"]
    must(a in (0,1) and 0<=q<n and n in (1,2),"Recipient assignment")
    cands=group["candidates"]; v=group["values"][:2]
    t,f=v[a^q],v[1^(a^q)]
    must(r["candidates"]==cands and [r["target"],r["foil"]]==[t,f],"Panel target, foil or alphabet")
    must((r["delay"]==0 and r["interference"]=="immediate") or
         (r["delay"] in (2,8,32) and r["interference"] in ("unrelated","competing")),"Condition")
    required=("correct","swapped","zero","none") if r["type"]=="trial" else ("intact","replay")
    must(set(r["scores"])==set(required),"Missing or extra controls")
    metrics={k:check_score(s,t,f,cands) for k,s in r["scores"].items()}
    if r["type"]=="reference":
        return metrics
    must((r["v0"],r["v1"])==tuple(v),"Fixed crossed orientation")
    if r["zero_matches_disabled_residual"]:
        same(r["scores"]["zero"],r["scores"]["none"],"Zero-matrix/disabled receipt")
    check_storage(r,group)
    return metrics


def witness(score):
    # The opposite actual bank must reproduce every candidate logit, the native winner and Z.
    return (tuple(score["candidate_logits"]),score["winner"],score["log_partition"])


def rebuild_cell(lanes):
    banks=("correct","swapped","zero","none")
    metrics=("full","restricted","nll","rank","full_margin","cue_margin")
    groups=sorted({g for g,a,q in lanes})
    facts=1+max(q for g,a,q in lanes)
    expect={(g,a,q) for g in groups for a in (0,1) for q in range(facts)}
    must(set(lanes)==expect,"Missing lane")
    for g,a,q in lanes:
        row=lanes[g,a,q]
        must(row[2]==lanes[g,1-a,q][3],"Swapped bank did not match the reciprocal correct forward")
    def vector(bank,m):
        return np.array([np.mean([lanes[g,a,q][0][bank][m] for a in (0,1) for q in range(facts)]) for g in groups])
    by={b:{m:interval(vector(b,m)) for m in metrics} for b in banks}
    gains={b+"_"+m:interval(vector("correct",m)-vector(b,m))
           for b in banks[1:] for m in ("full","restricted","full_margin","cue_margin")}
    D=joint=four=across=None
    if facts==2:
        D=interval([sum((1 if a==q else -1)*lanes[g,a,q][1] for a in (0,1) for q in (0,1))/4 for g in groups])
        def win(g,a,q):
            return lanes[g,a,q][0]["correct"]["full"]
        joint=interval([sum(all(win(g,a,q) for q in (0,1)) for a in (0,1))/2 for g in groups])
        four=interval([all(win(g,a,q) for q in (0,1) for a in (0,1)) for g in groups])
        across=interval([sum(all(win(g,a,q) for a in (0,1)) for q in (0,1))/2 for g in groups])
    quant={m:np.percentile([r[0]["correct"][m] for r in lanes.values()],[0,10,25,50,75,90,100]).tolist()
           for m in ("rank","full_margin","nll")}
    return {"trials":len(lanes),"groups":groups,"own_full":by["correct"]["full"],"own_restricted":by["correct"]["restricted"],
            "own_nll":by["correct"]["nll"],"own_full_margin":by["correct"]["full_margin"],"banks":by,"gains":gains,
            "group_full":vector("correct","full").tolist(),"group_nll":vector("correct","nll").tolist(),
            "group_margin":vector("correct","full_margin").tolist(),"D":D,"joint":joint,"all_four":four,
            "both_assignments_same_key":across,"quantiles_0_10_25_50_75_90_100":quant}


def compact(row, metrics):
    iq=row["candidates"].index
    own=row["scores"]["correct"]
    gap=own["candidate_logits"][iq(row["v0"])]-own["candidate_logits"][iq(row["v1"])]
    return metrics,gap,witness(own),witness(row["scores"]["swapped"])


def check_reset(receipt):
    tol=receipt["tolerance"]
    must(receipt["status"]=="PASS" and 0<=tol<=.001 and receipt["reference_frames_valid"] is True and
         receipt["attention_layers"]>0 and receipt["delta_and_convolution_layers"]>0 and
         receipt["between_histories_max_logit_difference"]<=tol,"Reset reference")
    must(len(receipt["history_comparisons"])==2,"Reset histories")
    for r in receipt["history_comparisons"]:
        must(r["trace_valid"] and r["same_unrestricted_winner"] and all(0<=r[k]<=tol for k in
             ("max_logit_error","attention_max_error","convolution_max_error")),"Reset history parity")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def iter_rows(path):
    op=gzip.open if Path(path).suffix==".gz" else open
    with op(path, "rt", encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def recount(folder,panel_dir):
    root=Path(folder); archive=root/"qualification.jsonl.gz"
    report=read(root/"summary.json")
    must(sha(archive)==report["raw_sha256"],"Qualification digest")
    check_reset(report["reset_receipt"])
    books={s:read(Path(panel_dir)/(s+".json")) for s in ("A","B")}
    groups={s:{g["group"]:g for g in book["groups"]} for s,book in books.items()}
    roles=("selected","warm","selected_init","v20","v20_init")
    labels={f"{r}.{s}" for s in (201,202) for r in roles}
    cells=defaultdict(dict); lang=defaultdict(dict); refs=defaultdict(dict); timings=Counter()
    for row in iter_rows(archive):
        s=row["split"]; kind=row["type"]
        if kind in ("trial","reference"):
            g,a,q=row["group"],row["assignment"],row["query"]
            m=check_trial(row,groups[s][g]); cell=f"{row['facts']}/{row['delay']}/{row['interference']}"
            if kind=="trial":
                label=row["model"]; must(label in labels,"Unknown model")
                key=s,cell,label; pos=g,a,q
                must(pos not in cells[key],"Duplicate observation")
                cells[key][pos]=compact(row,m)
            else:
                key=s,cell; pos=g,a,q
                must(pos not in refs[key],"Duplicate reference")
                refs[key][pos]={k:value["full"] for k,value in m.items()}
        elif kind=="language":
            i=row["item"]; k=(s,row["model"],row["bank"])
            must(row["target"]==books[s]["language"][i]["ids"][-1] and i not in lang[k],"Language target/duplicate")
            lang[k][i]=(row["log_partition"]-row["target_logit"])-(row["base_log_partition"]-row["base_target_logit"])
        elif kind in ("timing","reference_timing"):
            must(math.isfinite(row["seconds"]) and row["seconds"]>=0,"Timing")
            timings[kind]+=1
        else:
            raise ValueError("Unknown raw row")
    if report["status"]=="INCOMPLETE":
        checked=0
        for split,panel in report["panels"].items():
            for ident,bymodel in panel["cells"].items():
                for label,expected in bymodel.items():
                    lanes=cells[split,ident,label]
                    cell=rebuild_cell(lanes)
                    must(len(cell["groups"])==24,"Incomplete published context set")
                    same(expected,cell,"Completed before budget exit")
                    checked+=1
                same(read(root/"cells"/(split+"_"+ident.replace("/","_")+".json")),bymodel,"Cell artifact")
        return {"status":"INCOMPLETE","raw_sha256":sha(archive),"completed_native_cells":checked,
                "native_rows_checked":sum(len(a) for a in cells.values()),
                "reference_rows_checked":sum(len(a) for a in refs.values()),
                "language_rows_checked":sum(len(a) for a in lang.values()),
                "limitation":"Only completed native cells have independent paired intervals. No full claim."}
    expected_ids={f"{n}/{d}/{c}" for n in (1,2) for d in (0,2,8,32)
                  for c in (("immediate",) if d==0 else ("unrelated","competing"))}
    must(set(cells)=={(s,k,m) for s in books for k in expected_ids for m in labels}, "Incomplete measurement grid")
    must(set(refs)=={(s,k) for s in books for k in expected_ids},"Missing comparators")
    must(set(lang)=={(s,m,b) for s in books for m in labels for b in ("zero","carried")},"Language coverage")
    cells_checked=0; trials=0; qualifications={}
    for s,book in books.items():
        panel=report["panels"][s]; per={}; qualifications[s]={}
        group_order=[g["group"] for g in book["groups"]]
        must(len(group_order)==len(set(group_order))==24 and len(book["language"])==32,"Panel size")
        for ident in sorted(expected_ids):
            ns,ds,_=ident.split("/"); n,d=int(ns),int(ds); scope=group_order[:1 if d else 4]
            ref=refs[s,ident]
            must(set(ref)=={(g,a,q) for g in scope for a in (0,1) for q in range(n)},"Reference scope")
            same(panel["references"][ident],{k:{"hits":sum(x[k] for x in ref.values()),"n":len(ref)}
                 for k in ("intact","replay")},"Reference hit counts")
            per[ident]={}
            for m in sorted(labels):
                lanes=cells.pop((s,ident,m))
                must({g for g,a,q in lanes}==set(group_order),"Missing group")
                x=rebuild_cell(lanes); per[ident][m]=x
                same(panel["cells"][ident][m],x,"Native cell "+s+"/"+ident+"/"+m)
                trials+=len(lanes); cells_checked+=1
            for seed in (201,202):
                own=per[ident][f"selected.{seed}"]
                for role in roles[1:]:
                    other=per[ident][f"{role}.{seed}"]
                    for met,src in (("full","group_full"),("nll","group_nll"),("full_margin","group_margin")):
                        delta=interval(np.subtract(own[src],other[src]))
                        same(panel["training_contrasts"][ident][str(seed)][role][met],delta,"Training contrast")
        language_pass={}
        for m in labels:
            output={}
            for b in ("zero","carried"):
                l=lang[s,m,b];must(set(l)==set(range(32)),"Language items")
                output[b]=interval([l[i] for i in range(32)])
            output["pass"]=all(output[b]["ci95"][1]<=.25 for b in ("zero","carried"))
            same(panel["language"][m],output,"Language recount");language_pass[m]=output["pass"]
        for seed in (201,202):
            m=f"selected.{seed}"; passed=True; out={}
            for ident in sorted(expected_ids):
                n,d,_=ident.split("/"); cell=per[ident][m]
                now=cell["group_full"]; start=per[f"{n}/0/immediate"][m]["group_full"]
                retention=interval(np.subtract(now,.8*np.array(start))) if int(d) else None
                flags={"accuracy_pass":cell["own_full"]["mean"]>=(.65 if int(d) else .8),
                       "binding_pass":n=="1" or (cell["D"]["ci95"][0]>0 and cell["joint"]["mean"]>=.8),
                       "bank_specific_pass":all(cell["gains"][c+"_full"]["ci95"][0]>0 for c in ("swapped","zero")),
                       "retention_pass":retention is None or retention["ci95"][0]>=-1e-12}
                ok=all(flags.values());passed &= ok
                out[ident]={**flags,"paired_retention":retention,"pass":bool(ok)}
            all_pass=bool(passed and language_pass[m])
            same(panel["gates"][str(seed)],{"cells":out,"language_pass":language_pass[m],"pass":all_pass},"Gate")
            qualifications[s][str(seed)]=all_pass
    status="FULL" if all(ok for p in qualifications.values() for ok in p.values()) else "HOLD"
    must(report["status"]==status, "Recount contradicts published decision")
    must(report["runtime_resources"]["frozen_parameters_requiring_grad"]==0 and 0<=report["wall_seconds"]<=9000,
         "Runtime resources")
    return {"status":status,"raw_sha256":sha(archive),"panels":qualifications,"native_cells":cells_checked,
            "native_trials":trials,"language_rows":sum(len(x) for x in lang.values()),
            "reference_rows":sum(len(x) for x in refs.values()),"timing_rows":dict(timings),
            "limitations":"Full-vocabulary argmax, strongest rival, rank and log partition are forward-time receipts. Replay checks their consistency and independently checks archived candidate logits."}


def recount_development(folder,panel_dir):
    """Rebuild the frozen final development cells, ranking and matched comparator cells."""
    root=Path(folder); book=read(Path(panel_dir)/"dev.json")
    index={g["group"]:g for g in book["groups"]}
    selected=read(root/"selection.json")
    step=selected["common_step"];tag=f"selection-step{step}"
    validation=read(root/"validation.json")
    comparators=read(root/"comparators.json")
    scopes={tag:validation["models"],"matched-comparators":comparators}
    archive=root/"development.jsonl.gz"
    grouped=defaultdict(dict); langs=defaultdict(dict)
    for r in iter_rows(archive):
        if r["tag"] not in scopes:
            continue
        must(r["split"]=="dev","Development rows crossed a partition")
        if r["type"]=="trial":
            g,a,q=r["group"],r["assignment"],r["query"]
            must(g in [x["group"] for x in book["groups"][4:]],"Monitor group in selection")
            data=check_trial(r,index[g]); ident=f"{r['facts']}/{r['delay']}/{r['interference']}"
            key=(r["tag"],ident,r["model"]); pos=g,a,q
            must(pos not in grouped[key],"Duplicate development response")
            grouped[key][pos]=compact(r,data)
        elif r["type"]=="language":
            i=r["item"]; key=r["model"],r["bank"]
            must(r["tag"]==tag and i not in langs[key] and r["target"]==book["language"][i]["ids"][-1],
                 "Development language target")
            langs[key][i]=r["log_partition"]-r["target_logit"]-(r["base_log_partition"]-r["base_target_logit"])
    expect={(t,c,m) for t,table in scopes.items() for c,by in table.items() for m in by}
    must(set(grouped)==expect,"Unexpected or missing development cells")
    decisions={}; compared=0
    order=("1/0/immediate","2/0/immediate","2/8/competing","2/8/unrelated","2/32/unrelated","2/32/competing")
    writers=("additive64","additive62","selective62","ridge62"); readers=("original","corrected")
    candidates=[f"{w}.{r}.{s}" for w in writers for r in readers for s in (201,202)]
    expected_groups=sorted(g["group"] for g in book["groups"][4:])
    for t,table in scopes.items():
        must(set(table)==set(order),"Development conditions")
        for c,values in table.items():
            if t==tag:
                must(set(values)==set(candidates),"Factorial coverage")
            for m,record in values.items():
                result=rebuild_cell(grouped[t,c,m])
                same(record,result,"Development native cell")
                must(result["groups"]==expected_groups,"Selection contexts")
                compared+=1
                if t==tag:
                    decisions[c,m]=result
    lang_pass={}
    must(set(langs)=={(m,b) for m in candidates for b in ("zero","carried")},"Development language arms")
    for m in candidates:
        estimates={}
        for b in ("zero","carried"):
            l=langs[m,b];must(set(l)==set(range(32)),"Development ordinary prompt scope")
            estimates[b]=interval([l[i] for i in range(32)])
        estimates["pass"]=all(estimates[b]["ci95"][1]<=.25 for b in ("zero","carried"))
        same(validation["language"][m],estimates,"Development language")
        lang_pass[m]=estimates["pass"]
    ranking=[]
    for w in writers:
        for r in readers:
            valid=True; accuracy=[]; nll=[]; language_ok=True
            for s in (201,202):
                m=f"{w}.{r}.{s}";language_ok &= lang_pass[m]
                for c in order:
                    x=decisions[c,m];n,d,_=c.split("/")
                    vals=x["own_full"]["mean"];accuracy.append(vals);nll.append(x["own_nll"]["mean"])
                    valid &= vals>=(.8 if int(d)==0 else .65)
                    valid &= all(x["gains"][b+"_full"]["ci95"][0]>0 for b in ("zero","swapped"))
                    if n=="2":
                        valid &= x["D"]["ci95"][0]>0 and x["joint"]["mean"]>=.8
                    if int(d):
                        initial=decisions[f"{n}/0/immediate",m]["group_full"]
                        valid &= interval(np.subtract(x["group_full"],.8*np.array(initial)))["ci95"][0]>=-1e-12
            ranking.append({"writer":w,"readout":r,"order":len(ranking),"language_pass":bool(language_ok),
                            "dev_performance_pass":bool(valid),"minimum_cell_accuracy":min(accuracy),
                            "mean_cell_accuracy":float(np.mean(accuracy)),"mean_cell_nll":float(np.mean(nll))})
    ranking.sort(key=lambda a:(not a["language_pass"],not a["dev_performance_pass"],-a["minimum_cell_accuracy"],
                               -a["mean_cell_accuracy"],a["mean_cell_nll"],a["order"]))
    same(validation["ranking"],ranking,"Development ranking")
    winner=ranking[0]
    must((selected["writer"],selected["readout"])==(winner["writer"],winner["readout"]),"Selected architecture")
    fit_gate=winner["language_pass"] and winner["dev_performance_pass"] and step>=80
    must(selected["development_gates_met"]==fit_gate,"Development eligibility")
    factors=read(root/"factorial.json")
    must(len(factors)==len(order)*2*10,"Factorial size")
    seen=set()
    for f in factors:
        c,s,left,right=f["condition"],f["seed"],f["left"],f["right"]
        ident=c,s,left,right;must(ident not in seen,"Duplicate factorial output");seen.add(ident)
        lhs=decisions[c,f"{left}.{s}"];rhs=decisions[c,f"{right}.{s}"]
        for k in ("group_full","group_nll","group_margin"):
            same(f[k],interval(np.subtract(lhs[k],rhs[k])),"Factorial contrast")
    return {"status":selected["status"],"raw_sha256":sha(archive),"step":step,"independent_selection":winner,
            "development_gates_met":bool(fit_gate),"native_cells":compared,"factorial_contrasts":len(factors),
            "language_rows":sum(map(len,langs.values())),
            "scope":"Final development selection and matched comparator rows. Monitoring and optimizer receipts have separate scope."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--panels",type=Path,required=True);p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path);p.add_argument("--development",action="store_true")
    args=p.parse_args()
    fn=recount_development if args.development else recount
    result=fn(args.archive,args.panels)
    txt=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as f:
            f.write(txt+"\n")
    else:
        print(txt)


if __name__=="__main__":
    main()
