"""Independent v1.6 checks using public receipts. No model interface or parameter files."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ARMS = ("own","swapped","zero","reset")
CONDITIONS = ((0,"immediate"),(2,"unrelated"),(2,"competing"),(8,"unrelated"),(8,"competing"),
              (32,"unrelated"),(32,"competing"))
WRITES = ("ordinary","gated","frozen_before_second","frozen_after_both")
READS = ("original","selected")
REPS = ("A","B")
DRAWS = 20000
SEED = 160621
SCORE_NAMES = ("candidate","vocab","margin","two","ce32","full_ce","true_logit","other_logit")


def ensure(value, message):
    if not value:
        raise ValueError(message)


def equal(x,y,message,tol=1e-8):
    ensure(np.allclose(x,y,atol=tol,rtol=tol),message)


def json_obj(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def head(s, ids, true, foil):
    scores=np.asarray(s["scores"],dtype=np.float64)
    ensure(len(ids)==len(set(ids))==32 and scores.shape==(32,) and np.isfinite(scores).all(), "Candidate set or scores")
    ensure(true!=foil and true in ids and foil in ids,"Pair identities")
    c,v=s["c"],s["v"]
    ensure(isinstance(v,int) and 0<=v and ids[int(scores.argmax())]==c,"Head winner")
    if v in ids:
        equal(scores[ids.index(v)],scores.max(),"Unrestricted winner loses within candidate subset")
    t,f=scores[ids.index(true)],scores[ids.index(foil)]
    equal(t,s["true_logit"],"True logit index")
    equal(f,s["donor_logit"],"Donor logit index")
    if not math.isfinite(s["other_logit"]):
        raise ValueError("Nonfinite other-fact logit")
    lse=np.logaddexp.reduce(scores)
    part=s["logsumexp"]
    ensure(math.isfinite(part) and part>=lse-2e-5 and part>=s["other_logit"]-2e-5,"Full partition consistency")
    m=t-f
    return np.asarray([c==true,v==true,m,(m>0)+.5*(m==0),lse-t,part-t,t,s["other_logit"]],dtype=float)


def validate_meta(r, manifest):
    x=manifest[r["replicate"],r["trial_id"]]
    f=r["fact"]
    ensure(f in (0,1) and (r["delay"],r["condition"]) in CONDITIONS,"Qualification cell")
    ensure(all(r[k]==x[k] for k in ("replicate","trial_id","donor_trial_id","context_id","lane")) and
           r["cue"]==x["cues"][f] and r["query"]==x["queries"][f] and r["candidates"]==x["candidates"][f] and
           r["other_cue"]==x["cues"][1-f],"Key/fact mismatch against panel")
    twin=manifest[r["replicate"],r["donor_trial_id"]]
    ensure(twin["donor_trial_id"]==r["trial_id"] and twin["context_id"]==r["context_id"] and
           twin["candidates"][f]==r["candidates"] and twin["queries"][f]==r["query"],"Nonreciprocal control cue")
    return twin["cues"][f]


def cell_id(r):
    return (r["replicate"],r["delay"],r["condition"],r["write"],r["read"])


def row_id(r):
    return r["context_id"],r["lane"],r["fact"]


def head_identity(s):
    return s["v"],s["logsumexp"],tuple(s["scores"])


def native_rows(data, manifest, selected):
    cells=defaultdict(dict)
    constants={}
    aliases={}
    for r in data:
        foil=validate_meta(r,manifest)
        cell,key=cell_id(r),row_id(r)
        ensure(r["write"] in WRITES and r["read"] in READS and key not in cells[cell] and set(r["arms"])==set(ARMS),
               "Repeated or invalid read/write row")
        vals=[]
        for a in ARMS:
            s=r["arms"][a]
            vals.append(head(s,r["candidates"],r["cue"],foil))
            observed=head_identity(s)
            if a in ("zero","reset"):
                const_key=(r["replicate"],r["context_id"],r["fact"],r["read"],a)
                ensure(constants.setdefault(const_key,observed)==observed,"Nonconstant same-query control")
        cells[cell][key]=np.stack(vals)
        # All duplicated frozen paths should be bit-identical under the respective query/read.
        if r["write"].startswith("frozen_") or (r["write"]=="ordinary" and r["delay"]==0):
            label="frozen_after_both" if r["write"]=="ordinary" else r["write"]
            target=(r["replicate"],r["trial_id"],r["fact"],r["read"],label)
            obj=tuple(head_identity(r["arms"][a]) for a in ARMS)
            ensure(aliases.setdefault(target,obj)==obj,"Changed frozen or immediate alias")
    raw={(cell_id(r),row_id(r)):r for r in data}
    for (cell,key),r in raw.items():
        c,l,f=key
        twin=raw[cell,(c,1-l,f)]
        ensure(head_identity(r["arms"]["swapped"])==head_identity(twin["arms"]["own"]),
               "Donor arm is not reciprocal")
        if selected=="original":
            other=raw[(cell[:-1]+("original",),key)]
            ensure(r["arms"]==other["arms"],"Selected original alias disagrees")
    all_keys={(rep,d,co,w,e) for rep in REPS for d,co in CONDITIONS for w in WRITES for e in READS}
    ensure(set(cells)==all_keys,"Missing qualification cell")
    expected={(i,l,f) for i in range(6) for l in (0,1) for f in (0,1)}
    ensure(all(set(by)==expected for by in cells.values()),"Incomplete twin/fact block")
    return {k:np.stack([by[t] for t in sorted(expected)]).reshape(6,2,2,4,len(SCORE_NAMES))
            for k,by in cells.items()}


def group_context(x,fact):
    # Row tensor is ordered context, lane, fact, arm, metric.
    return x.mean((1,2)) if fact=="all" else x[:,:,int(fact)].mean(1)


def interval(data, seed=SEED):
    """Whole units remain paired in a single 1D contrast. Each replicate has six units."""
    a=np.asarray(data,dtype=float)
    indexes=np.random.default_rng(seed).integers(len(a),size=(DRAWS,len(a)))
    q=np.percentile(a[indexes].mean(1),[2.5,97.5])
    return (float(a.mean()),float(q[0]),float(q[1]))


def native_gate(x):
    # Original pair rows retain all outcomes even when a native endpoint fails.
    x=group_context(x,"all")
    points={}
    result=True
    for m,minimum in ((0,.50),(1,.25)):
        own=x[:,0,m]
        points[SCORE_NAMES[m]+"/own"]=interval(own)
        result &= own.mean()>=minimum
        for a in (1,2):
            ci=interval(own-x[:,a,m])
            points[SCORE_NAMES[m]+"/own-"+ARMS[a]]=ci
            result &= ci[1]>0
    return bool(result),points


def retention_rows(archive, isolated):
    seen=set()
    extrema=defaultdict(list)
    for r in archive:
        key=tuple(r[k] for k in ("replicate","context_id","delay","condition","write"))
        ensure(key not in seen and key[2:4] in CONDITIONS and key[4] in WRITES,"Retention key")
        seen.add(key)
        delay,rule=r["delay"],r["write"]
        n=5*delay
        ensure(r["splice_updates"]==n,"Retention trace update count")
        eq=.9**n
        equal(r["ordinary_isolated_amplitude"],eq,"Isolated retention multiplier",1e-12)
        g=r["geometry"]
        ensure(np.isfinite(list(g.values())).all(),"Nonfinite retention geometry")
        for name in ("closure_max_abs","bound_excess"):
            ensure(0<=g[name]<=2e-6,"Recorded "+name+" too large")
            extrema[name].append(g[name])
        for name in ("old_contrast_norm","differential_deposit_norm","differential_gate_norm","common_deposit_norm"):
            ensure(g[name]>=0,"Negative component norm")
        ensure(-1e-6<=g["survival_min"]<=g["survival_mean"]+1e-6 and
               g["survival_mean"]<=g["survival_max"]+1e-6 and g["survival_max"]<=1.000001,
               "Unordered slotwise survival")
        ensure(g["survival_min"]>=eq-1e-5,"Nonconvex survival")
        abs_closure=g["closure_max_abs"]*math.sqrt(64*2048)
        total=g["old_contrast_norm"]+g["differential_deposit_norm"]+g["differential_gate_norm"]
        ensure(g["distance"]<=total+abs_closure+2e-6,"Measured triangle bound")
        equal(g["distance"],g["relative_distance"]*g["mean_bank_norm"],"Distance denominator",2e-6)
        if isolated:
            fac=r["factorial"]
            ensure(isinstance(fac,dict) and 0<=fac["factorial_closure_max_abs"]<=2e-6,"Factorial closure")
            ensure(g["differential_deposit_norm"]<=2e-6,"Identical neutral proposal difference")
        else:
            ensure(r["factorial"] is None,"Unexpected crossed qualification score")
        if rule=="ordinary":
            equal([g["survival_min"],g["survival_mean"],g["survival_max"]],eq,"Ordinary decay",2e-6)
            equal(g["old_contrast_norm"],eq*g["initial_distance"],"Ordinary old contrast",2e-6)
            ensure(g["differential_gate_norm"]<=2e-6,"Ordinary gate difference")
            if isolated:
                err=abs(g["distance"]-eq*g["initial_distance"])
                ensure(err<=2e-6+abs_closure,"Replay with common deposits did not contract as specified")
                extrema["common_contraction_abs"].append(err)
        if rule.startswith("frozen_"):
            equal([g["survival_min"],g["survival_mean"],g["survival_max"]],[1,1,1],"Frozen survival",2e-6)
            equal(g["distance"],g["initial_distance"],"Frozen bank changed",2e-6)
            equal([g["differential_deposit_norm"],g["differential_gate_norm"],g["common_deposit_norm"]],0.,
                  "Frozen proposal effect",2e-6)
    reps=("retention_dev",) if isolated else REPS
    ncontexts=2 if isolated else 6
    ensure(seen=={(rep,i,d,c,w) for rep in reps for i in range(ncontexts) for d,c in CONDITIONS for w in WRITES},
           "Missing retention geometry")
    return {"rows":len(seen),"maxima":{k:max(v) for k,v in extrema.items()}}


def digest_json(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,
                                     ensure_ascii=False).encode()).hexdigest()


def selection(dev,panel,qual):
    sel=json_obj(dev/"phase_b_selection.json")
    for a,b in (("train","training_sha256"),("dev","selection_rows_sha256"),("language_train","language_sha256")):
        ensure(sel[b]==digest_json(panel[a]),"Development input receipt")
    by={r["trial_id"]:r for r in panel["dev"]}
    choices=("original","regularized","identity")
    scores=defaultdict(dict)
    for r in lines(dev/"phase_b_dev_predictions.jsonl"):
        i,name=r["trial_id"],r["model"]
        orig=by[i]
        ensure(name in choices and i not in scores[name] and orig["cue_id"]==r["cue_id"],"Dev row")
        z=np.array(r["scores"])
        candidates=orig["candidates"]
        ensure(r["candidate_winner"]==candidates[int(z.argmax())],"Dev head ordering")
        equal(z[candidates.index(r["cue_id"])],r["true_logit"],"Dev target logit")
        v=r["logsumexp"]-r["true_logit"]
        equal(r["own_ce"],v,"Dev loss")
        scores[name][i]=v
    ensure(set(scores)==set(choices) and all(set(scores[name])==set(by) for name in choices),"Coverage of dev alternatives")
    ce={name:np.mean(list(scores[name].values())).item() for name in choices}
    for name in choices:
        equal(sel["dev_full_vocab_ce"][name],ce[name],"Selection mean cross entropy")
    best=min(choices,key=ce.get)
    ensure(sel["tie_order"]==list(choices) and sel["selected"]==best and
           sel["selected_sha256"]==sel["trained_sha256"].get(best),"Candidate choice / digest")
    updates=lines(dev/"phase_b_updates.jsonl")
    ensure([r["step"] for r in updates]==[1,2,3,4],"Training update count")
    for name,pin in sel["trained_sha256"].items():
        ensure(updates[-1]["variants"][name]["digest_after"]==pin,"Final public parameter digest")
    sz=hashlib.sha256((dev/"phase_b_selection.json").read_bytes()).hexdigest()
    ensure(qual["selected_receipt_sha256"]==sz,"Selection commitment was not passed to qualification")
    return best,{"name":best,"selection_receipt_sha256":sz,"native_dev_ce":ce}


def context_matrix(tensor,scope):
    a=group_context(tensor,scope)
    labels=("c","v","M","ce","nll","target_logit","binding")
    base=np.stack((a[:,:,0],a[:,:,1],a[:,:,2],a[:,:,4],a[:,:,5],a[:,:,6],a[:,:,6]-a[:,:,7]),axis=-1)
    z=np.concatenate((base,base[:,:1]-base[:,1:]),axis=1)
    names=[f"{arm}/{s}" for arm in (*ARMS,"own-swapped","own-zero","own-reset") for s in labels]
    return names,z.reshape(len(a),-1)


def bootstrap_arrays():
    rng=np.random.default_rng(SEED)
    ix=rng.integers(6,size=(DRAWS,6))
    # Independent second stratum for pooled summaries. Per-rep draws restart at the registered seed.
    ix2=rng.integers(6,size=(DRAWS,6))
    def weights(indices):
        return np.eye(6)[indices].mean(1)
    w=weights(ix)
    return w,np.concatenate((w,weights(ix2)),axis=1)/2


def all_native_stats(cells,summary):
    w,pw=bootstrap_arrays()
    group={}
    for k,t in cells.items():
        for f in ("all","0","1"):
            scope="all" if f=="all" else "fact"+f
            names,x=context_matrix(t,f)
            key="/".join(map(str,(*k,scope)))
            group[key]=(names,x)
    ensure(set(summary["cells"])==set(group),"Published native cell coverage")
    # Cache unique bootstrap multiplicities once. Threads are unnecessary; twelve columns suffice.
    cache={}
    def verify_one(observed,names,x,weights):
        if len(x) not in cache:
            cache[len(x)]=np.unique(weights,axis=0,return_inverse=True)
        uniq,index=cache[len(x)]
        check_fields=set(observed)==set(names)
        ensure(check_fields,"Native metric coverage")
        generated=(uniq@x)[index]
        qi=np.percentile(generated,(2.5,97.5),axis=0)
        exact=np.column_stack((x.mean(0),qi.T))
        archived=np.array([[observed[n]["mean"],*observed[n]["ci95"]] for n in names])
        equal(archived,exact,"Native paired point/interval",2e-8)
    for k,(names,x) in group.items():
        verify_one(summary["cells"][k],names,x,w)
    for k,observed in summary["pooled"].items():
        ensure(k.endswith("/all"),"Unregistered pooled scope")
        names,a=group["A/"+k]
        _,b=group["B/"+k]
        verify_one(observed,names,np.concatenate((a,b)),pw)
    ensure(len(summary["pooled"])==len(CONDITIONS)*len(WRITES)*len(READS),"Pooled cell coverage")
    counts={}
    for k,t in cells.items():
        key="/".join(map(str,k))
        counts[key]={scope:{arm:[int(z) for z in subset[:,:,:,j,:2].sum((0,1,2))]
                            for j,arm in enumerate(ARMS)}
                     for scope,subset in (("all",t),("fact0",t[:,:,:1]),("fact1",t[:,:,1:]))}
    return dict(stratified_cells=len(group),pooled_cells=len(summary["pooled"]),metric_count=len(names),
                qualified_scope="32-way and full hits, respectively",counts=counts)


def check_gates(cells,summary,language,prereq):
    def pass_gain(x):return x[0]>=.1 and x[1]>0
    def g_key(rep,delay,condition,rule,reader):return cells[rep,delay,condition,rule,reader]
    def v(t,m=0,f="all"):
        return group_context(t,f)[:,0,m]
    votes={}
    details={}
    for rep in REPS:
        for n,c in ((0,"immediate"),(32,"unrelated"),(32,"competing")):
            yes,_=native_gate(g_key(rep,n,c,"gated","selected"))
            votes[f"{rep}/native/{n}/{c}"]=yes
        a=g_key(rep,0,"immediate","ordinary","original")
        b=g_key(rep,0,"immediate","ordinary","selected")
        gain=interval(v(b,1)-v(a,1))
        tag=rep+"/read_repair"
        votes[tag]=native_gate(b)[0] and pass_gain(gain) and summary["selected"]!="original"
        details[tag]={"full_gain":gain}
        g0=g_key(rep,0,"immediate","gated","original")
        for cond in ("unrelated","competing"):
            o=g_key(rep,32,cond,"ordinary","original")
            g=g_key(rep,32,cond,"gated","original")
            f=g_key(rep,32,cond,"frozen_before_second","original")
            diff=interval(v(g)-v(o))
            rel=interval((v(g)-v(g0))-(v(o)-v(a)))
            second=interval(v(g,f="1")-v(f,f="1"))
            first=interval(v(g,f="0"))
            tag=f"{rep}/retention/{cond}"
            votes[tag]=pass_gain(diff) and rel[1]>0 and pass_gain(second) and first[0]>=.25
            details[tag]={"gated_minus_ordinary":diff,"relative_retention":rel,
                          "second_fact_minus_frozen":second,"first_fact":first}
    for form in ("intact","reset"):
        tag="language/"+form
        votes[tag]=language[form][0]<=.25
        details[tag]={"excess_nats":language[form]}
    for k,ok in prereq.items():
        votes["integrity/"+k]=ok
    for tag,won in votes.items():
        got=summary["gates"][tag]
        ensure(got["status"]==("PASS" if won else "FAIL"),"Gate decision mismatch: "+tag)
        for name,raw in details.get(tag,{}).items():
            equal([got[name]["mean"],*got[name]["ci95"]],raw,"Gate endpoint "+tag+"/"+name)
    ensure(set(summary["gates"])==set(votes),"Unexpected gate inventory")
    decision="PASS" if all(votes.values()) else "HOLD"
    ensure(summary["decision"]==decision,"Overall decision")
    return dict(decision=decision,votes={k:bool(v) for k,v in votes.items()})


def context_controls(rows,manifest,summary):
    bins=defaultdict(list)
    unique=set()
    first={r:min(x["context_id"] for (rep,_),x in manifest.items() if rep==r) for r in REPS}
    for row in rows:
        foil=validate_meta(row,manifest)
        rep,d,c=row["replicate"],row["delay"],row["condition"]
        key=(rep,row["trial_id"],row["fact"],d,c)
        ensure(key not in unique,"Repeated ordinary-context measurement")
        unique.add(key)
        present=row["intact"] is not None
        ensure(present==(d==0 or row["context_id"]==first[rep]),"Intact-context coverage")
        for arm in ("intact","untouched_reset"):
            if row[arm] is not None:
                v=head(row[arm],row["candidates"],row["cue"],foil)
                bins[f"{rep}/{d}/{c}/{arm}"].append(v)
    ensure(len(unique)==12*2*len(CONDITIONS)*2,"Unexpected context-control rows")
    ensure(set(bins)==set(summary["ordinary_context"]),"Ordinary context groups")
    for k,values in bins.items():
        a=np.array(values)
        rec=summary["ordinary_context"][k]
        equal([rec["n"],rec["c"],rec["v"],rec["nll"]],
              [len(a),a[:,0].sum(),a[:,1].sum(),a[:,5].mean()],"Ordinary Qwen control")
    return dict(rows=len(unique),intact_lanes=sum(len(v) for k,v in bins.items() if k.endswith("/intact")))


def language_rows(rows,manifest,summary):
    mapping={(r["replicate"],r["trial_id"]):r for r in manifest["language_test"]}
    ensure(len(rows)==24 and len(mapping)==8,"Language trial count")
    data={}
    for row in rows:
        ident=(row["replicate"],row["trial_id"])
        src=mapping[ident]
        form=row["form"]
        ensure(row["target"]==src["tokens"][-1] and form in ("intact","reset","carried"),"Language target or form")
        expect_length=len(src["tokens"])-1-(0 if form=="intact" else src["split"])
        ensure(row["scored_tokens"]==expect_length,"Language context length")
        key=(form,ident)
        ensure(key not in data,"Repeated language record")
        data[key]={}
        for k in ("untouched","original","selected"):
            s=row["arms"][k]
            val=float(s["logsumexp"]-s["target_logit"])
            equal(val,s["nll"],"Language native NLL")
            ensure(val>=-1e-6 and isinstance(s["v"],int) and s["v"]>=0,"Language head data")
            data[key][k]=val,float(s["v"]==row["target"])
    out={}
    for form in ("intact","reset","carried"):
        # Match the preregistered ordering of the eight distinct text targets.
        ids=sorted(mapping,key=lambda k:k[1])
        outcomes={}
        for k in ("untouched","original","selected"):
            outcomes[k]=np.array([data[form,i][k] for i in ids])
            for j,m in enumerate(("nll","v")):
                ci=interval(outcomes[k][:,j])
                rec=summary["language"][form][k+"/"+m]
                equal([rec["mean"],*rec["ci95"]],ci,"Language endpoint")
        for k in ("untouched","original"):
            ci=interval(outcomes["selected"][:,0]-outcomes[k][:,0])
            rec=summary["language"][form]["selected-"+k+"/nll"]
            equal([rec["mean"],*rec["ci95"]],ci,"Paired language excess")
            if k=="untouched":out[form]=ci
    return out


def integrity(development,qualification,base,summary):
    data=json_obj(base/"manifest_sha256.json")
    for folder,kind in ((development,"development"),(qualification,"holdout")):
        ensure(hashlib.sha256((base/(kind+".json")).read_bytes()).hexdigest()==data[kind+".json"],"Manifest digest")
        proof=json_obj(folder/"execution.json")
        expect="qualification" if kind=="holdout" else "development"
        ensure(proof["phase"]==expect and proof["before"]==proof["after"] and
               not proof["after"]["grad_enabled"] and not proof["after"]["training_modules"] and
               not proof["after"]["trainable_parameter_tensors"],"Frozen evaluation receipt")
        stages={"closed_loop_qualification"} if kind=="holdout" else {"geometry","read_development","retention_isolation"}
        ensure(proof["manifest_sha256"]==data[kind+".json"] and set(proof["statuses"])==stages and
               all(v=="complete" for v in proof["statuses"].values()),
               "Incomplete phase or input mismatch")
        resource=json_obj(folder/"resource.json")
        ensure(resource["status"]=="complete" and resource["exit_code"]==0,"Supervisor status")
        ensure(0<resource["logical_cpus"]<=8 and 0<resource["peak_process_bytes"]<48*1024**3 and
               0<resource["campaign_bytes"]<1024**3 and 0<resource["wall_seconds"]<=1800.5,
               "Supervisor resource limit")
    a=json_obj(development/"phase_a.json")
    geo=lines(development/"geometry_predictions.jsonl")
    comparison=[r["v15_comparison"] for r in geo]
    ensure(len(geo)==64,"Geometry repetition count")
    yes=all(r["all_winners_equal"] and max(r["max_abs_scores"].values())<=1e-3 and
            r["max_abs_decomposition_scalar"]<=1e-6 for r in comparison)
    ensure(bool(a["replay"]["passes_tolerance"])==yes,"Geometry reproduction threshold")
    return dict(geometry=yes,selection=True,completeness=True)


def verify(development,qualification,base,summary_path):
    summary=json_obj(summary_path)
    ensure(summary["draws"]==DRAWS and summary["seed"]==SEED,"Bootstrap specification")
    prereq=integrity(development,qualification,base,summary)
    dev=json_obj(base/"development.json")
    hold=json_obj(base/"holdout.json")
    seen={(r["replicate"],r["trial_id"]):r for rows in hold["replications"].values() for r in rows}
    chosen,sel=selection(development,dev,json_obj(qualification/"execution.json"))
    ensure(summary["selected"]==chosen,"Selected label")
    predictions=lines(qualification/"qualification_predictions.jsonl")
    ensure(summary["native_rows"]==len(predictions),"Reported native row count")
    cells=native_rows(predictions,seen,chosen)
    lang=language_rows(lines(qualification/"language_predictions.jsonl"),hold,summary)
    return dict(selection=sel,
                paired_native=all_native_stats(cells,summary),
                qualification_context=context_controls(lines(qualification/"context_controls.jsonl"),seen,summary),
                language_excess_intervals=lang,
                isolated_retention=retention_rows(lines(development/"retention_geometry.jsonl"),True),
                closed_loop_retention=retention_rows(lines(qualification/"qualification_geometry.jsonl"),False),
                decisions=check_gates(cells,summary,lang,prereq),
                limits="Full vocabulary argmax and partition are stored scalars. Candidate scores, margins and conditional NLL replay directly. Full tensors and private candidate weights require local replay.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--development",type=Path,required=True)
    ap.add_argument("--qualification",type=Path,required=True)
    ap.add_argument("--package",type=Path,required=True)
    ap.add_argument("--summary",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    report=verify(args.development,args.qualification,args.package,args.summary)
    with args.out.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
