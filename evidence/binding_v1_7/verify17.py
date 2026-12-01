"""Recount the historical crossed binding audit with NumPy. No model, probe fitting, or learned weights."""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np


FOUR_DRAWS=np.array(list(product(range(4),repeat=4)))
PERM_SEED=170309
FORMS=("A","C","change1","change2","reverse")
ARMS=("own","swapped","zero","cross_context")


def need(ok, msg):
    if not ok:raise ValueError(msg)


def equal(a,b,msg):
    need(np.allclose(a,b,rtol=1e-8,atol=1e-10),msg)


def packed(x):
    x=np.asarray(x,dtype=float)
    need(x.shape==(4,) and np.isfinite(x).all(),"Four context clusters required")
    lows=np.percentile(x[FOUR_DRAWS].mean(1),[2.5,97.5])
    return dict(mean=float(x.mean()),ci95=lows.tolist(),contexts=x.tolist())


def pref(m):
    return (m>0).astype(float)+.5*(m==0)


def crosses(z,ys):
    # z[context, A/C, query, candidate]. Positive target is a at A/q1 and C/q2.
    n=len(ys)
    i=np.arange(n)
    a,b=ys[:,0],ys[:,1]
    m=np.stack([np.stack([z[i,t,q,a]-z[i,t,q,b] for q in (0,1)],1) for t in (0,1)],1)
    signs=np.array([[1.,-1.],[-1.,1.]])
    true=np.stack([ys[:,:2],ys[:,[1,0]]],axis=1)
    binding=(m*signs).mean((1,2))
    return dict(D=binding,two=pref(m*signs).mean((1,2)),top32=(z.argmax(-1)==true).mean((1,2)))


def panel_scores(rows):
    need(len(rows)==40,"40 measured query positions per replication")
    m={(r["context_id"],r["form"],r["query_index"]):r for r in rows}
    contexts=sorted({r["context_id"] for r in rows})
    need(len(contexts)==4 and len(m)==40 and set(m)==set(product(contexts,FORMS,(0,1))),"Crossed coverage")
    ids=rows[0]["candidates"]
    vals=np.asarray([[ids.index(v) for v in m[c,"A",0]["values"]] for c in contexts])
    need(len(ids)==len(set(ids))==32 and all(len(set(y))==4 for y in vals),"Frozen cue dictionary")
    for r in rows:
        a,b,c,d=r["values"]
        labels={"A":[a,b],"C":[b,a],"reverse":[a,b],"change1":[c,b],"change2":[a,d]}
        need(r["answers"]==labels[r["form"]] and r["candidates"]==ids,"Crossed or one-value control mislabeled")
        need(r["values"]==m[r["context_id"],"A",0]["values"],"Inconsistent context cue identities")
    names=sorted(rows[0]["scores"])
    expected={f"s{i}.{f}" for i in range(1,6) for f in ("input","address","sparse","value","deposit","commit",
                                                           "mixture","projected","residual")}
    expected.update(("query_only","order_only","bag","orthogonal","random_tied","random_untied","native"))
    need(set(names)==expected and all(sorted(r["scores"])==names for r in rows),"Stage coverage")
    rng=np.random.default_rng(PERM_SEED)
    perms=np.array([rng.permutation(32) for _ in range(256)])
    report={}
    for name in names:
        def tensor(forms,arm):
            z=np.array([[[m[c,form,q]["scores"][name][arm] for q in (0,1)] for form in forms] for c in contexts])
            need(z.shape==(4,len(forms),2,32) and np.isfinite(z).all(),"Candidate score dimensions")
            return z
        rec={};raw={}
        for arm in ARMS:
            z=tensor(("A","C"),arm)
            raw[arm]=crosses(z,vals)
            rec[arm]={k:packed(v) for k,v in raw[arm].items()}
        for arm in ("swapped","zero","cross_context"):
            rec["own-"+arm]={k:packed(v-raw[arm][k]) for k,v in raw["own"].items()}
        z=tensor(("A","C"),"own")
        sv=tensor(("A","C"),"swapped")
        # A reciprocal score exchange at fixed question follows from the archived paired-bank design.
        if name!="order_only":equal(z[:,::-1],sv,"Failed archival A/C score reciprocity: "+name)
        null=np.stack([crosses(z[:,:,:,perm],vals)["D"] for perm in perms])
        empirical=float(raw["own"]["D"].mean())
        rec["permuted_D"]=dict(draws=len(perms),mean=float(null.mean()),central95=np.percentile(null.mean(1),[2.5,97.5]).tolist(),
                               ge=int((null.mean(1)>=empirical).sum()))
        # One value changes, the other remains fixed. The same signed new-minus-old preference
        # is measured at both queries. Conditional break counts explicitly retain their denominator.
        edits={}
        for q,form in ((0,"change1"),(1,"change2")):
            zz=tensor(("A",form),"own")
            old,new=vals[:,q],vals[:,q+2]
            i=np.arange(4)
            change=zz[:,1]-zz[:,0]
            total=change[i,q,new]-change[i,q,old]
            collateral=change[i,1-q,new]-change[i,1-q,old]
            correct=zz[:,0,1-q,:].argmax(-1)==vals[:,1-q]
            lost=correct&(zz[:,1,1-q,:].argmax(-1)!=vals[:,1-q])
            edits[form]=dict(target_preference_change=packed(total),collateral_preference_change=packed(collateral),
                             target_minus_collateral=packed(total-collateral),
                             fixed_fact_correct_before=int(correct.sum()),fixed_fact_broken=int(lost.sum()))
        rec["edit"]=edits
        rv=tensor(("A","reverse"),"own")
        stable=(rv[:,0].argmax(-1)==rv[:,1].argmax(-1)).mean(1)
        rec["reverse_order_top1_stable"]=packed(stable)
        r=rec["own"];gain=rec["own-swapped"]["two"]
        rec["passes_diagnostic"]=bool(r["D"]["ci95"][0]>0 and r["two"]["mean"]>=.65 and
                                      gain["mean"]>=.10 and gain["ci95"][0]>0)
        if name=="native":
            for arm in ARMS:
                full=[];loss=[]
                for c in contexts:
                    hits=[];nll=[]
                    for form,q in product(("A","C"),(0,1)):
                        r=m[c,form,q];s=r["native"][arm]
                        equal(r["scores"]["native"][arm],s["scores"],"Native score receipt")
                        need(isinstance(s["vocab_winner"],int) and s["vocab_winner"]>=0 and
                             s["logsumexp"]+1e-5>=np.logaddexp.reduce(s["scores"]),"Native unrestricted receipt")
                        target=r["answers"][q]
                        hits.append(s["vocab_winner"]==target)
                        nll.append(s["logsumexp"]-s["scores"][ids.index(target)])
                    full.append(np.mean(hits));loss.append(np.mean(nll))
                rec[arm]["unrestricted"]=packed(full)
                rec[arm]["full_nll"]=packed(loss)
        report[name]=rec
    return report


def analyze(raw):
    reps={s:panel_scores([r for r in raw if r["split"]==s]) for s in ("A","B")}
    return dict(replicates=reps,context_resamples=len(FOUR_DRAWS),label_permutations=256,
                replicated_diagnostic={n:all(reps[s][n]["passes_diagnostic"] for s in ("A","B")) for n in reps["A"]})


def geometry_receipt(rows,raw):
    observed=[r for r in rows if "site" in r]
    need(len(observed)==3*4*5*5 and len({(r["split"],r["context_id"],r["form"],r["site"]) for r in observed})==len(observed),
         "Frozen stage geometry coverage")
    max_write=max(r["write_recurrence_max"] for r in observed)
    max_mix=max(r["read_mixture_max"] for r in observed)
    need(max_write<=2e-6 and max_mix<=2e-6,"Frozen path closure")
    for r in rows:
        if "write" not in r:continue
        for arm in ("write","read"):
            rec=r[arm];gram=np.asarray(rec["gram"])
            equal(gram,gram.T,"Gram symmetry");equal(gram.diagonal(),[1.,1.],"Unit addresses")
            spec=np.linalg.eigvalsh(gram)
            need(min(spec)>=-1e-10,"Indefinite key Gram")
            p=spec[spec>1e-14]/spec.sum()
            equal(np.exp(-np.dot(p,np.log(p))),rec["effective_rank"],"Entropy effective rank")
            equal(gram[0,1],rec["coherence"],"Recorded coherence")
    count=0
    for s in ("A","B"):
        gram_row=next(r for r in rows if r["split"]==s and r.get("control")=="candidate_lexical_gram")
        gram=np.asarray(gram_row["gram"]);ids=gram_row["candidates"]
        need(gram.shape==(32,32),"Lexical Gram")
        equal(np.diag(gram),np.ones(32),"Lexical unit directions")
        cb={(r["context_id"],r["control"]):r for r in rows if r["split"]==s and "read_to_other_write" in r}
        g=[r for r in raw if r["split"]==s]
        by={(r["context_id"],r["form"],r["query_index"]):r for r in g}
        for r in g:
            cid=r["context_id"];q=r["query_index"];form=r["form"]
            for arm in r["native"]:
                for mode in ("orthogonal","random_tied","random_untied","bag"):
                    rule=cb[cid,"orthogonal" if mode=="bag" else mode]
                    src=by[rule["other_context_id"],form,q] if arm=="cross_context" else (
                        by[cid,"C" if form in ("A","reverse") else "A",q] if arm=="swapped" else r)
                    keys=rule["read_to_other_write" if arm=="cross_context" else "read_write_gram"]
                    values=gram[[ids.index(v) for v in src["answers"]]]
                    pred=values.mean(0) if mode=="bag" else np.asarray(keys)[q]@values
                    if arm=="zero":pred=np.zeros(32)
                    equal(pred,r["scores"][mode][arm],"Analytic association control")
                    count+=1
    return dict(five_site_geometry_records=len(observed),analytic_arm_score_vectors=count,
                maximum_write_closure=max_write,maximum_query_mixture_closure=max_mix)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_counts(raw,doc):
    """Scalar recount supplies an independent implementation of D and of the stage decision."""
    from collections import Counter
    from itertools import combinations_with_replacement
    import math
    contexts=sorted({r["context_id"] for r in raw})
    # Enumerate each unique bootstrap weighting and its exact multinomial multiplicity.
    choices=list(combinations_with_replacement(range(4),4))
    weights=np.array([np.bincount(choice,minlength=4)/4 for choice in choices])
    repeats=np.array([math.factorial(4)//math.prod(math.factorial(n) for n in Counter(c).values()) for c in choices])
    def stats(values):
        v=np.asarray(values)
        ci=np.percentile(np.repeat(weights@v,repeats),[2.5,97.5])
        return [float(v.mean()),*ci.tolist()]
    ix={(r["split"],r["context_id"],r["form"],r["query_index"]):r for r in raw}
    count=0;votes={}
    for split in ("A","B"):
        for name,published in doc["replicates"][split].items():
            fields={}
            for arm in ARMS:
                by=[]
                for c in contexts:
                    vals=[]
                    for form in ("A","C"):
                        for q in (0,1):
                            r=ix[split,c,form,q];scores=r["scores"][name][arm]
                            target=r["answers"][q];other=r["answers"][1-q]
                            ids=r["candidates"]
                            gap=scores[ids.index(target)]-scores[ids.index(other)]
                            vals.append((gap,.5 if gap==0 else float(gap>0),float(ids[scores.index(max(scores))]==target)))
                    by.append(np.mean(vals,axis=0))
                fields[arm]=np.array(by)
            for arm in ARMS:
                targets=(arm,) if arm=="own" else (arm,"own-"+arm)
                for target in targets:
                    a=fields[arm] if arm==target else fields["own"]-fields[arm]
                    for j,out in enumerate(("D","two","top32")):
                        record=published[target][out]
                        equal(stats(a[:,j]),[record["mean"],*record["ci95"]],"Independent crossed recount")
                        count+=1
            ci=stats(fields["own"][:,0])
            gain=stats(fields["own"][:,1]-fields["swapped"][:,1])
            vote=bool(ci[1]>0 and fields["own"][:,1].mean()>=.65 and gain[0]>=.10 and gain[1]>0)
            need(vote==published["passes_diagnostic"],"Independent stage decision")
            votes.setdefault(name,[]).append(vote)
    for name,pair in votes.items():
        need(all(pair)==doc["replicated_diagnostic"][name],"Independent replicated gate")
    return count


def verify(folder,package=None):
    def lines(n):return [json.loads(x) for x in (folder/n).read_bytes().splitlines()]
    raw=lines("audit_predictions.jsonl");geo=lines("audit_geometry.jsonl")
    doc=json.loads((folder/"audit_results.json").read_bytes())
    rec=analyze(raw)
    # Numbers are JSON round-trippable finite Python floats. Compare via tight tolerances
    # to permit minor NumPy/BLAS reduction differences on another operating system.
    def compare(a,b):
        if isinstance(a,dict):
            need(set(a)==set(b),"Summary fields");[compare(a[k],b[k]) for k in a]
        elif isinstance(a,(int,float,list)):equal(a,b,"Published summary")
        else:need(a==b,"Published text")
    for k,v in rec.items():compare(v,doc[k])
    geometry=geometry_receipt(geo,raw)
    reference=json.loads((folder/"audit_calibration.json").read_bytes())
    need(reference["training_lanes"]==40 and reference["training_contexts"]==4 and reference["ridge"]==.1,
         "Frozen probe reference receipt")
    if package is not None:
        pins=json.loads((package/"panel_sha256.json").read_bytes())
        need(reference["training_panel_sha256"]==pins["train.json"]==file_sha(package/"train.json"),
             "Frozen training byte hash")
        for split in ("A","B"):
            fn="qualification_"+split+".json"
            need(doc["final_panel_sha256"][split]==pins[fn]==file_sha(package/fn),"Frozen final panel hash")
            panel=json.loads((package/fn).read_bytes())
            cases={c["context_id"]:c for c in panel["contexts"]}
            for r in (x for x in raw if x["split"]==split):
                c=cases[r["context_id"]]
                need(c["values"]==r["values"] and c["form"][r["form"]]["answers"]==r["answers"] and
                     panel["candidates"]==r["candidates"],"Row identity against frozen panel")
    return dict(raw_rows=len(raw),replications=2,diagnostics=len(rec["replicated_diagnostic"]),
                independently_recounted_point_and_interval_sets=independent_counts(raw,doc),**geometry,
                inputs_sha256={n:file_sha(folder/n) for n in ("audit_predictions.jsonl","audit_geometry.jsonl",
                               "audit_calibration.json","audit_results.json","audit_progress.jsonl")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    result=verify(args.archive,Path(__file__).resolve().parent)
    with args.out.open("x",encoding="utf8",newline="\n") as out:
        json.dump(result,out,indent=2,allow_nan=False);out.write("\n")
