"""Reconstruct signed development losses, SPSA steps, coefficient digests and stage licensing from public rows."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


NAMES=("historical","novelty","plain","delta","projection_only","writer_only","combined")
LEARN=("projection_only","writer_only","combined")
TIERS=("single","crossed","delays")


def check(ok,msg):
    if not ok: raise ValueError(msg)


def close(a,b,tol=2.e-9):
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol*(1+max(abs(a),abs(b))),f"{a} != {b}")


def load(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s) for s in p.read_bytes().splitlines()]
def objhash(v):
    data=json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def phash(k,t):
    return hashlib.sha256(k.encode("ascii")+b"\0"+t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def goals(tier):
    ends=["0/immediate"]
    if tier=="delays": ends+= [f"{d}/{e}" for d in (2,8,32) for e in ("unrelated","competing")]
    return ends


def keymap(d,tier,ctxids):
    ans={}
    forms=("single","single_donor") if tier=="single" else ("A","C")
    facts=range(1 if tier=="single" else 2)
    for c in d["contexts"]:
        i=c["context_id"]
        if i not in ctxids:continue
        for a in (0,1):
            for f in facts:
                ans[i,a,f]=(c["form"][forms[a]]["answers"][f],c["form"][forms[1-a]]["answers"][f])
    return ans


def collect(rows,panel,tier,ctxids):
    classes=panel["candidates"]
    mapping=keymap(panel,tier,ctxids)
    scored={(r["context_id"],r["assignment"],r["fact"],r["endpoint"]):r for r in rows}
    targetkeys={(*base,ep) for base in mapping for ep in goals(tier)}
    check(len(rows)==len(scored) and set(scored)==targetkeys,"Trial/endpoint membership")
    output=defaultdict(list)
    for key,r in scored.items():
        i,a,f,ep=key
        foil=scored[i,1-a,f,ep]
        y,o=mapping[i,a,f]
        check(y==r["target"] and o==r["other"] and o==foil["target"] and y==foil["other"],"Wrong target/foil")
        z=r["scores"]
        check(len(z)==32 and all(math.isfinite(v) for v in z) and
              classes[max(range(32),key=z.__getitem__)]==r["candidate_winner"]
              and r["true"]==z[classes.index(y)] and r["foil"]==z[classes.index(o)]
              and r["partition"]>=max(z)-1e-4 and (r["winner"] not in classes or r["winner"]==r["candidate_winner"]),
              "Invalid compact native score")
        a0=z[classes.index(y)]-z[classes.index(o)]
        a1=foil["scores"][classes.index(y)]-foil["scores"][classes.index(o)]
        cc=a0-a1
        output[ep].append(dict(ce=r["partition"]-r["true"],hinge=max(0.,1.-cc),margin=.5*cc,
                               candidate=float(y==r["candidate_winner"]),full=float(y==r["winner"]),
                               swapped_candidate=float(y==foil["candidate_winner"]),swapped_full=float(y==foil["winner"])))
    def avg(group):return {k:math.fsum(x[k] for x in group)/len(group) for k in group[0]}
    return avg([x for group in output.values() for x in group]),{e:avg(group) for e,group in output.items()}


def verify(root,folder,language=None,private=None):
    root,folder=Path(root),Path(folder)
    sel=load(folder/"selection.json"); train=load(root/"train.json"); dev=load(root/"dev.json")
    tr=lines(folder/"bridge_train.jsonl");score=lines(folder/"bridge_dev.jsonl")
    upd=lines(folder/"bridge_updates.jsonl");geo=lines(folder/"bridge_geometry.jsonl")
    check(sel["training_sha256"]==objhash(train) and sel["dev_sha256"]==objhash(dev),"Development split digest")
    if language is not None: check(objhash(language)==sel["language_sha256"],"Language training digest")
    check(sel["seed"]==170713 and sel["tie_order"]==list(NAMES) and sel["trained_tiers"]==list(TIERS[:len(sel["trained_tiers"])]),
          "Selection protocol")
    check(train["split"]=="train" and dev["split"]=="dev" and not set(train["candidates"])&set(dev["candidates"])
          and not {k for c in train["contexts"] for k in c["key_names"]}&{k for c in dev["contexts"] for k in c["key_names"]},
          "Training/selection leak")
    tb=defaultdict(list);db=defaultdict(list)
    for row in tr:tb[row["tier"],row["step"],row["config"]].append(row)
    for row in score:db[row["tier"],row["config"]].append(row)
    rng=torch.Generator().manual_seed(170713)
    zeros=torch.zeros(16,dtype=torch.float32)
    coeff={n:zeros.clone() for n in NAMES}
    m={n:zeros.clone() for n in LEARN};v={n:zeros.clone() for n in LEARN}
    total=Counter(); done={}
    shots=0; loss_groups=0
    for u in upd:
        tier,s=u["tier"],u["step"]
        total[tier]+=1
        check(tier in TIERS and s==total[tier] and s in (1,2),"Step coverage")
        contexts=[r["context_id"] for r in train["contexts"]][2*s-2:2*s]
        check(u["contexts"]==contexts and set(u["objectives"])=={n+suffix for n in LEARN for suffix in ("+","-")},
              "Matched update coverage")
        delta=(torch.randint(2,(16,),generator=rng)*2-1).float()
        check(delta.tolist()==u["perturbation"],"SPSA direction from seed")
        shots+=1
        if language is not None:check(u["language_trial"]==language[(2*TIERS.index(tier)+s-1)%len(language)]["trial_id"],"Prompt order")
        for n in LEARN:
            observed={}
            for suffix,sign in (("+",1),("-",-1)):
                label=n+suffix
                obs=u["objectives"][label]
                metrics,_=collect(tb.pop((tier,s,label)),train,tier,set(contexts))
                for k,measure in metrics.items():close(measure,obs[k])
                theta=coeff[n]+sign*.125*delta
                penalty=float(theta.square().sum())
                close(penalty,obs["parameter_norm_squared"],2e-7)
                check(-1e-9<=obs["language_kl"] and 0.<=obs["coherence_penalty"]<=1.00001,"Invalid auxiliary loss")
                loss=metrics["ce"]+.25*metrics["hinge"]+.5*obs["language_kl"]+.02*obs["coherence_penalty"]+.005*penalty
                close(loss,obs["loss"])
                observed[sign]=obs["loss"]
                loss_groups+=1
            grad=delta*(observed[1]-observed[-1])/(2*.125)
            m[n]=.9*m[n]+.1*grad
            v[n]=.999*v[n]+.001*grad.square()
            est=coeff[n]-.15*(m[n]/(1.-.9**shots))/((v[n]/(1.-.999**shots)).sqrt()+1e-6)
            coeff[n]=est*min(1.,2./max(1.e-9,float(est.norm())))
            check(phash(n,coeff[n])==u["post_sha256"][n],"Post-update canonical coefficient hash "+n)
        if s==2:done[tier]={n:t.clone() for n,t in coeff.items()}
    check(not tb,"Unmatched completed training rows")
    intact_rates={}
    for tier in ("single","crossed"):
        sr=sel["intact_development_controls"][tier]
        mapping=keymap(dev,tier,{c["context_id"] for c in dev["contexts"]})
        check(len(sr)==len(mapping) and {(r["context_id"],r["assignment"],r["fact"]) for r in sr}==set(mapping),
              "Intact competence coverage")
        for r in sr:check(r["target"]==mapping[r["context_id"],r["assignment"],r["fact"]][0],"Intact target")
        rate=sum(x["target"]==x["winner"] for x in sr)/len(sr)
        check((rate>=.8)==sel["intact_development_qualified"][tier],"Intact gate")
        intact_rates[tier]=rate
    summary={}
    for t in sel["trained_tiers"]:
        gate=sel["gates"][t]
        values={};eps={}
        for n in NAMES:
            met,endpoints=collect(db.pop((t,n)),dev,t,{c["context_id"] for c in dev["contexts"]})
            for k,z in met.items():close(gate["metrics"][n][k],z)
            values[n]=met
            eps[n]=endpoints
        winner=min(NAMES,key=lambda n:values[n]["ce"])
        chosen=eps[winner]
        intact=intact_rates["single" if t=="single" else "crossed"]
        restricted=all(x["candidate"]>=.5 and x["margin"]>0 for x in chosen.values())
        full=all(x["full"]>=.25 for x in chosen.values())
        passed=restricted and (full or intact<.8)
        check(gate["selected"]==winner and gate["status"]==("PASS" if passed else "FAIL") and gate["restricted"]==restricted
              and gate["unrestricted"]==(full and intact>=.8) and gate["intact_competent"]==(intact>=.8),"Progression discrepancy")
        ep_totals={k:{"correct":v["candidate"],"donor":v["swapped_candidate"],"unrestricted":v["full"],
                      "donor_unrestricted":v["swapped_full"],"margin":v["margin"]} for k,v in chosen.items()}
        summary[t]=dict(selected=winner,status=gate["status"],selected_endpoints=ep_totals,metrics=values)
    check(not db,"Unmatched dev records")
    last=sel["trained_tiers"][-1]
    check(last==sel["tier"] and summary[last]["selected"]==sel["selected"] and
          set(done[last])==set(NAMES),"Final selection not licensed")
    for n,row in done[last].items():check(phash(n,row)==sel["candidate_sha256"][n],"Final config digest "+n)
    check(sel["selected_sha256"]==sel["candidate_sha256"][sel["selected"]],"Winner digest")
    if private is not None:
        for n in LEARN:
            state=torch.load(Path(private)/(n+".pt"),weights_only=True,map_location="cpu")
            check(torch.equal(state["theta"],done[last][n]),"Local parameters differ "+n)
    for ti in TIERS[len(sel["trained_tiers"]):]:check(sel["gates"][ti]["status"]=="BLOCKED","Unscored tier disposition")
    check(len(geo)==35*len(sel["trained_tiers"]),"Missing development geometry")
    gsummary={}
    for r in geo:
        g=np.asarray(r["key_gram"]); gd=np.asarray(r["dense_key_gram"])
        check(g.shape==gd.shape==(4,4) and np.isfinite(g).all() and np.isfinite(gd).all() and
              np.allclose(g,g.T,atol=3e-7) and np.allclose(np.diag(g),1,atol=3e-6),"Invalid address Gram")
        eig=np.linalg.eigvalsh(g)
        check(eig.min()>=-1e-6,"Invalid address Gram spectrum")
        p=eig.clip(min=0)/eig.clip(min=0).sum()
        pos=p[p>0]
        rank=float(np.exp(-np.sum(pos*np.log(pos))))
        close(rank,r["effective_rank"],2e-7);close(float(np.triu(g,1).max()),r["maximum_coherence"])
        check(0<r["mean_support"]<=64 and len(r["post_cap_max"])==4 and
              max(r["post_cap_max"])<=1+3.e-6,"Invalid support or row bound")
        gsummary[r["tier"],r["model"],r["site"]]=dict(effective_rank=rank,maximum_coherence=r["maximum_coherence"],
                                                    support=r["mean_support"])
    check(len(gsummary)==len(geo),"Duplicate geometry site")
    delta_report={}
    for n in ("delta","writer_only","combined"):
        rows=[r for r in geo if r["tier"]==last and r["model"]==n]
        for r in rows:
            for t in r["directional_beta"]:close(t,.1,1e-6)
            for eb,ea,defect in zip(r["error_before"],r["error_after"],r["contraction_defect"],strict=True):
                check(abs(ea-.9*eb)<=defect+4e-7,"Delta error norm violates contraction receipt")
        delta_report[n]={k:max(abs(float(x)) for r in rows for x in r[k]) for k in ("cap_delta","contraction_defect","post_cap_max")}
    res_file=folder/"resource.json"
    resource=load(res_file) if res_file.is_file() else {}
    if resource:
        check(resource["status"]=="complete" and resource["exit_code"]==0 and resource["logical_cpus"]<=8
              and resource["wall_seconds"]<1500 and resource["peak_bytes"]<48*1024**3,"Development worker receipt")
    return dict(selection=sel["selected"],tier=last,receipt_sha256=hashlib.sha256((folder/"selection.json").read_bytes()).hexdigest(),
                selected_config_sha256=sel["selected_sha256"],trained_tiers=sel["trained_tiers"],gates={k:v["status"] for k,v in sel["gates"].items()},
                training_records=len(tr),dev_records=len(score),updates=len(upd),objectives_checked=loss_groups,geometry_rows=len(geo),
                intact_development_rates=intact_rates,selection_panel=summary,private_tensors_checked=private is not None,
                first_write_development_geometry={n:gsummary[last,n,1] for n in NAMES},delta_checks=delta_report,
                training_selection_seconds=sel["seconds"],worker_resources=resource,
                limitations=["Language KL and within-update training coherence enter the arithmetic replay from compact scalar receipts.",
                             "Full log partitions and unrestricted winners are model receipts; native candidate logits are available directly."])


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,default=here)
    p.add_argument("--development",type=Path)
    p.add_argument("--private",type=Path)
    a=p.parse_args()
    language=load(a.package.parent/"qualification_v1_2"/"panels.json")["language"][:4]
    print(json.dumps(verify(a.package,a.development or a.package/"development",language,a.private),
                     indent=2,allow_nan=False))
