"""Independent CPU recount of native optimizer receipts, warm starts and development ranking."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
WIDTHS=(4,8,16,32)
ARMS=tuple(f"w{k}_{mode}" for k in WIDTHS for mode in ("plain","region"))
SEEDS=(201,202)
WEIGHTS=dict(ce=1.,individual=.8,joint=1.,donor=.4,teacher=.15,language=.5,retention=.2,intervention=.01,distillation=.5)
CONDITIONS=("1/0/immediate","2/0/immediate","2/8/competing","2/8/unrelated","2/32/unrelated","2/32/competing")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def near(a,b):
    require(math.isclose(a,b,abs_tol=2e-5,rel_tol=4e-6),f"Numerical disagreement: {a}, {b}")


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    with gzip.open(p,"rt",encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def target(g,a,q,n):
    key=g["questions"][q][1]
    matches=[g["facts"][str(a)][p][-1] for p in g["order"] if p<n and g["facts"][str(a)][p][1]==key]
    require(len(matches)==1,"Ambiguous question-to-fact assignment")
    return matches[0]


def load_regions(folder, train, protocol):
    checks = {(r["seed"],r["group"],r["assignment"],r["query"],r["width"]):r
              for r in protocol["cached_teacher_checks"]}
    require(len(checks)==len(protocol["cached_teacher_checks"]),"Duplicate cached teacher checks")
    covered = {}
    with (folder/"cone_regions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            r=json.loads(line)
            s,g,a,q,k=(r[name] for name in ("seed","group","assignment","query","width"))
            key=(s,g,a,q,k)
            require(r["split"]=="train" and r["target"]==target(train[g],a,q,2), "Region source or label")
            require(key not in covered and key in checks and s in SEEDS and k in WIDTHS,"Unexpected region")
            require(r["kappa"]==1. and r["radius"]==4. and r["box"]==8. and r["trust_min"]==.05,
                    "Region constraints changed")
            covered[key]=r
    require(set(checks)==set(covered),"Missing train-region coverage")
    for key,r in covered.items():
        c=np.asarray(r["coeff"],dtype=float)
        src=checks[key]
        dose=np.linalg.norm(np.asarray(r["displacement_factor"])@c)
        capped=c*min(1.,4./max(dose,1e-20))
        weakest,alignment=auxiliary_check(r,capped)
        near(weakest,src["cut_margin"])
        near(alignment,src["trust"])
        near(dose,src["relative_dose"])
        penalty=max(0.,1.-weakest)+max(0.,.05-alignment)
        accepted=(np.isfinite(penalty) and penalty<=.001 and src["witness_native_margin"]>=.999
                  and np.abs(c).max()<=8.00001 and src["relative_dose"]<=4.00001
                  and np.allclose(capped,c,rtol=1e-5,atol=1e-5))
        require(bool(accepted)==src["accepted"],"Train-region acceptance differs")
    valid={key:r for key,r in covered.items() if checks[key]["accepted"]}
    for s in SEEDS:
        for k in WIDTHS:
            require(sum(i[0]==s and i[-1]==k for i in valid)==protocol["teacher_counts"][f"{s}.{k}"],
                    "Certified teacher total differs")
    return valid


def auxiliary_check(r, c):
    c=np.asarray(c,dtype=float)
    require(c.shape==(r["width"],) and np.max(np.abs(c))<=8.00001,"Out-of-box effective coefficients")
    require(np.linalg.norm(np.asarray(r["displacement_factor"])@c)<=4.00002,"Uncapped displacement")
    denom=np.linalg.norm(np.asarray(r["residual_factor"])@np.r_[1.,c])
    margins=(np.asarray(r["intercepts"])+np.asarray(r["slopes"])@c)/max(denom,1e-12)
    return margins.min(),1+np.asarray(r["trust"])@c


def training(folder,train,protocol):
    counts=Counter(); decisions=0; schedules={}; aux=Counter(); max_ce_drift=0.
    valid=load_regions(folder,train,protocol)
    case_lists=defaultdict(list)
    for s,g,a,q,k in sorted(valid):
        case_lists[s,k].append((g,a,q))
    for step in rows(folder/"training.jsonl.gz"):
        require([m["model"] for m in step["models"]]==[f"w{step['width']}_{kind}.{step['seed']}" for kind in ("plain","region")],"Missing matched arm")
        for m in step["models"]:
            arm,seed=m["model"].split(".");t=m["step"]
            require(t==counts[m["model"]]+1 and seed==str(m["seed"]) and step["step"]==t,"Wrong step or seed")
            counts[m["model"]]+=1
            obs=m["observations"]; n=m["facts"]
            require(len(obs)==4*n,"Missing assignment or key in training")
            key=(int(seed),t)
            sig=(n,m["delay"],m["interference"],tuple((r["group"],r["assignment"],r["query"]) for r in obs))
            require(schedules.setdefault(key,sig)==sig,"Unmatched training examples across arms")
            margins=[];cross=defaultdict(dict);ce=[];donor=[]
            for r in obs:
                g,a,q=r["group"],r["assignment"],r["query"]
                y=target(train[g],a,q,n);f=target(train[g],1-a,q,n)
                require((y,f)==(r["target"],r["foil"]) and r["rival"]!=y,"Training target or rival identity")
                d=obs[r["donor_index"]]
                require((d["group"],d["assignment"],d["query"])==(g,1-a,q),"Wrong reciprocal donor")
                require((r["donor_target_logit"],r["donor_foil_logit"])==(d["foil_logit"],d["target_logit"]),
                        "Donor receipt differs from actual reciprocal forward")
                require((r["winner"]==y)==(r["rank"]==1),"Unrestricted rank disagrees with observed winner")
                margin=r["target_logit"]-r["rival_logit"]
                near(margin,r["full_margin"]); margins.append(margin);ce.append(r["native_ce"])
                require(q not in cross[g,a],"Duplicate key")
                cross[g,a][q]=margin
                gap=r["target_logit"]-r["foil_logit"]
                donor.append(max(0.,1-gap+r["donor_target_logit"]-r["donor_foil_logit"]))
                # CPU float32 logsumexp and log_softmax use different reductions.
                # v2.2 had a maximum observed discrepancy of 0.0001122 nats.
                require(abs(r["native_ce"]-(r["log_partition"]-r["target_logit"]))<=.0005,
                        "Native CE differs from the independent partition reconstruction")
                max_ce_drift=max(max_ce_drift,abs(r["native_ce"]-(r["log_partition"]-r["target_logit"])))
            require(all(sorted(v)==list(range(n)) for v in cross.values()) and len(cross)==4,"Incomplete assignment")
            joint=np.mean([max(0.,1-min(v.values())) for v in cross.values()]) if n==2 else 0.
            parts=m["terms"];near(parts["joint"],joint);near(parts["ce"],np.mean(ce))
            near(parts["individual"],np.maximum(0,1-np.asarray(margins)).mean());near(parts["donor"],np.mean(donor))
            require(set(parts)==set(WEIGHTS),"Objective terms differ")
            near(m["loss"],sum(parts[k]*v for k,v in WEIGHTS.items()))
            require(math.isfinite(m["grad_before_clip"]) and m["state_bytes"]==523280,"Gradient or carried bytes")
            s,k=int(seed),step["width"]
            require(arm in (f"w{k}_plain",f"w{k}_region"),"Mismatched width or mode")
            available=case_lists[s,k]
            n_aux=min(4,len(available))
            expected=[available[((t-1)*n_aux+j)%len(available)] for j in range(n_aux)]
            require([tuple(r["case"]) for r in m["auxiliary"]]==expected,"Unmatched auxiliary forwards or leakage")
            uptake=[]
            for r,ident in zip(m["auxiliary"],expected,strict=True):
                regs=valid[s,*ident,k]
                margin,trust=auxiliary_check(regs,r["coeff"])
                near(margin,r["weakest_cut_margin"])
                near(trust,r["trust"])
                uptake.append(max(0.,1-margin)+max(0.,.05-trust))
            active=arm.endswith("_region")
            near(parts["distillation"],float(np.mean(uptake)) if uptake and active else 0.)
            if active:
                aux[arm+"."+seed]+=n_aux
            decisions+=len(obs)
    return {"updates":sum(counts.values()),"by_model":dict(counts),"training_decisions":decisions,
            "teacher_case_uses_by_seed":dict(aux),"worst_logged_ce_vs_log_partition_minus_logit":max_ce_drift}


def interval(group_values):
    x=np.asarray(group_values,dtype=float)
    idx=np.random.Generator(np.random.PCG64(210901)).integers(0,len(x),size=(10000,len(x)))
    return np.quantile(x[idx].mean(axis=1),[.025,.975])


def audit(folder,panels):
    train={g["group"]:g for g in read(panels/"train.json")["groups"]}
    dev=read(panels/"dev.json")
    devgroups={g["group"]:g for g in dev["groups"]}
    groups=[g["group"] for g in dev["groups"][12:]]
    require(len(train)==40 and len(devgroups)==24 and len(groups)==12,"Split counts")
    select=read(folder/"selection.json")
    if (folder/"optimizer_protocol.json").exists():
        protocol=read(folder/"optimizer_protocol.json")
        require(protocol["weights"]==WEIGHTS,"Optimizer weights changed")
        t=training(folder,train,protocol)
        require(all(t["by_model"].get(k,0)==v for k,v in select["attempted_updates"].items()),"Update counts")
    else:
        require(not select["ready_for_seal"] and all(v==0 for v in select["attempted_updates"].values()),
                "Missing optimizer protocol")
        t={"updates":0,"training_decisions":0}
    out={"training":t,"selection_status":select["status"]}
    if not select["ready_for_seal"]:
        return {**out,"qualification_blocked":True}
    validation=read(folder/"validation.json"); step=select["common_step"]
    require(step in (320,480,640) and all(v>=step for v in t["by_model"].values()),"Invalid common checkpoint")
    require(validation["step"]==step and len(groups)==12,"Selection tier or groups")
    selected_tag=f"selection-step{step}"
    outcomes=defaultdict(dict);language=defaultdict(dict);baseline=defaultdict(dict)
    for r in rows(folder/"development.jsonl.gz"):
        if r["type"]=="trial" and r["tag"]=="monitor-step0":
            key=(r["split"],r["facts"],r["delay"],r["interference"],r["group"],r["assignment"],r["query"])
            require(r["group"] in set(devgroups)-set(groups),"Step-zero monitor leaked a selection group")
            require(r["model"] not in baseline[key],"Duplicate initialization")
            baseline[key][r["model"]]=r["scores"]
        if r["tag"]!=selected_tag or r["type"] not in ("language","trial"):
            continue
        label=r["model"]
        if r["type"]=="language":
            k=r["item"]; y=dev["language"][k]["ids"][-1]
            require(y==r["target"] and k not in language[label,r["bank"]],"Language truth or duplicate")
            language[label,r["bank"]][k]=(r["log_partition"]-r["target_logit"])-(r["base_log_partition"]-r["base_target_logit"])
            continue
        g,a,q,n=r["group"],r["assignment"],r["query"],r["facts"]
        y=target(devgroups[g],a,q,n); f=target(devgroups[g],1-a,q,n)
        require(g in groups and (y,f)==(r["target"],r["foil"]) and r["candidates"]==devgroups[g]["candidates"],
                "Unmatched validation example")
        scores=r["scores"];c=scores["correct"]
        for z in scores.values():
            near(z["target_logit"],z["candidate_logits"][r["candidates"].index(y)])
            near(z["full_margin"],z["target_logit"]-z["rival_logit"])
            require((z["rank"]==1)==(z["winner"]==y) and z["rival"]!=y,"Rank or rival discrepancy")
        ident=f"{n}/{r['delay']}/{r['interference']}"
        bucket=outcomes[label,ident]
        require((g,a,q) not in bucket,"Duplicate development row")
        val0,val1=devgroups[g]["values"][:2]
        fixed=c["candidate_logits"][r["candidates"].index(val0)]-c["candidate_logits"][r["candidates"].index(val1)]
        bucket[g,a,q]=(float(c["winner"]==y),float(scores["swapped"]["winner"]==y),
                        float(scores["zero"]["winner"]==y),c["log_partition"]-c["target_logit"],fixed)
    monitor_groups=set(devgroups)-set(groups)
    expected_baseline={(dev["split"],n,d,noise,g,a,q) for n,d,noise in
                       ((1,0,"immediate"),(2,0,"immediate"),(2,8,"competing"))
                       for g in monitor_groups for a in (0,1) for q in range(n)}
    require(set(baseline)==expected_baseline,"Incomplete initialization observations")
    integrity=read(folder/"integrity.json")
    require(protocol["monitor_groups"]==[g["group"] for g in dev["groups"][:12]] and
            protocol["selection_groups"]==groups,"Development split discrepancy")
    for name,digest in integrity["source_digests_after"].items():
        require(digest==protocol["frozen_source_digests"][name.split(".")[1]],"Frozen substrate changed")
    require(set(integrity["source_digests_after"])==set(select["attempted_updates"]) and
            integrity["source_hashes"]==select["source_checkpoints_sha256"],"Frozen provenance incomplete")
    for by_model in baseline.values():
        require(len(by_model)==18 and all(by_model[f"{a}.{s}"]==by_model[f"D.{s}"] for a in ARMS for s in SEEDS),
                "An initialized readout differs from native reference")
    order=[]; native=0
    for i,arm in enumerate(ARMS):
        acc=[];joint=[];ce=[];safe=True;enough=True;eligible=arm.endswith("_plain") or all(protocol["teacher_counts"][f"{s}.{arm.split('_')[0][1:]}"]>0 for s in SEEDS)
        for s in SEEDS:
            m=f"{arm}.{s}";immediate={}
            for bank in ("zero","carried"):
                l=language[m,bank]
                require(len(l)==32,"Missing language sample")
                safe &= interval([l[k] for k in range(32)])[1]<=.25
            for ident in CONDITIONS:
                ns,delay,_=ident.split("/"); n=int(ns);d=int(delay);bucket=outcomes[m,ident]
                expected={(g,a,q) for g in groups for a in (0,1) for q in range(n)}
                require(set(bucket)==expected,"Incomplete matched development groups")
                cube=np.array([[bucket[g,a,q] for a in (0,1) for q in range(n)] for g in groups])
                by=cube.mean(1);own=by[:,0];acc.append(own.mean());ce.append(by[:,3].mean())
                orig=validation["models"][ident][m]
                near(orig["own_full"]["mean"],acc[-1]);near(orig["own_nll"]["mean"],ce[-1])
                enough &= all(interval(own-by[:,j])[0]>0 for j in (1,2)) and acc[-1]>=(.65 if d else .8)
                if n==2:
                    fixed=cube[:,:,4]
                    signed=(fixed[:,0]-fixed[:,2]-fixed[:,1]+fixed[:,3])/4
                    both=cube[:,:,0].reshape(len(groups),2,2).prod(2).mean(1)
                    joint.append(both.mean());near(orig["D"]["mean"],signed.mean());near(orig["joint"]["mean"],joint[-1])
                    enough &= interval(signed)[0]>0 and joint[-1]>=.8
                if d:
                    enough &= interval(own-.8*immediate[n])[0]>=-1e-12
                else:
                    immediate[n]=own
                native+=len(bucket)
        order.append((not eligible,not safe,not enough,-min(joint),-min(acc),-np.mean(acc),np.mean(ce),i,arm))
    ranked=sorted(order)
    require([k[-1] for k in ranked]==[r["arm"] for r in validation["ranking"]],"Development ranking differs")
    require(ranked[0][-1]==select["selected_arm"],"Winner differs")
    for row,k in zip(validation["ranking"],ranked,strict=True):
        require((row["eligible"],row["language_pass"],row["dev_performance_pass"])==(not k[0],not k[1],not k[2]),"Development gate mismatch")
        for field,val in zip(("minimum_joint","minimum_cell_accuracy","mean_cell_accuracy","mean_cell_nll"),
                             (-k[3],-k[4],-k[5],k[6]),strict=True):
            near(row[field],val)
    passed=step>=320 and not any(ranked[0][:3])
    require(passed==select["development_gates_met"],"Incorrect winner development status")
    width,mode=ranked[0][-1].split("_")
    opposite=width+("_plain" if mode=="region" else "_region")
    require(select["opposite_arm"]==opposite and select["selected_width"]==int(width[1:]) and
            select["selected_distill"]==(mode=="region"),"Matched opposite arm changed")
    with (folder/"milestones.jsonl").open(encoding="utf8") as stream:
        milestones=[json.loads(line) for line in stream]
    saved=next(r["checkpoint"] for r in milestones if r["step"]==step and "checkpoint" in r)
    for key,arm,label in (("checkpoints",ranked[0][-1],"winner"),("opposite_checkpoints",opposite,"opposite")):
        for s in SEEDS:
            row=select[key][str(s)]
            require(row["sha256"]==saved[f"{arm}.{s}"]["sha256"] and row["file"]==f"{label}.{s}.pt",
                    "Frozen matched checkpoint receipt mismatch")
    monitors=[m for m in milestones if "monitor" in m]
    def stable_window(triple):
        return all(abs(l["monitor"][cell][name][metric]["mean"]-r["monitor"][cell][name][metric]["mean"])<=tol
                   for l,r in zip(triple,triple[1:]) for cell,names in l["monitor"].items() for name,c in names.items()
                   for metric,tol in (("own_full",.04),("own_nll",.025),("joint",.04)) if c.get(metric) is not None)
    first_stable=next((monitors[i]["step"] for i in range(2,len(monitors)) if stable_window(monitors[i-2:i+1])),None)
    require((first_stable==step)==(select["stopping_rule"]=="two_stable_intervals") and
            (first_stable is None or first_stable==step),"Convergence rule disagrees")
    return {**out,"status":"reproduced","common_step":step,"selected_arm":ranked[0][-1],
            "development_gates_met":bool(passed),"validation_cells":len(outcomes),"validation_observations":native,
            "language_observations":sum(map(len,language.values())),"initialization_checks":sum(map(len,baseline.values())),
            "opposite_arm":opposite,"stable_milestone":first_stable,
            "scope":"Recomputed CE, both hinges, donor margins, region-cut loss, complete weighted loss, selection and matched freeze. Teacher KL, regularizers and unrestricted head quantities rely on forward-time receipts."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True);p.add_argument("--panels",type=Path,default=HERE/"panels")
    p.add_argument("--out","--output",dest="out",type=Path); a=p.parse_args()
    result=audit(a.archive,a.panels)
    if a.out:
        with a.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,indent=2);f.write("\n")
    print(json.dumps(result,allow_nan=False))
