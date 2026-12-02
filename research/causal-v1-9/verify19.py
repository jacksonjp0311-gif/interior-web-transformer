"""Independent, model-free v1.9 diagnostic replay from literal facts, scores and witnesses."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np


def need(test, message):
    if not test:
        raise ValueError(message)


def close(a, b, tol=2e-6):
    need(np.allclose(a, b, rtol=1e-7, atol=tol), f"Numerical mismatch: {a!r} vs {b!r}")


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()] if path.exists() else []


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def truth(book):
    expected = {}
    for g in book["groups"]:
        words_to_ids = dict(zip(g["candidate_words"],g["candidates"],strict=True))
        need(len(words_to_ids)==32 and len(set(words_to_ids.values()))==32, "Candidate identities")
        for aa, prompts in g["prompts"].items():
            for task, text in prompts.items():
                heading, *statements = text.splitlines()
                need(heading == g["family"] + ":" and len(statements)==(1 if task=="single" else 2),
                     "Malformed history")
                facts = {}
                for position, sentence in enumerate(statements):
                    person, = re.findall(r"\b\d+\b", sentence)
                    value = re.search(r"\bthe (\w+)\.$", sentence).group(1)
                    need(person not in facts, "Duplicate fact")
                    facts[person] = (words_to_ids[value],position)
                for q, question in enumerate(g["queries"]):
                    person, = re.findall(r"\b\d+\b", question)
                    if person not in facts:
                        need(task=="single" and q==1,"Missing fact")
                        continue
                    y, pos = facts[person]
                    foil, = [words_to_ids[w] for w in g["words"] if words_to_ids[w]!=y]
                    key=(g["group"],task,q,int(aa))
                    need(key not in expected,"Duplicate manifest cell")
                    expected[key]=dict(y=y,foil=foil,family=g["family"],position=pos,
                                       candidates=g["candidates"],prefix=len(g["storage"][aa][task]),
                                       length=len(g["storage"][aa][task])+len(g["questions"][q]))
    return expected


def check_score(row, fact):
    need((row["y"],row["foil"],row["candidates"])==(fact["y"],fact["foil"],fact["candidates"]),
         "Predicted row uses the wrong person, value, foil or candidates")
    cols=np.array(row["scores"],dtype=float)
    need(cols.shape==(32,) and np.isfinite(cols).all(),"Nonfinite candidate scores")
    ids=row["candidates"]; y=ids.index(row["y"]); f=ids.index(row["foil"])
    close(row["margin"],cols[y]-cols[f],1e-5)
    need(row["winner32"]==ids[int(cols.argmax())],"Candidate argmax")
    if row["winner"] in ids:
        # A vocabulary tie uses ascending ID, while candidate ties use candidate order.
        close(cols[ids.index(row["winner"])],float(cols.max()))
    need(row["unrestricted_hit"]==(row["winner"]==row["y"]),"Inconsistent native hit")
    need(np.isfinite(row["log_partition"]) and row["log_partition"]>=np.logaddexp.reduce(cols)-1e-4,
         "Impossible vocabulary partition")
    return row["winner"]==row["y"]


def ci(values,seed):
    a=np.asarray(values,dtype=float)
    need(len(a)>0 and np.isfinite(a).all(),"Expected finite group values")
    draws=np.random.default_rng(seed).integers(0,len(a),size=(10000,len(a)))
    return np.quantile(a[draws].mean(axis=1),[.025,.975]).tolist()


def intact(rows, reference, published=None):
    by={}
    for r in rows:
        k=(r["group"],r["task"],r["q"],r["assignment"])
        need(k not in by and k in reference,"Unknown or repeated competence row")
        exp=reference[k]
        check_score(r,exp)
        need((r["family"],r["fact_position"])==(exp["family"],exp["position"]), "Wrong family or storage position")
        by[k]=r
    if published is None:
        return {"n":len(by),"complete":len(by)==len(reference)},by
    need(set(by)==set(reference),"Incomplete competence panel")
    rec={}
    for task in ("single","crossed"):
        group=defaultdict(list)
        for key,row in by.items():
            if key[1]==task:
                group[key[0]].append(row)
        ordered=[group[g] for g in sorted(group)]
        cells=[r for grp in ordered for r in grp]
        wins=lambda rows:sum(r["winner"]==r["y"] for r in rows)
        avg=[wins(grp)/len(grp) for grp in ordered]
        stat=published["tasks"][task]
        need((stat["n"],stat["groups"],stat["hits"],stat["restricted_hits"])==
             (len(cells),len(ordered),wins(cells),sum(r["winner32"]==r["y"] for r in cells)), "Competence counts")
        close(stat["accuracy"],np.mean(avg)); close(stat["ci95"],ci(avg,190901))
        passed=(sum(avg)/len(avg)>=.8)
        need(stat["pass"]==passed,"Competence decision")
        rec[task]={"hits":wins(cells),"n":len(cells),"restricted_hits":stat["restricted_hits"],
                   "ci95":stat["ci95"],"pass":passed}
        if task=="crossed":
            # Determine the foil direction from actual answers in the semantic table.
            contrasts=[np.mean([r["scores"][r["candidates"].index(r["y"])]-
                                r["scores"][r["candidates"].index(r["foil"])] for r in grp]) for grp in ordered]
            close(stat["D"],np.mean(contrasts),1e-5); close(stat["D_ci95"],ci(contrasts,190901),1e-5)
            for pos in (0,1):
                subset=[r for r in cells if r["fact_position"]==pos]
                need(stat["by_fact_position"][str(pos)]==dict(n=len(subset),hits=wins(subset),
                     foil_winners=sum(r["winner"]==r["foil"] for r in subset)),"Fact-position diagnostic")
            for family in {r["family"] for r in cells}:
                subset=[r for r in cells if r["family"]==family]
                need(stat["by_family"][family]==dict(n=len(subset),hits=wins(subset)),"Family diagnostic")
            rec[task]["D"]=stat["D"];rec[task]["D_ci95"]=stat["D_ci95"]
    need(published["status"]==("PASS" if all(v["pass"] for v in rec.values()) else "HOLD"),"Intact gate")
    return rec,by


def certificate(rec):
    cert=rec.get("certificate")
    status=rec["status"]
    if cert is None:
        need(status!="CERTIFIED","Empty certified witness")
        return {"status":status}
    w=cert["witness"]
    a=np.asarray(w["alpha"],dtype=float); rhs=np.asarray(w["rhs"],dtype=float)
    gram=np.asarray(w["gram"],dtype=float).reshape(len(a),len(a))
    need(len(set(w["rivals"]))==len(a)==len(w["rivals"])==len(rhs) and
         rec["target"] not in w["rivals"] and np.all(a>0), "Invalid active set")
    close(gram,gram.T)
    if len(a):
        need(np.linalg.eigvalsh(gram).min()>=-1e-8*max(1,np.linalg.norm(gram)), "Invalid witness Gram")
    n2=float(a@gram@a)
    primal=.5*n2; dual=float(a@rhs)-primal
    lower=max(0.,dual); gap=primal-lower
    for key,value in (("norm",math.sqrt(max(0,n2))),("primal_half_norm_sq",primal),
                      ("dual_half_objective",dual),("lower_half_norm_sq",lower),("gap",gap),
                      ("lower_norm",math.sqrt(2*lower))):
        close(cert[key],value)
    for geometry in rec["geometry"].values():
        length=geometry["norm"]
        need(length>=0,"Negative displacement norm")
        if n2>0:
            close(geometry["norm_ratio"],length/math.sqrt(n2))
        if n2>0 and length>0:
            need(abs(geometry["cosine"])<=1+1e-8,"Invalid projection cosine")
            close(geometry["along_oracle"],geometry["cosine"]*length)
    if status=="CERTIFIED":
        need(rec["kappa"]==1.0 and rec["max_violation"]<=0 and rec["oracle_rank_float64"]==1 and
             -1e-9<=gap<=1e-6+2e-4*max(1,primal) and rec["native"]["oracle"]["rank"]==1 and
             rec["native"]["oracle"]["winner"]==rec["target"] and rec["native"]["oracle"]["lead"]>=.999,
             "Oracle certificate threshold")
        need(set(rec["max_capture_logit_error"])=={"reset","intact","packet"} and
             all(0<=error<=.001 for error in rec["max_capture_logit_error"].values()),"Capture parity")
    return {"status":status,"norm":cert["norm"],"lower_norm":cert["lower_norm"],"gap":gap}


def oracle(archive,reference):
    observed={}
    for row in lines(archive/"oracle_observations.jsonl"):
        k=(row["group"],row["assignment"],row["arm"])
        need(k not in observed and k[0] in (0,1) and k[2] in ("reset","intact","packet"),"Invalid oracle row")
        check_score(row,reference[k[0],"single",0,k[1]])
        observed[k]=row
    path=archive/"oracle.json"
    if not path.is_file():
        return {"rows":len(observed),"complete":False}
    receipts=read(path)
    need(len(receipts)==4 and len(observed)==12,"Incomplete oracle receipts")
    found=set(); verified={}
    for rec in receipts:
        i,a=rec["group"],rec["assignment"]
        need((i,a) not in found and (i,a) in {(0,0),(0,1),(1,0),(1,1)},"Repeated/missing oracle trial")
        found.add((i,a)); t=reference[i,"single",0,a]
        need((rec["target"],rec["foil"])==(t["y"],t["foil"]),"Oracle targets")
        for arm,r in rec.get("native",{}).items():
            if arm=="oracle":
                continue
            orig=observed[i,a,arm]
            need(r["winner"]==orig["winner"] or rec["status"]=="INVALID","Oracle vocabulary winner record")
            close(orig["margin"],r["foil_margin"],2e-3 if rec["status"]!="INVALID" else 1e9)
            need((r["rank"]==1)==(r["winner"]==rec["target"]),"Oracle rank record")
        verified[f"{i}/{a}"]=certificate(rec)
    cost=receipts[0]["shared_batch_cost"]
    need(all(r["shared_batch_cost"]==cost for r in receipts),"Oracle shared compute")
    return {"rows":len(observed),"complete":True,"witnesses":verified,"shared_cost":cost,
            "pass":all(row["status"]=="CERTIFIED" for row in verified.values())}


def stage_replay(archive,ref):
    path=archive/"teacher_predictions.jsonl"; by=defaultdict(dict)
    for r in lines(path):
        k=r["group"],r["task"],r["query"],r["assignment"]
        role=r["site"],r["arm"]
        need(k in ref and (r["target"],r["foil"])==(ref[k]["y"],ref[k]["foil"]) and k not in by[role],
             "Unexpected patch row or target")
        close(r["true_logit"]-r["foil_logit"],r["margin"],1e-5)
        need(r["candidate_winner"] in ref[k]["candidates"] and
             (r["winner"] not in ref[k]["candidates"] or r["winner"]==r["candidate_winner"]),
             "Inconsistent argmax in teacher trace")
        by[role][k]=r
    count=sum(map(len,by.values()))
    summary=archive/"teacher_summary.json"
    if not summary.is_file():
        return {"rows":count,"complete":False}
    s=read(summary); verified={}; allkeys=set(ref); good=[]
    def complete(site):
        for arm in ("correct","wrong","zero","same","random"):
            need(set(by[site,arm])==allkeys,"Missing control")
        for k in allkeys:
            twin=(*k[:3],1-k[3])
            actual,wrong=by[site,"correct"][k],by[site,"wrong"][twin]
            need(actual["winner"]==wrong["winner"],"Wrong donor is not reciprocal")
            close(actual["margin"],-wrong["margin"])
    for name,v in s["wiring"].items():
        complete(name)
        ok=all(by[name,"correct"][k]["max_donor_logit_error"]<=.001 and
               by[name,"correct"][k]["winner"]==by["baseline","intact"][k]["winner"] for k in allkeys)
        need(ok==v,"Wiring decision")
    for name,table in s["sites"].items():
        complete(name)
        verified[name]={}
        for task in ("single","crossed"):
            tab=table[task]; groups=defaultdict(list)
            for k in sorted(allkeys):
                if k[1]==task: groups[k[0]].append(k)
            successes=[]; failcounts=Counter(); gains=[]; self_ok=True; positive=0; ratios=[]
            for keys in groups.values():
                group_ok=True; bad=set(); deltas=[]
                for k in keys:
                    donor=by["baseline","intact"][k]; reset=by["baseline","reset"][k]
                    full=by[name,"correct"][k]; same=by[name,"same"][k]; y=ref[k]["y"]
                    delta=full["margin"]-reset["margin"]; denom=donor["margin"]-reset["margin"]; deltas.append(delta)
                    if denom>.5: positive+=1; ratios.append(delta/denom)
                    group_ok &= denom>.5 and delta>=.5*denom and full["winner"]==donor["winner"]==y
                    self_ok &= same["winner"]==reset["winner"] and same["max_reset_logit_error"]<=.001
                    for arm in ("random","zero","wrong"):
                        if by[name,arm][k]["winner"]==y:bad.add(arm)
                successes.append(group_ok);failcounts.update(bad);gains.append(np.mean(deltas))
            need(len(groups)==tab["groups"] and sum(successes)==tab["group_success"] and
                 tab["same_reset_exact_within_tolerance"]==self_ok and tab["positive_denominators"]==positive,
                 "Group restoration")
            close(tab["group_success_rate"]["ci95"],ci(successes,190307)); close(tab["margin_gain_logits"]["mean"],np.mean(gains))
            close(tab["margin_gain_logits"]["ci95"],ci(gains,190307))
            if ratios: close(tab["mean_eligible_R"],np.mean(ratios))
            for a in ("random","zero","wrong"):need(failcounts[a]==tab["wrong_target_groups"][a],"Control false positives")
            vote=(sum(successes)>=.8*len(groups) and self_ok and all(x<=.1*len(groups) for x in failcounts.values()))
            need(tab["passes"]==vote,"Causal site vote"); verified[name][task]=vote
        if all(verified[name].values()) and name!="L34.prefix":
            layers=tuple(map(int,re.findall(r"L(\d+)",name)));width=2 if name.endswith(".last2") else 1
            good.append((len(layers)*width,layers,name,width))
    for label,stat in s["synergy"].items():
        placement,task=label.split("/"); vals=defaultdict(list)
        for k in sorted(allkeys):
            if k[1]==task:
                vals[k[0]].append(by[f"L28+L34.{placement}","correct"][k]["margin"]
                    +by["baseline","reset"][k]["margin"]-by[f"L28.{placement}","correct"][k]["margin"]
                    -by[f"L34.{placement}","correct"][k]["margin"])
        values=[np.mean(a) for a in vals.values()]; close(stat["mean"],np.mean(values));close(stat["ci95"],ci(values,190307))
    if s["status"] in ("HOLD","PASS"):
        expected={f"L{k}.answer" for k in (7,14,21,28,34)}|{"L28.last2","L34.last2","L28+L34.answer","L28+L34.last2","L34.prefix"}
        need(set(s["sites"])==expected and set(s["wiring"])=={"L34.all","L40.answer"} and all(s["wiring"].values()),
             "Missing completed patch sites")
        need(s["status"]==("PASS" if good else "HOLD"),"Sweep decision")
        if good:
            vectors,layers,name,width=min(good)
            need(s["selected"]==dict(vectors=vectors,layers=list(layers),name=name,width=width),"Incorrect selection")
    return {"rows":count,"complete":s["status"]!="BLOCKED","status":s["status"],"selected":s["selected"],
            "verified_sites":verified}


def verify(package,archive):
    frozen=read(package/"panels/sha256.json")
    need(all(digest(package/"panels"/n)==h for n,h in frozen.items()),"Panel hashes")
    book=read(package/"panels/dev.json");ref=truth(book)
    need(len(ref)==72 and book["split"]=="dev" and len(book["groups"])==12,"Development panel dimensions")
    r=read(archive/"resource.json")
    need(0<r["logical_cpus"]<=8 and r["peak_bytes"]>=0 and r["wall_seconds"]>=0,"Invalid supervisor accounting")
    if r["status"]=="complete":
        need(r["exit_code"]==0 and r["peak_bytes"]<r["limits"]["memory_bytes"] and
             r["wall_seconds"]<=r["limits"]["wall_seconds"]+1 and
             r["campaign_bytes_before_receipt"]<r["limits"]["campaign_bytes"],"Supervisor limits")
    decision=read(archive/"decision.json") if (archive/"decision.json").exists() else {}
    work=read(archive/"work.json") if (archive/"work.json").exists() else {}
    if work:
        need(work["trainable_base_parameters"]==0 and work["dev_sha256"]==frozen["dev.json"] and
             work["seconds"]<=r["wall_seconds"]+1 and all(v>=0 for v in work["counts"].values()),"Work receipt")
    o=oracle(archive,ref)
    named=archive/"competence.json"
    rows=lines(archive/"teacher_predictions_intact.jsonl")
    comp,by=intact(rows,ref,read(named) if named.exists() else None)
    phase=stage_replay(archive,ref)
    if decision.get("status")=="BLOCKED" or not decision:
        first="registered_time_budget" if decision else "worker_incomplete"
    elif not o.get("pass"):
        first="oracle_certificate"
        need(not by and not phase["rows"],"Unlicensed intact or patch data")
    elif not (named.is_file() and all(v["pass"] for v in comp.values())):
        first="intact_teacher_competence"
        need(not phase["rows"],"Unlicensed patch rows")
    elif phase.get("status")=="PASS":
        first=None
    else:
        first="causal_interface"
    if decision:
        need(first==decision["first"],"Earliest unresolved stage")
        expected_status=("BLOCKED" if first=="registered_time_budget" else
                         "INTERFACE_QUALIFIED" if first is None else "HOLD")
        need(decision["status"]==expected_status,"Campaign verdict")
    # Closed diagnostic with no intervention forwards: the literal token lengths
    # and bucket sizes determine every model-forward and lane counter.
    if work and o["complete"] and not phase["rows"] and named.is_file() and first=="intact_teacher_competence":
        pre=list(ref[g,"single",0,a] for g in (0,1) for a in (0,1))
        bins=Counter(v["length"] for v in ref.values())
        expected={"packet_forwards":8,"packet_lanes":8,"packet_token_positions":sum(v["length"] for v in pre),
                  "native_forwards":8+sum(math.ceil(n/min(8,192//size)) for size,n in bins.items()),
                  "native_lanes":8+len(ref),
                  "native_token_positions":sum(v["length"] for v in ref.values())+
                         sum(2*v["length"]-v["prefix"] for v in pre)}
        need(work["counts"]==expected,"Native/graft forward or position accounting")
    missing=[]
    if not o["complete"]:missing.append("completed oracle certificates")
    if not named.exists():missing.append("completed intact competence")
    if not phase["complete"]:missing.append("completed causal patch sweep")
    if first is not None:missing.extend(["native bridge","sealed panels","retention and interference"])
    return {"first":first,"status":decision.get("status","INCOMPLETE"),"oracle":o,"competence":comp,
            "patches":phase,"unreached":missing,"work":work.get("counts",{}),
            "resources":{k:r[k] for k in ("status","wall_seconds","cpu_seconds","peak_bytes","logical_cpus")},
            "archive_sha256":{p.name:digest(p) for p in sorted(archive.glob("*.json*")) if p.is_file()},
            "limits":["Full-vocabulary ranks and worst constraint violation require the original head for independent reproduction.",
                      "Scalar geometry and Gram witnesses are verified against recorded values; original residual vectors are private."]}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for s in ("package","archive","out"):ap.add_argument("--"+s,type=Path,required=True)
    args=ap.parse_args()
    result=verify(args.package,args.archive)
    with args.out.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(result,out,indent=2,allow_nan=False);out.write("\n")
