"""Independent replay of the v1.4 fixed-query measurements; requires NumPy and the public archive."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

NUMERIC_FILES=set("panels.json summary.json resource.json calibration.json execution.json timings.jsonl writer_predictions.jsonl positive_predictions.jsonl".split())
NUMERIC_PIN="d8d71812791dab31fc81773f3fd42f17de2abff5d54ac0953613776f9539a39c"
PANEL="a4831c3433b4048fa60daa37bd398a49b08e7e4bc726c5f5f460b04b62f95c99"
N=20000
REPS=("A","B")
DOMS=("familiar","unseen")
ARMS=("own","swapped","zero")
SITES=(1,3,5)
STORAGE=("first",*(f"bank{i}" for i in range(1,6)))
STAGES=(*STORAGE,*(f"{word}{s}" for word in ("inj","res") for s in SITES))
LENSES=(*(f"{word}{s}" for word in ("logit","jac") for s in SITES),"native")
PRIMARY=(*STORAGE,"inj1","res1","native")
RESIDS=("res1","res3","res5","native")
EDGES=set(zip(PRIMARY,PRIMARY[1:]))|set(zip(RESIDS,RESIDS[1:]))|{(f"inj{s}",f"res{s}") for s in SITES}|{(f"res{s}","native") for s in SITES}

def demand(ok,msg):
    if not ok:
        raise ValueError(msg)

def close(a,b,msg,atol=1e-10,rtol=1e-9):
    demand(np.allclose(a,b,atol=atol,rtol=rtol,equal_nan=False),msg)

def ids(rep,domain):
    first=0 if domain=="familiar" else 32768 if rep=="A" else 32800
    return list(range(first,first+32))

def archive(folder):
    pins=json.loads((folder/"archive_sha256.json").read_bytes())
    pin=sha256(json.dumps({n:pins[n] for n in NUMERIC_FILES},sort_keys=True,separators=(",",":")).encode()).hexdigest()
    demand(pin==NUMERIC_PIN and pins["panels.json"]==PANEL and (folder/"panels.sha256").read_text().strip()==PANEL,"Archive binding")
    data={}
    for name,value in pins.items():
        demand(re.fullmatch(r"[A-Za-z0-9_.-]+",name) and ".." not in name,"Unexpected artifact name")
        raw=(folder/name).read_bytes()
        if name.endswith(".md"): raw=raw.replace(b"\r\n",b"\n")
        demand(sha256(raw).hexdigest()==value,"Artifact checksum "+name)
        if name in NUMERIC_FILES:
            data[name]=[json.loads(line) for line in raw.splitlines()] if name.endswith(".jsonl") else json.loads(raw)
    return data,pins

def receipts(data,pins):
    rows=data["timings.jsonl"]
    times=[r["stage"] for r in rows]
    expected=["frozen_assets_verified","identical_zero_batch_control"]
    per_rep=["reference_observations"]*2+["transport_fit"]+["transport_calibration_validation"]*2
    per_batch=["history_and_query","counterfactuals_and_lenses","keyed_and_flush"]
    expected+=2*per_rep+["calibration_sealed"]+2*(per_batch[:1]+["explicit_swap_check"]+per_batch[1:]+per_batch)+2*["positive_and_flush"]
    demand(times==expected and all(0<=a["seconds"] for a in rows) and
           [r["utc"] for r in rows]==sorted(r["utc"] for r in rows),"Detached or misordered calibration/measurement")
    demand(data["execution.json"]==dict(panel_sha256=PANEL,suites=dict(keyed="complete",positive="complete")),"Scorer status")
    guard=data["resource.json"]
    demand(guard["completed_rows"]=={"positive_predictions.jsonl":64,"writer_predictions.jsonl":128},"Row counts")
    demand(guard["status"]=="complete" and guard["scorer_exit"]==0 and (guard["torch_threads"],guard["interop_threads"])==(8,1)
           and guard["compute_affinity_logical_cpus"]<=8 and 0<guard["wall_seconds"]<=1800 and
           0<guard["log_and_prediction_bytes"]<=1024**3 and 0<guard["peak_process_working_set_bytes"]<=48*1024**3 and
           guard["limits"]==dict(seconds=1800,working_set_bytes=48*1024**3,new_output_bytes=1024**3),"Guard limits")
    cal=data["calibration.json"]
    demand(cal["panel_sha256"]==PANEL and cal["reference_streams"]==384,"Calibration source")
    expected={(rep,dom,s) for rep in REPS for dom in DOMS for s in STAGES}
    demand(len(cal["readers"])==len(expected) and {(r["replicate"],r["domain"],r["stage"]) for r in cal["readers"]}==expected,"Reader coverage")
    for row in cal["readers"]:
        demand(row["feature_width"]==2048 and len(row["references"])==3 and [r["role"] for r in row["references"]]==["prototype","prototype","calibration"] and
               row["scale"]==max(row["rms_before_floor"],cal["scale_floor"]) and all(re.fullmatch(r"[0-9a-f]{64}",v) for v in
                [row[k] for k in ("center_sha256","unit_prototypes_sha256","calibration_cosines_sha256")]+[r["feature_sha256"] for r in row["references"]]),"Reader receipts")
    demand(len(cal["transport"])==2 and [r["replicate"] for r in cal["transport"]]==list(REPS),"Transport replications")
    for row in cal["transport"]:
        demand(row["factor_bytes"]==3*2*4*2048*8 and [r["site"] for r in row["sites"]]==list(SITES),"Factor geometry")
        for s in row["sites"]:
            demand(s["rank"]==4 and s["reference_rows"]==128 and s["center_count"]==2 and
                   s["q_shape"]==s["t_shape"]==[4,2048] and len(s["epsilons"])==2 and min(s["epsilons"])>=.01
                   and 0<s["captured_reference_energy"]<=1.0000000001 and len(s["singular_values"])==4 and
                   0<min(s["singular_values"]) and s["singular_values"]==sorted(s["singular_values"],reverse=True)
                   and all(re.fullmatch(r"[0-9a-f]{64}",s[k]) for k in ("q_sha256","t_sha256","center_t_sha256")),"Directional transport receipts")
    null=cal["zero_batch_control"]
    demand(null["lanes"]==32 and 0<=null["full_winner_agreement_count"]<=32 and 0<=null["full_rms"]<=null["full_max_abs"] and
           set(null["candidates"])=={"0","32768","32800"} and set(null["sites"])=={"1","3","5"},"Numerical zero control")
    for s in null["sites"].values():
        demand(min(s.values())>=0 and np.isfinite(list(s.values())).all(),"Zero pair site differences")
    for c in null["candidates"].values():
        demand(0<=c["rms"]<=c["max_abs"]<=null["full_max_abs"] and 0<=c["winner_agreement_count"]<=32,"Zero quartet alphabets")
    for r in rows:
        if r["stage"]=="explicit_swap_check":
            demand(r["within_1e_3"]==(0<=r["max_abs"]<=.001) and all(type(r[k])==bool for k in ("candidate_winners_match","full_winners_match")),"Observed swap check")
    result=data["summary.json"]
    demand(result["version"]=="1.4.0" and result["status"]=="complete" and not result["unavailable"] and
           (result["draws"],result["seed"],result["shuffle_seed"])==(N,140411,140412) and
           result["sha256"]=={k:pins[k] for k in ("panels.json","calibration.json","writer_predictions.jsonl","positive_predictions.jsonl")},"Statistical inputs")
    expected={(r["replicate"],r["domain"],r["ref_id"],r["cue_id"]) for r in data["panels.json"]["references"]
              if r["role"]=="calibration" and r["cue_id"]%32<4}
    seen={(r["replicate"],r["domain"],r["ref_id"],r["cue_id"]) for r in cal["validation"]}
    demand(seen==expected and len(seen)==len(cal["validation"])==16,"Validation references")

def check_trace(row):
    demand(row["checks"]["fifth_bank_equals_carry"] and set(row["write_trace"])=={"1","2","3","4","5"},"Carry identity")
    first=row["write_trace"]["1"]["deposit_sum_norm"]
    for s in range(1,6):
        p=row["write_trace"][str(s)]
        b,f,other,cos=(p[n] for n in ("bank_sum_norm","first_contribution_norm","remainder_norm","cosine_to_first"))
        demand(all(math.isfinite(v) for v in p.values()) and min(b,f,other)>=0 and abs(cos)<=1.000001 and
               0<=p["local_recurrence_max_abs"]<=2e-6 and 0<=p["path_recurrence_max_abs"]<=2e-6,"Writer path receipt")
        close(f,.1*.9**(s-1)*first,"Decayed first term",1e-6,1e-5)
        close(other**2,b*b+f*f-2*b*f*cos,"First term and remainder geometry",2e-6,2e-5)

def metrics_pair(records,labels,allowed,full):
    signed=[]
    for row,label,key,alt in zip(records,labels,("a","b"),("b","a"),strict=True):
        demand(row["c"] in allowed and all(np.isfinite(row[k]) for k in ("a","b")),"Twin scores")
        if full:
            v=np.asarray(row["scores"])
            demand(v.shape==(32,) and np.isfinite(v).all() and row["c"]==allowed[v.argmax()] and
                   all(row[k]==v[allowed.index(t)] for k,t in zip(("a","b"),labels)) and
                   0<=row["v"]<248320 and (row["v"] not in allowed or row["v"]==row["c"]),"Logit winners and projection")
        signed.append(row[key]-row[alt])
    return dict(M=sum(signed)/2,two=sum(float(a>0)+.5*(a==0) for a in signed)/2,
                **{k:sum(row[k]==t for row,t in zip(records,labels))/2 for k in (("c","v") if full else ("c",))})

def controls(records,labels,allowed,full):
    left,right=records
    demand(left["own"]==right["swapped"] and right["own"]==left["swapped"] and left["zero"]==right["zero"],"Matched interventions")
    by={a:metrics_pair([r[a] for r in records],labels,allowed,full) for a in ARMS}
    result={a+"/"+k:v for a,stats in by.items() for k,v in stats.items()}
    for c in ("swapped","zero"):
        pre="own-"+c+"/"
        result.update({pre+k:v-by[c][k] for k,v in by["own"].items()})
        if full:
            for scope in ("c","v"):
                pairs=[(r["own"][scope]==y,r[c][scope]==y) for r,y in zip(records,labels)]
                for tag,pair in (("common_correct",(True,True)),("own_only",(True,False)),("control_only",(False,True))):
                    result[pre+scope+"_"+tag]=pairs.count(pair)/2
                result[pre+scope+"_winner_changed"]=sum(r["own"][scope]!=r[c][scope] for r in records)/2
    return result

def units(rows,inputs,positive):
    lookup={r["trial_id"]:r for r in rows}
    demand(len(rows)==len(lookup)==len(inputs),"Trial count")
    groups={}
    for r in inputs:
        x=lookup[r["trial_id"]]
        demand(all(x[k]==v for k,v in r.items()),"Manifest identity")
        if not positive: check_trace(x)
        if r["lane"]: continue
        y=lookup[r["donor_trial_id"]]
        labels=x["cue_id"],y["cue_id"]
        rep,dom=r["replicate"],r["domain"]
        allowed=ids(rep,dom)
        names=(("stage",STAGES),("lens",LENSES))
        u=groups.setdefault((rep,r["context_id"]),{})
        if positive:
            u.update({"ridge/"+k:v for k,v in controls([t["scores"] for t in (x,y)],labels,allowed,False).items()})
            continue
        for family,nodes in names:
            key="stages" if family=="stage" else "lenses"
            for node in nodes:
                pre=dom+"/"+node+"/"
                a,b=x[key][node],y[key][node]
                if family=="stage":
                    demand(a["D"]==b["D"] and np.isfinite(a["D"]) and a["D"]>=0,"Twin distance")
                    if node in STORAGE: demand(a["D"]<=2.000001,"Unit direction distance")
                    u[pre+"D"]=a["D"]
                u.update({pre+k:v for k,v in controls((a,b),labels,allowed,family=="lens").items()})
        for control in ("intact","reset"):
            met=metrics_pair([r[control] for r in (x,y)],labels,allowed,True)
            u.update({dom+"/"+control+"/"+k:v for k,v in met.items()})
            u.update({dom+"/native-"+control+"/"+k:u[dom+"/native/own/"+k]-v for k,v in met.items()})
        gain=.5*sum(r["lenses"]["native"]["own"][k]-r["lenses"]["native"]["swapped"][k] for r,k in zip((x,y),("a","b")))
        u[dom+"/native/own-swapped/true_logit"]=gain
        close(u[dom+"/native/own/M"],gain,"Native reciprocal identity")
        for src,dst in EDGES:
            for field in ("M","two","c"):
                u[f"{dom}/{src}-{dst}/{field}"]=u[f"{dom}/{src}/own/{field}"]-u[f"{dom}/{dst}/own/{field}"]
    return groups

def check_estimates(groups,reported):
    total=0
    for rep,which in (("A",("A",)),("B",("B",)),("pooled",REPS)):
        rng=np.random.default_rng(140411)
        rows=[]
        draws=[]
        for name in which:
            block=[u for (r,i),u in sorted(groups.items()) if r==name]
            demand(len(block)==16,"Independent unit count")
            draws.append(len(rows)+rng.integers(16,size=(N,16)))
            rows.extend(block)
        draws=np.concatenate(draws,axis=1)
        want=reported[rep]["metrics"]
        demand(reported[rep]["units"]==len(rows) and all(set(x)==set(want) for x in rows),"Metric population")
        cache={}
        for k,t in want.items():
            v=tuple(row[k] for row in rows)
            if v not in cache:
                a=np.asarray(v)
                cache[v]=[a.mean(),*np.percentile(a[draws].mean(axis=1),[2.5,97.5]),*np.percentile(a,[0,25,50,75,100])]
            close(cache[v],[t["mean"],*t["ci95"],*t["five_number"]],"Mean and clustered 95% interval "+k)
            total+=1
    return total


def ratio_features(counts):
    target,pred,cross,error,n=counts.T
    with np.errstate(divide="ignore",invalid="ignore"):
        return dict(nrmse=np.sqrt(error/target),cosine=cross/np.sqrt(target*pred),rmse_logits=np.sqrt(error/n),
                    pred_rms_logits=np.sqrt(pred/n),actual_rms_logits=np.sqrt(target/n))

def check_fidelity(rows,reported,calibration):
    summary_count=0
    for method in (("jac",) if calibration else ("jac","logit")):
        for dom in DOMS:
            for s in SITES:
                for side in ("clamp","natural"):
                    name=f"{dom}/{s}/{side}/{method}"
                    blocks={}
                    for rep in REPS:
                        selected=[r for r in rows if r["domain"]==dom and r["replicate"]==rep]
                        u={}
                        for r in selected:
                            raw=r["fidelity"][str(s)]
                            y=np.array(raw[side+"_delta"])
                            predict=np.array(raw["pred_delta"])
                            if not calibration:
                                natural=r["lenses"]["native"]
                                close(raw["natural_delta"],np.subtract(natural["own"]["scores"],natural["zero"]["scores"]),
                                      "Natural target uses actual native logits",atol=1e-12)
                                if method=="logit":
                                    score=r["lenses"][f"logit{s}"]
                                    predict=np.subtract(score["own"]["scores"],score["zero"]["scores"])
                            demand(y.shape==predict.shape==(32,) and np.isfinite([y,predict]).all(),"Direction measures")
                            cid=r["ref_id"] if calibration else r["context_id"]
                            q=u.setdefault(cid,np.zeros(5))
                            q += (sum(y*y),sum(predict*predict),sum(y*predict),sum((predict-y)**2),len(y))
                        blocks[rep]=np.stack([stat for _,stat in sorted(u.items())])
                    for rep,which in (("A",("A",)),("B",("B",)),("pooled",REPS)):
                        group=reported[name][rep]
                        parts=[blocks[k] for k in which]
                        want=sum(x.sum(axis=0) for x in parts)
                        demand(sum(map(len,parts))==group["clusters"],"Fidelity clusters")
                        close(want,[group[k] for k in ("sum_actual_squared","sum_predicted_squared","sum_product","sum_squared_error","candidate_logits")],"Candidate sums")
                        point=ratio_features(want)
                        if not calibration:
                            rng=np.random.default_rng(140411)
                            # Build sufficient statistics from the counts of sampled clusters.
                            sampled=np.zeros((N,5))
                            for x in parts:
                                idx=rng.integers(len(x),size=(N,len(x)))
                                freq=(idx[:,:,None]==np.arange(len(x))[None,None,:]).sum(axis=1)
                                sampled+=freq@x
                            boot=ratio_features(sampled)
                        for metric,v in point.items():
                            stat=group["metrics"][metric]
                            if np.isfinite(v): close(stat["value"],v,"Finite fidelity")
                            else: demand(stat["value"] is None,"Undefined fidelity")
                            if calibration:
                                demand(stat["ci95"] is None,"Calibration precision")
                            else:
                                valid=boot[metric][np.isfinite(boot[metric])]
                                demand(stat["defined_draws"]==len(valid),"Fidelity denominator")
                                if len(valid)==N: close(stat["ci95"],np.quantile(valid,[.025,.975]),"Fidelity cluster interval")
                                else: demand(stat["ci95"] is None,"Unidentified fidelity interval")
                            summary_count+=1
    return summary_count


def verify_window(rows,report):
    rng=np.random.default_rng(140412)
    shuffled={r:np.stack([rng.permutation(16) for _ in range(N)]) for r in REPS}
    checked=0
    for dom in DOMS:
        for method in ("jac","logit"):
            for arm in ARMS:
                trial={}
                for rep in REPS:
                    cases=sorted((r for r in rows if r["replicate"]==rep and r["domain"]==dom),
                                 key=lambda r:(r["context_id"],r["lane"]))
                    allowed=ids(rep,dom)
                    observed=np.array([allowed.index(r["cue_id"]) for r in cases]).reshape(16,2)
                    permutations=observed[shuffled[rep]]
                    scores=np.array([[r["lenses"][f"{method}{site}"][arm]["scores"] for site in SITES] for r in cases])
                    # Rank the putative target independently in every stored layer, then retain the best.
                    hit=np.empty((32,32))
                    percentile=np.empty((32,32))
                    for target in range(32):
                        hit[:,target]=(np.argmax(scores,axis=2)==target).max(axis=1)
                        z=scores[:,:,target:target+1]
                        ranks=(np.sum(scores<z,axis=2)+.5*np.sum(scores==z,axis=2))/32
                        percentile[:,target]=ranks.max(axis=1)
                    assigned=np.vstack([observed.reshape(1,32),permutations.reshape(N,32)])
                    trial[rep]={k:arr[np.arange(32)[None,:],assigned].mean(axis=1)
                                for k,arr in (("hit",hit),("max_midrank",percentile))}
                trial["pooled"]={k:(trial["A"][k]+trial["B"][k])/2 for k in trial["A"]}
                for rep,calc in trial.items():
                    for metric,outcomes in calc.items():
                        actual,null=outcomes[0],outcomes[1:]
                        r=report[f"{dom}/{method}/{arm}"][rep][metric]
                        close([r["observed"],r["null_mean"],*r["null95"],r["p_ge_plus_one"]],
                              [actual,null.mean(),*np.quantile(null,[.025,.975]),(1+sum(null>=actual))/(N+1)],
                              "Shuffled window "+dom+"/"+method+"/"+arm+"/"+rep+"/"+metric)
                        checked+=1
    return checked


def verify_decisions(summary):
    gates={}
    def assess(k,f):
        flags={r:bool(f(r)) for r in REPS}
        gates[k]=dict(replications=flags,status="PASS" if all(flags.values()) else "FAIL")
    def depend(k,items):
        unmet=[v for v in items if gates[v]["status"]!="PASS"]
        gates[k]=dict(status="BLOCKED" if unmet else "PASS",unmet=unmet)
    def val(r,k,positive=False):
        family="positive" if positive else "writer"
        est=summary["families"][family][r]["metrics"][k]
        return est["mean"],est["ci95"][0]
    def above(r,k,mean,low=0,positive=False):
        x,l=val(r,k,positive)
        return x>=mean and l>low
    def strong(r,p):
        return above(r,p+"/own/two",.65,.5) and val(r,p+"/own/M")[1]>0
    assess("original_grammar",lambda r:above(r,"ridge/own/c",.40,1/32,True) and
           all(above(r,"ridge/own-"+k+"/c",.20,positive=True) for k in ("swapped","zero")))
    diagnosis={}
    for d in DOMS:
        assess("first_control/"+d,lambda r:strong(r,d+"/first") and val(r,d+"/first/own/c")[0]>=.4 and
               all(above(r,d+"/first/own-"+c+"/c",.20) for c in ("swapped","zero")))
        for s in (*STAGES,*LENSES):
            assess(f"strong/{d}/{s}",lambda r:strong(r,d+"/"+s))
        for a,b in EDGES:
            assess(f"drop/{d}/{a}-{b}",lambda r:strong(r,d+"/"+a) and above(r,f"{d}/{a}-{b}/two",.10))
        for s in SITES:
            for k,category in (("cal","calibration"),("eval","evaluation")):
                def qualified(r):
                    m=summary["fidelity"][category][f"{d}/{s}/clamp/jac"][r]["metrics"]
                    metrics=[m["cosine"]["value"],m["nrmse"]["value"]]
                    return None not in metrics and metrics[0]>=.8 and metrics[1]<=.5
                assess(f"fidelity/{d}/{s}/{k}",qualified)
            depend(f"validated_transport/{d}/{s}",[f"fidelity/{d}/{s}/cal",f"fidelity/{d}/{s}/eval"])
        for scope in ("c","v"):
            assess(f"native_cue_effect/{d}/{scope}",lambda r:val(r,d+"/native/own/M")[1]>0 and
                   val(r,f"{d}/native/own/{scope}")[0]>=.20 and
                   all(above(r,f"{d}/native/own-{c}/{scope}",.10) for c in ("swapped","zero")))
        assess(f"native_logit_direction/{d}",lambda r:val(r,f"{d}/native/own/M")[1]>0 and val(r,f"{d}/native/own-swapped/true_logit")[1]>0)
        prerequisites=["original_grammar",f"first_control/{d}"]
        depend(f"bank_readable/{d}",prerequisites+[f"strong/{d}/bank5"])
        depend(f"fixed_lens_readable/{d}",prerequisites+[f"validated_transport/{d}/5",f"strong/{d}/jac5"])
        for scope in ("c","v"):
            depend(f"bank_dependent_native/{d}/{scope}",prerequisites+[f"native_cue_effect/{d}/{scope}"])
        diagnosis[d]={}
        for name,path in (("bank",STORAGE),("first_read_to_head",PRIMARY),("fixed_residuals",RESIDS)):
            earliest=next((s for s in path if gates[f"strong/{d}/{s}"]["status"]!="PASS"),None)
            drop=next((a+"-"+b for a,b in zip(path,path[1:]) if gates[f"drop/{d}/{a}-{b}"]["status"]=="PASS"),None)
            diagnosis[d][name]=dict(first_unqualified=earliest,first_replicated_decline=drop)
    demand(summary["gates"]==gates and summary["diagnosis"]==diagnosis,"Decisions or first measured decline")
    return dict(Counter(g["status"] for g in gates.values()))


def verify(folder):
    data,pins=archive(folder)
    receipts(data,pins)
    claims=data["summary.json"]
    rows=data["writer_predictions.jsonl"]
    n=check_estimates(units(rows,data["panels.json"]["keyed"],False),claims["families"]["writer"])
    n+=check_estimates(units(data["positive_predictions.jsonl"],data["panels.json"]["positive"],True),claims["families"]["positive"])
    fidelity=check_fidelity(data["calibration.json"]["validation"],claims["fidelity"]["calibration"],True)
    fidelity+=check_fidelity(rows,claims["fidelity"]["evaluation"],False)
    searches=verify_window(rows,claims["any_layer"])
    return dict(verified_numeric_files=len(NUMERIC_FILES),keyed_lanes=len(rows),positive_lanes=len(data["positive_predictions.jsonl"]),
                write_trace_observations=5*len(rows),fixed_means=n,fixed_interval_endpoints=2*n,fixed_distribution_quantiles=5*n,
                fidelity_metric_cells=fidelity,any_layer_null_cells=searches,gate_status=verify_decisions(claims))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().folder),indent=2))
