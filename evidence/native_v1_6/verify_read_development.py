"""Independently recount the four Phase B updates and frozen development selection; no model or holdout inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


MODELS=("original","regularized","identity")
FIT=("regularized","identity")
RANK=4
STEPS=4


def check(v,why):
    if not v: raise ValueError(why)


def eq(a,b,atol=1e-11,rtol=1e-11):
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*max(abs(a),abs(b)),
          f"Conflicting numeric receipts: {a} vs {b}")


def read(path): return json.loads(path.read_bytes())
def lines(path): return [json.loads(raw) for raw in path.read_bytes().splitlines() if raw.strip()]


def canonical(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def splus(x):
    return max(x,0)+math.log1p(math.exp(-abs(x)))


def native_measures(scores,rows):
    """Recover correct/donor CE and two-class contrasts from candidate scores and global log partitions."""
    index={r["trial_id"]:r for r in rows}
    by={r["trial_id"]:r for r in scores}
    check(len(index)==len(by)==len(rows)==len(scores) and index.keys()==by.keys(),"Native membership mismatch")
    lane_metrics=[]
    for r in rows:
        x=by[r["trial_id"]]
        j=x["donor_trial_id"]
        y=by[j]
        other=index[j]
        check(j==r["donor_trial_id"] and y["donor_trial_id"]==r["trial_id"] and x["cue_id"]==r["cue_id"] and
              x["context_id"]==r["context_id"]==y["context_id"] and x["lane"]==r["lane"]!=y["lane"]
              and r["query"]==other["query"] and r["candidates"]==other["candidates"],"Invalid twin")
        ids=r["candidates"]
        i=ids.index(r["cue_id"])
        k=ids.index(other["cue_id"])
        own,donor=x["scores"],y["scores"]
        check(len(own)==32 and all(math.isfinite(v) for v in own) and len(set(ids))==32,"Candidate logits")
        winner=ids[max(range(32),key=own.__getitem__)]
        check(winner==x["candidate_winner"] and (x["winner"] not in ids or x["winner"]==winner),"Candidate winner")
        z=x["logsumexp"]
        check(z>=max(own)-1e-12,"Full log partition below candidate logit")
        ce=z-own[i]
        dc=y["logsumexp"]-donor[i]
        m=.5*((own[i]-own[k])-(donor[i]-donor[k]))
        for a,b in ((own[i],x["true_logit"]),(own[k],x["foil_logit"]),(ce,x["own_ce"]),
                    (dc,x["swapped_ce"]),(m,x["paired_margin"])): eq(a,b)
        lane_metrics.append(dict(ce=ce,donor_ce=dc,margin=m,margin_penalty=splus(1.-m),
                                 native_hit=x["winner"]==r["cue_id"],candidate_hit=winner==r["cue_id"],
                                 donor_native_hit=y["winner"]==r["cue_id"],donor_candidate_hit=y["candidate_winner"]==r["cue_id"],
                                 two_choice=(1 if own[i]>own[k] else .5 if own[i]==own[k] else 0)))
    return lane_metrics


def norm(x): return math.sqrt(math.fsum(z*z for z in x))


def advance(theta,m,v,direction,plus,minus,t):
    # Independent float64 reference for the recorded float32 coefficient-only updates.
    g=[(plus-minus)*s/.25 for s in direction]
    m=[.9*x+.1*y for x,y in zip(m,g,strict=True)]
    v=[.999*x+.001*y*y for x,y in zip(v,g,strict=True)]
    step=[(first/(1-.9**t))/(math.sqrt(second/(1-.999**t))+1e-6) for first,second in zip(m,v,strict=True)]
    z=[a-.15*b for a,b in zip(theta,step,strict=True)]
    scale=min(1.,2./max(norm(z),1e-15))
    return [x*scale for x in z],m,v


def held_summary(items):
    return dict(ce=fmean(r["ce"] for r in items),donor_ce=fmean(r["donor_ce"] for r in items),
                margin=fmean(r["margin"] for r in items),two_choice_hits=math.fsum(r["two_choice"] for r in items),
                candidate_hits=sum(r["candidate_hit"] for r in items),native_hits=sum(r["native_hit"] for r in items),
                donor_candidate_hits=sum(r["donor_candidate_hit"] for r in items),
                donor_native_hits=sum(r["donor_native_hit"] for r in items))


def private_receipt(folder,model,theta,receipt):
    """Optional validation of saved candidate tensors. No base checkpoint or Qwen forward."""
    import torch
    data=torch.load(folder/(model+".pt"),map_location="cpu",weights_only=True)
    expected={"name","directions_in","directions_out","theta","digest"}
    check(set(data)==expected and data["name"]==model,"Invalid private candidate format")
    z=data["theta"].double().reshape(-1).tolist()
    err=max(abs(x-y) for x,y in zip(theta,z,strict=True))
    check(err<3e-6,"Private candidate differs from native-loss-derived Adam replay")
    def fingerprint(co):
        h=hashlib.sha256()
        h.update(model.encode("ascii"))
        for t in (data["directions_in"],data["directions_out"],co):
            h.update(json.dumps([list(t.shape),str(t.dtype)]).encode("ascii"))
            h.update(t.detach().cpu().contiguous().numpy().tobytes(order="C"))
        return h.hexdigest()
    check(fingerprint(data["theta"])==data["digest"]==receipt["trained_sha256"][model] and
          fingerprint(torch.zeros_like(data["theta"]))==receipt["initial_sha256"][model],"Private tensor digests")
    return dict(max_coefficient_replay_error=err,initial_digest_verified=True,trained_digest_verified=True)


def audit(folder,manifest,private=None):
    folder=Path(folder)
    d=read(Path(manifest))
    r=read(folder/"phase_b_selection.json")
    updates=lines(folder/"phase_b_updates.jsonl")
    ts=lines(folder/"phase_b_training_scores.jsonl")
    ds=lines(folder/"phase_b_dev_predictions.jsonl")
    train,dev=d["train"],d["dev"]
    check(set(r["dev_full_vocab_ce"])==set(MODELS) and set(r["initial_sha256"])==set(r["trained_sha256"])==set(FIT)
          and r["tie_order"]==list(MODELS),"Selection candidate coverage")
    check(len(ts)==64 and len(ds)==48 and len(updates)==STEPS and len(train)==len(dev)==16,"Study cardinalities")
    for k,field in (("train","training_sha256"),("dev","selection_rows_sha256"),("language_train","language_sha256")):
        check(canonical(d[k])==r[field],"Development split hash "+k)
    check(r["rank_limit"]==4 and r["coefficient_count"]==16 and r["steps_per_variant"]==4 and r["seed"]==160611
          and r["learning_rate"]==.15 and r["perturbation"]==.125 and r["frobenius_limit"]==2.
          and r["selection_lanes"]==r["training_lanes"]==16 and r["original_seed_unchanged"]
          and r["gradients_in_original_parameters"]==0,"Unregistered budget or initial-state change")
    check(0<r["seconds"]<690 and 0<sum(e["seconds"] for e in updates)<=r["seconds"],"Phase B wall budget")
    def pool(x): return {c for row in x for c in row["candidates"]}
    def grammars(rows):
        groups={}
        for t in rows: groups.setdefault(t["context_id"],[]).append(t)
        out=[]
        for pair in groups.values():
            check(len(pair)==2 and {p["lane"] for p in pair}=={0,1},"Incomplete development context")
            a,b=sorted(pair,key=lambda p:p["lane"])
            check(a["query"]==b["query"] and a["cue_id"]!=b["cue_id"] and
                  [(i,j) for i,j in zip(a["history"],b["history"],strict=True) if i!=j]==[(a["cue_id"],b["cue_id"])],
                  "Invalid twin history")
            out.append((tuple(x if x==y else None for x,y in zip(a["history"],b["history"],strict=True)),tuple(a["query"])))
        return set(out)
    check(len(grammars(train))==len(grammars(dev))==8 and not grammars(train)&grammars(dev) and not pool(train)&pool(dev),
          "Train/selection context or candidate overlap")
    state={name:([0.]*16,[0.]*16,[0.]*16) for name in FIT}
    evidence={name:[] for name in FIT}
    max_norm_error=0.
    seed_matrices=[]
    for i,event in enumerate(updates,1):
        lanes=train[(i-1)*4:i*4]
        check(event["step"]==i and event["train_trials"]==[x["trial_id"] for x in lanes] and
              set(event["variants"])==set(FIT),"Misordered signed probe")
        check(len(event["delta"])==4 and all(len(x)==4 for x in event["delta"]),"SPSA direction shape")
        direction=[x for row in event["delta"] for x in row]
        check(set(direction)<={-1,1},"SPSA direction")
        seed_matrices.append(event["delta"])
        for name in FIT:
            theta,m,v=state[name]
            capture=event["variants"][name]
            loss={}
            kl=[]
            for s,arm in ((1,"plus"),(-1,"minus")):
                raw=[record for record in ts if (record["step"],record["model"],record["sign"])==(i,name,s)]
                metrics=native_measures(raw,lanes)
                obj=capture[arm]
                ce=fmean(x["ce"] for x in metrics)
                margin=fmean(x["margin_penalty"] for x in metrics)
                penalty=math.fsum((x+s*.125*y)**2 for x,y in zip(theta,direction,strict=True))
                language=obj["language_kl"]
                check(math.isfinite(language) and language>=-1e-9 and obj["language_trial"]==d["language_train"][i-1]["trial_id"],
                      "Invalid KL term")
                eq(ce,obj["full_vocab_ce"]); eq(margin,obj["margin_softplus"])
                eq(penalty,obj["frobenius_squared"],atol=3e-6,rtol=1e-6)
                loss[s]=ce+.25*margin+.5*language+.005*obj["frobenius_squared"]
                eq(loss[s],obj["objective"])
                kl.append(language)
            state[name]=advance(theta,m,v,direction,loss[1],loss[-1],i)
            z=norm(state[name][0])
            eq(z,capture["theta_norm"],atol=3e-6,rtol=1e-6)
            check(z<=2.+1e-8,"Correction exceeds bound")
            max_norm_error=max(max_norm_error,abs(z-capture["theta_norm"]))
            evidence[name].append(dict(plus=loss[1],minus=loss[-1],contrast=loss[1]-loss[-1],
                                       language_kl_plus=kl[0],language_kl_minus=kl[1],saved_norm=capture["theta_norm"]))
            if i==4: check(capture["digest_after"]==r["trained_sha256"][name],"Final development update digest")
    bank,comp={},{}
    for name in MODELS:
        rows=[x for x in ds if x["model"]==name]
        bank[name]=native_measures(rows,dev)
        comp[name]=held_summary(bank[name])
        eq(comp[name]["ce"],r["dev_full_vocab_ce"][name])
    for name in MODELS:
        gains=[b["ce"]-a["ce"] for a,b in zip(bank[name],bank["original"],strict=True)]
        byctx={}
        for row,g in zip(dev,gains,strict=True): byctx.setdefault(row["context_id"],[]).append(g)
        context_gains=[fmean(x) for x in byctx.values()]
        comp[name].update(ce_gain_over_original=fmean(gains),contexts_better=sum(v>0 for v in context_gains),
                          smallest_context_gain=min(context_gains),largest_context_gain=max(context_gains))
    choice=min(MODELS,key=lambda n:comp[n]["ce"])
    check(choice==r["selected"] and r["selected_sha256"]==r["trained_sha256"].get(choice),"Wrong dev-only selection")
    info=dict(selection=choice,selected_tensor_sha256=r["selected_sha256"],
              selection_receipt_sha256=hashlib.sha256((folder/"phase_b_selection.json").read_bytes()).hexdigest(),
              original_basis_ranks={k:v["active_rank"] for k,v in r["basis"].items()},scored_lanes=16,
              training_records=len(ts),signed_probe_objectives=16,dev_records=len(ds),context_pairs=8,
              distinct_candidate_ids_per_split=[len(pool(train)),len(pool(dev))],development_seconds=r["seconds"],
              maximum_saved_norm_replay_error=max_norm_error,training=evidence,development=comp,
              observed_kl_limitation="KL values enter from archived scalar receipts. Full language distributions are not archived.")
    if private is not None:
        info["private_checks"]={n:private_receipt(Path(private),n,state[n][0],r) for n in FIT}
        import torch
        rng=torch.Generator().manual_seed(160611)
        for a in seed_matrices: check(torch.randint(2,(4,4),generator=rng).mul(2).sub(1).tolist()==a,"Seeded direction")
        info["private_checks"]["rng_verified"]=True
    env_files=("resource.json","execution.json")
    if all((folder/n).exists() for n in env_files):
        res,exe=[read(folder/n) for n in env_files]
        check(res["phase"]==exe["phase"]=="development" and exe["statuses"]["read_development"]=="complete"
              and res["logical_cpus"]<=8 and res["wall_seconds"]<1800 and
              res["peak_process_bytes"]<48*1024**3 and res["campaign_bytes"]<1024**3 and exe["before"]==exe["after"],
              "Supervised development resources or frozen invariant")
        check(exe["manifest_sha256"]==hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),"Execution input hash")
        info["worker_budget"]=dict(wall_seconds=res["wall_seconds"],peak_process_bytes=res["peak_process_bytes"],
                                   logical_cpus=res["logical_cpus"],campaign_bytes=res["campaign_bytes"],
                                   status=res["status"],exit_code=res["exit_code"])
    return info


def markdown(info):
    mode=info["selection"]
    comp=info["development"]
    winner=comp[mode]
    lines=[
        "# Phase B · Native reader development",
        "",
        f"The dev selection rule chose **{mode}** on eight independent twin contexts (16 lanes). "
        "All three systems received the same native reset queries. Each pair differs only in the stored cue. "
        "A smaller full-vocabulary cross-entropy qualified the system for the sealed study.",
        "",
        "| Reader | Own CE (nats) | Donor CE (nats) | CE gain over original (nats) | Margin (logits) | Two-choice hits | 32-way own / donor hits | Full-vocabulary own / donor hits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODELS:
        r=comp[name]
        lines.append(f"| {name} | {r['ce']:.7f} | {r['donor_ce']:.7f} | {r['ce_gain_over_original']:+.7f} | "
                     f"{r['margin']:+.6f} | {r['two_choice_hits']:g}/16 | {r['candidate_hits']} / {r['donor_candidate_hits']} | "
                     f"{r['native_hits']} / {r['donor_native_hits']} |")
    lines.extend(["",f"For the selected reader, the paired mean gain in correct-bank log loss was "
                  f"{winner['ce_gain_over_original']:+.7f} nats per token against original. "
                  f"{winner['contexts_better']}/8 selection contexts had lower mean loss. The individual context gains "
                  f"ranged from {winner['smallest_context_gain']:+.7f} to {winner['largest_context_gain']:+.7f} nats. "
                  "These contexts participated in selection. Independent qualification carries the recall claim.",
                  "", "## Optimization and reproducibility", "",
                  f"The input and output training-only contrast bases had active ranks {info['original_basis_ranks']['input']} and "
                  f"{info['original_basis_ranks']['output']}. The verifier recovered all {info['signed_probe_objectives']} signed "
                  f"probe objectives from {info['training_records']} training observations and independently checked the "
                  f"{info['dev_records']} native selection records. The largest difference in saved coefficient norms between "
                  f"the float64 arithmetic replay and the float32 worker was {info['maximum_saved_norm_replay_error']:.3g}.",
                  "", "| Reader | θ norm after fourth update | Language KL range across signed probes (nats) |",
                  "|---|---:|---:|"])
    for name in FIT:
        entries=info["training"][name]
        values=[r[k] for r in entries for k in ("language_kl_plus","language_kl_minus")]
        lines.append(f"| {name} | {entries[-1]['saved_norm']:.6g} | {min(values):.6g} to {max(values):.6g} |")
    checksum=info["selected_tensor_sha256"]
    lines.extend(["",f"Phase B took {info['development_seconds']:.3f} seconds within its 690-second budget. "
                  f"The training and selection alphabets comprised {info['distinct_candidate_ids_per_split'][0]} and "
                  f"{info['distinct_candidate_ids_per_split'][1]} distinct candidate IDs with zero overlap. "
                  "Each split also used distinct cue-erased native contexts.",
                  "",f"The selection receipt has SHA-256 `{info['selection_receipt_sha256']}`. "+
                  (f"The selected tensor digest is `{checksum}`." if checksum is not None else
                   "The selected original read uses the existing frozen projection."),
                  "", "Full-vocabulary CE subtracts the target logit from the supplied global log partition. The scorer retained "
                  "the 32 candidate logits, global winner and log partition. "
                  "Language KL enters the replay from recorded scalar receipts. The underlying language probability "
                  "vectors were not retained. Candidate tensors stay in local storage. Native output scores were produced by the actual frozen Qwen suffix.",
                  "", "Replay from the package directory with `python verify_read_development.py --markdown`. "
                  "The optional `--private PATH` checks canonical tensor digests against a local development run. "
                  "[Protocol](READ_INTERFACE.md) · [Selection receipt](development/phase_b_selection.json) · "
                  "[Development raw predictions](development/phase_b_dev_predictions.jsonl)"])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    h=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=h/"development")
    p.add_argument("--manifest",type=Path,default=h/"development.json")
    p.add_argument("--private",type=Path,default=None)
    p.add_argument("--markdown",action="store_true")
    a=p.parse_args()
    info=audit(a.folder,a.manifest,a.private)
    if a.markdown: print(markdown(info),end="")
    else: print(json.dumps(info,indent=2,allow_nan=False))
