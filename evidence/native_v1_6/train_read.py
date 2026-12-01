"""Four ordered development updates to each of two first-query interfaces. No qualification inputs."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F


HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("phase_b_native_adapter",HERE/"adapter.py")
api=importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
require=api.require
RANK=4
STEPS=4
SEED=160611
PERTURBATION=.125
RATE=.15
THETA_CAP=2.
PHASE_SECONDS=690
TIE_ORDER=("original","regularized","identity")


def digest(value):
    material=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def group(rows):
    """Validate two reciprocal conditions per context, keeping the supplied split order."""
    pairs={}
    for row in rows: pairs.setdefault(row["context_id"],[]).append(row)
    lanes=[]
    for cid,pair in pairs.items():
        require(len(pair)==2 and sorted(r["lane"] for r in pair)==[0,1],"Non-reciprocal development context")
        left,right=sorted(pair,key=lambda r:r["lane"])
        require(left["cue_id"]!=right["cue_id"] and left["query"]==right["query"] and len(left["query"])==1
                and left["candidates"]==right["candidates"] and len(set(left["candidates"]))==32
                and all(r["cue_id"] in r["candidates"] for r in pair),"Invalid paired native task")
        # Both histories must differ only at the one stored target position.
        a,b=left["history"],right["history"]
        require(len(a)==len(b) and [(x,y) for x,y in zip(a,b,strict=True) if x!=y]
                ==[(left["cue_id"],right["cue_id"])],"Mismatched twin histories")
        lanes.extend((left,right))
    require(len(lanes)==16 and len({r["trial_id"] for r in lanes})==16,"Exactly eight development twins required")
    require(len({len(r["history"]) for r in lanes})==1,"Matched history width required")
    return lanes


def split_guard(training,dev,language):
    a,b=group(training),group(dev)
    def contexts(rows):
        # Each split numbers its contexts locally. Compare the actual cue-erased native streams.
        keys=set()
        for left,right in zip(rows[::2],rows[1::2],strict=True):
            grammar=tuple(x if x==y else None for x,y in zip(left["history"],right["history"],strict=True))
            keys.add((grammar,tuple(left["query"])))
        return keys
    require(len(contexts(a))==len(contexts(b))==8 and contexts(a).isdisjoint(contexts(b)),
            "Training/selection context overlap")
    require(not {r["cue_id"] for r in a}&{r["cue_id"] for r in b},"Training/selection cue overlap")
    require(not {tuple(r["history"]) for r in a}&{tuple(r["history"]) for r in b},"Repeated split history")
    require(len(language)==4 and len({tuple(r["tokens"]) for r in language})==4
            and all(isinstance(r["tokens"],list) and 0<r["split"]<len(r["tokens"]) for r in language),
            "Four independent ordinary-language training prompts required")
    return a,b


@contextmanager
def scratch_bank(web):
    prior=web.packet_state
    metrics=getattr(web,"last_metrics",None)
    try:
        web.reset_state()
        yield
    finally:
        web.packet_state=prior
        if metrics is not None: web.last_metrics=metrics


def storage(web,rows):
    with scratch_bank(web):
        web(torch.tensor([r["history"] for r in rows],dtype=torch.long))
        banks=web.packet_state
        require(banks is not None and banks.ndim==3 and len(banks)==len(rows) and torch.isfinite(banks).all(),
                "Frozen history did not commit a bank")
        return banks.detach().clone()


def principal_directions(delta):
    """Leading right singular vectors of uncentered, within-twin differences; no intercept or evaluation data."""
    require(len(delta)>=RANK and delta.ndim==2 and delta.size(1)>=RANK,"Insufficient calibration dimensions")
    _,s,vt=torch.linalg.svd(delta.double(),full_matrices=False)
    axes=vt[:RANK].clone()
    sign=axes.gather(1,axes.abs().argmax(dim=1,keepdim=True)).sign()
    axes*=sign
    # A degenerate axis carries no training evidence; mute it rather than using an arbitrary null direction.
    active=s[:RANK]>(s[0]*1e-8)
    axes[~active]=0
    return axes.float(),dict(singular_values=s.tolist(),active_rank=int(active.sum()))


def fit_basis(base,web,rows,banks):
    query=torch.tensor([r["query"] for r in rows],dtype=torch.long)
    histories=torch.tensor([r["history"] for r in rows],dtype=torch.long)
    mixtures=[]
    handle=web.splices[0].read["output"].register_forward_pre_hook(
        lambda _m,inputs:mixtures.append(inputs[0][:,-1].detach().clone()))
    try: api.native_query(web,None,banks,query)
    finally: handle.remove()
    require(len(mixtures)==1,"Missing frozen mixture")
    residuals=[]
    def record(_,args,out):
        v=out[0] if isinstance(out,tuple) else out
        residuals.append(v[:,-1].detach().clone())
    hook=base.model.layers[6].register_forward_hook(record)
    try:
        # Within each twin, ordinary reset-query residuals are identical. Explicitly subtract both captures.
        base(input_ids=torch.cat((histories,query),dim=1),use_cache=False)
        base(input_ids=query,use_cache=False)
    finally: hook.remove()
    require(len(residuals)==2,"Missing intact/reset first-block residual")
    x=mixtures[0]
    y=residuals[0]-residuals[1]
    left,rcv=principal_directions(x[::2]-x[1::2])
    right,src=principal_directions(y[::2]-y[1::2])
    return left,right,dict(input=rcv,output=src)


def evidence(logits,rows):
    require(len(rows)==len(logits) and len(rows)%2==0 and logits.ndim==2 and torch.isfinite(logits).all(),
            "Invalid native training logits")
    z=logits.double()
    true=torch.tensor([r["cue_id"] for r in rows])
    targets=torch.tensor([r["candidates"] for r in rows])
    ids=torch.arange(len(rows))
    other=ids^1
    lse=z.logsumexp(1)
    cue=z[ids,true]
    foil=z[ids,true[other]]
    margin=.5*((cue-foil)-(z[other,true]-z[other,true[other]]))
    ce=lse-cue
    ranked=z.gather(1,targets)
    winners=z.argmax(1)
    top=targets.gather(1,ranked.argmax(1,keepdim=True)).flatten()
    records=[]
    for i,row in enumerate(rows):
        j=i^1
        records.append(dict(trial_id=row["trial_id"],context_id=row["context_id"],lane=row["lane"],cue_id=row["cue_id"],
                            donor_trial_id=rows[j]["trial_id"],scores=ranked[i].tolist(),logsumexp=float(lse[i]),
                            winner=int(winners[i]),candidate_winner=int(top[i]),true_logit=float(cue[i]),
                            foil_logit=float(foil[i]),own_ce=float(ce[i]),
                            swapped_ce=float(lse[j]-z[j,true[i]]),paired_margin=float(margin[i])))
    return float(ce.mean()),float(F.softplus(1.-margin).mean()),records


def language_kl(teacher,student):
    pt=teacher.double().log_softmax(-1)
    ps=student.double().log_softmax(-1)
    return float((pt.exp()*(pt-ps)).sum(-1).mean())


def finite_step(theta,delta,plus,minus,state):
    """One deterministic SPSA probe and Adam step, constrained to a Frobenius ball."""
    first,second,t=state
    t+=1
    g=delta*((plus-minus)/(2*PERTURBATION))
    first=.9*first+.1*g
    second=.999*second+.001*g.square()
    step=(first/(1.-.9**t))/((second/(1.-.999**t)).sqrt()+1e-6)
    new=theta-RATE*step
    new=new*min(1.,THETA_CAP/max(float(new.norm()),1e-15))
    return new,(first,second,t)


def dump_new(path,value):
    with Path(path).open("x",encoding="utf-8",newline="\n") as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write("\n")


def append_records(stream,rows):
    for row in rows: stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    stream.flush()


def choose(losses):
    require(set(losses)==set(TIE_ORDER) and all(math.isfinite(v) for v in losses.values()),"Incomplete selection scores")
    return min(TIE_ORDER,key=lambda n:losses[n])


@torch.inference_mode()
def train_select(base,web,train_rows,dev_rows,language_rows,outdir):
    """Run once on development material and write the selection before final qualification."""
    start=monotonic()
    def budget():
        require(monotonic()-start<PHASE_SECONDS,"Phase B development wall-time budget reached")
    train,dev=split_guard(train_rows,dev_rows,language_rows)
    require(base is web.base and not any(m.training for m in web.modules())
            and not any(p.requires_grad for p in web.parameters()),"Frozen eval model and historical graft required")
    out=Path(outdir)
    out.mkdir(parents=True,exist_ok=True)
    names=("phase_b_updates.jsonl","phase_b_training_scores.jsonl","phase_b_dev_predictions.jsonl","phase_b_selection.json")
    require(not any((out/n).exists() for n in names) and not (out/"private"/"identity.pt").exists()
            and not (out/"private"/"regularized.pt").exists(),"Fresh Phase B destination required")
    (out/"private").mkdir(exist_ok=True)
    seed_before=web.initial_packets.clone()
    train_bank=storage(web,train)
    left,right,basis=fit_basis(base,web,train,train_bank)
    zeros=torch.zeros(RANK,RANK)
    models={key:api.ReadAdapter(key,left,right,zeros) for key in api.NAMES}
    states={key:(torch.zeros_like(zeros),torch.zeros_like(zeros),0) for key in models}
    rng=torch.Generator(device="cpu").manual_seed(SEED)
    initial={k:v.digest() for k,v in models.items()}
    with (out/names[0]).open("x",encoding="utf-8",newline="\n") as updates,(out/names[1]).open(
            "x",encoding="utf-8",newline="\n") as train_scores:
        for step in range(STEPS):
            budget()
            tick=monotonic()
            subset=slice(4*step,4*step+4)
            rows=train[subset]
            qs=torch.tensor([r["query"] for r in rows],dtype=torch.long)
            delta=torch.randint(2,(RANK,RANK),generator=rng).float().mul(2).sub(1)
            probes=[(name,sign,model.coefficients(model.theta+sign*PERTURBATION*delta))
                    for name,model in models.items() for sign in (1,-1)]
            candidates=[p[2] for p in probes]
            native=api.native_ensemble(web,candidates,train_bank[subset],qs)
            language=language_rows[step]
            prompt=torch.tensor([language["tokens"][:language["split"]]],dtype=torch.long)
            teacher=base(input_ids=prompt,use_cache=False).logits[:,-1].clone()
            preserved=api.native_ensemble(web,candidates,torch.zeros_like(train_bank[:1]),prompt)
            values={}
            evidence_rows=[]
            for (name,sign,probe),logits,student in zip(probes,native,preserved,strict=True):
                ce,penalty,details=evidence(logits,rows)
                kl=language_kl(teacher,student)
                l2=float(probe.theta.square().sum())
                total=ce+.25*penalty+.5*kl+.005*l2
                require(math.isfinite(total) and kl>=-1e-9,"Nonfinite native objective")
                values[name,sign]=dict(full_vocab_ce=ce,margin_softplus=penalty,language_kl=kl,
                                       frobenius_squared=l2,objective=total,language_trial=language_rows[step]["trial_id"],
                                       teacher_top1=int(teacher.argmax(-1)),student_top1=int(student.argmax(-1)))
                evidence_rows.extend(dict(r,step=step+1,model=name,sign=sign) for r in details)
            for name,model in models.items():
                new,states[name]=finite_step(model.theta,delta,values[name,1]["objective"],values[name,-1]["objective"],states[name])
                models[name]=model.coefficients(new)
            append_records(train_scores,evidence_rows)
            append_records(updates,[dict(step=step+1,train_trials=[r["trial_id"] for r in rows],
                                         delta=delta.tolist(),seconds=monotonic()-tick,variants={
                                             name:dict(plus=values[name,1],minus=values[name,-1],
                                                       theta_norm=float(m.theta.norm()),digest_after=m.digest())
                                             for name,m in models.items()})])
            budget()
    # Freeze all alternatives before touching selection features. Dev never sets a coefficient.
    termination={name:m.digest() for name,m in models.items()}
    for name,m in models.items(): m.save_private(out/"private"/(name+".pt"))
    all_models={"original":None,**models}
    dev_bank=storage(web,dev)
    query=torch.tensor([r["query"] for r in dev],dtype=torch.long)
    measured=api.native_ensemble(web,[all_models[n] for n in TIE_ORDER],dev_bank,query)
    losses={}
    with (out/names[2]).open("x",encoding="utf-8",newline="\n") as dev_scores:
        for name,logits in zip(TIE_ORDER,measured,strict=True):
            ce,_,entries=evidence(logits,dev)
            losses[name]=ce
            append_records(dev_scores,[dict(r,model=name) for r in entries])
    selected=choose(losses)
    budget()
    require(torch.equal(seed_before,web.initial_packets) and all(models[k].digest()==d for k,d in termination.items())
            and not any(p.requires_grad or p.grad is not None for p in web.parameters()),
            "Observable frozen state changed")
    receipt=dict(training_sha256=digest(train_rows),selection_rows_sha256=digest(dev_rows),
                 language_sha256=digest(language_rows),initial_sha256=initial,trained_sha256=termination,
                 training_lanes=16,selection_lanes=16,steps_per_variant=STEPS,rank_limit=RANK,coefficient_count=RANK**2,
                 basis=basis,seed=SEED,learning_rate=RATE,perturbation=PERTURBATION,frobenius_limit=THETA_CAP,
                 dev_full_vocab_ce=losses,selected=selected,selected_sha256=termination.get(selected),
                 tie_order=list(TIE_ORDER),seconds=monotonic()-start,original_seed_unchanged=True,
                 gradients_in_original_parameters=0)
    dump_new(out/names[3],receipt)
    return all_models[selected],receipt,all_models
