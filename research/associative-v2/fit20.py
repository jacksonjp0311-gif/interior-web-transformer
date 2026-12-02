"""Finite development curriculum. All optimizer targets come from the training book."""
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from memory20 import Features, KINDS, Memory, SEEDS, features, write_features

STEPS=64
LEARNING_RATE=.003
GROUP_BATCH=2
TERMS={"ce":1., "teacher_kl":.15, "donor_hinge":.4, "binding_hinge":.25,
       "key_confusion":.05, "collateral":.1, "retention":.2, "language":.5}


def fresh(path,obj):
    with Path(path).open("x",encoding="utf-8",newline="\n") as out:
        json.dump(obj,out,allow_nan=False,indent=2);out.write("\n")


def emit(out,obj):
    out.write(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")
    out.flush()


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def order(g,count):
    return [i for i in g.get("order",range(count)) if i<count]


def true_value(g,assignment,key):
    return g["values"][key^assignment] if key<2 else g["values"][key]


class TrainingCache:
    """Offline memoization of deterministic frozen forwards, outside the deployed model."""
    def __init__(self,runtime):
        self.runtime=runtime
        self.features_by_chunk={}; self.write_by_chunk={}
        self.intact_logp={}

    def prefetch(self,chunks,writing=False):
        cache=self.write_by_chunk if writing else self.features_by_chunk
        missing=list(dict.fromkeys(tuple(c) for c in chunks if tuple(c) not in cache))
        if missing:
            batch=(write_features if writing else features)(self.runtime,missing)
            for i,seq in enumerate(missing):
                cache[seq]=tuple(t[i].clone() for t in (batch.key,batch.value,batch.context))

    def get(self,chunks,writing=False):
        cache=self.write_by_chunk if writing else self.features_by_chunk
        self.prefetch(chunks,writing)
        return Features(*(torch.stack(col) for col in zip(*(cache[tuple(c)] for c in chunks))))

    def teacher(self,sequences):
        missing=list(dict.fromkeys(tuple(s) for s in sequences if tuple(s) not in self.intact_logp))
        if missing:
            with torch.no_grad():
                rows=self.runtime.native(missing).float().log_softmax(-1)
            for k,v in zip(missing,rows,strict=True):
                self.intact_logp[k]=v.detach().clone()
        return torch.stack([self.intact_logp[tuple(s)] for s in sequences])


def paired_groups(book,seed,step):
    # A single shuffled group order repeats only after the complete training set.
    groups=book["groups"]; start=(step-1)*GROUP_BATCH
    out=[]
    for pos in range(start,start+GROUP_BATCH):
        seq=list(range(len(groups)))
        random.Random(20501+seed+pos//len(groups)).shuffle(seq)
        out.append(groups[seq[pos%len(groups)]])
    return out


def gap(logits,y,f):
    i=torch.arange(len(y))
    return logits[i,y]-logits[i,f]


def language_loss(model,cache,state,rows):
    chunks=[r["ids"][:-1] for r in rows]
    current=cache.get(chunks)
    baseline=current.context
    moved=model.query(state[:len(rows)],current.key,baseline)
    with torch.no_grad():
        base=cache.runtime.head(baseline).detach().float().log_softmax(-1)
    out=cache.runtime.head(moved).float().log_softmax(-1)
    target=torch.tensor([r["ids"][-1] for r in rows])
    i=torch.arange(len(rows))
    return F.kl_div(out,base,reduction="batchmean",log_target=True)+F.relu(base[i,target]-out[i,target]).mean()


def optimize_one(model,opt,cache,book,step,tier):
    started=time.monotonic()
    groups=paired_groups(book,model.seed,step)
    nf=1 if tier=="single" else 2
    if tier=="retention" and step%4==0:
        nf=4
    lanes=[(g,a) for g in groups for a in (0,1)]
    state=model.initial(len(lanes))
    coherence=[]; collateral=[]; previous_keys=[]; histories=[[] for _ in lanes]
    for j in range(nf):
        chunks=[g["facts"][str(a)][order(g,nf)[j]] for g,a in lanes]
        fact=cache.get(chunks,writing=True)
        address=model.address(fact.key)
        updated=model.write(state,fact.key,fact.value,fact.context)
        for old in previous_keys:
            coherence.append((old*address).sum(1).square().mean())
            drift=torch.bmm(updated-state,old.unsqueeze(2)).squeeze(-1)
            collateral.append(drift.square().mean())
        previous_keys.append(address);state=updated
        for h,c in zip(histories,chunks,strict=True): h.extend(c)
    immediate=state
    delay=(2,8,32)[(step-49)%3] if tier=="retention" else 0
    schedule=[[g["competing"][j] if step%2 and j==delay-1 else g["unrelated"][j] for g,_ in lanes]
              for j in range(delay)]
    cache.prefetch([c for chunks in schedule for c in chunks],writing=True)
    for chunks in schedule:
        d=cache.get(chunks,writing=True)
        state=model.write(state,d.key,d.value,d.context)
    iq=torch.arange(len(lanes)).repeat_interleave(nf)
    ids=iq.tolist()
    # Here xor 1 changes the independent value assignment within a group, even
    # when the two ordinary query strings are identical. No donor labels change.
    queries=[g["questions"][q] for g,a in lanes for q in range(nf)]
    qfeat=cache.get(queries)
    own_z=model.query(state[iq],qfeat.key,qfeat.context)
    donor_z=model.query(state[iq^1],qfeat.key,qfeat.context)
    own,donor=cache.runtime.head(torch.cat((own_z,donor_z))).float().chunk(2)
    y=torch.tensor([true_value(g,a,q) for g,a in lanes for q in range(nf)])
    foil=torch.tensor([g["values"][1^(a^q)] if q<2 else g["values"][0] for g,a in lanes for q in range(nf)])
    # Intact teachers only supervise the training split. For delay rows they
    # describe the same correctly stored facts without intervening distractors.
    teach=cache.teacher([histories[i]+list(q) for i,q in zip(ids,queries,strict=True)])
    m,md=gap(own,y,foil),gap(donor,y,foil)
    zero=own.new_zeros(())
    changed=(torch.arange(len(y))%nf)<2
    own_logp=own.log_softmax(-1)
    i=torch.arange(len(y))
    terms={"ce":-own_logp[i,y].mean(),
           "teacher_kl":F.kl_div(own_logp,teach,reduction="batchmean",log_target=True),
           "donor_hinge":F.relu(1.-(m-md)[changed]).mean(),
           "key_confusion":torch.stack(coherence).mean() if coherence else zero,
           "collateral":torch.stack(collateral).mean() if collateral else zero,
           "binding_hinge":zero, "retention":zero}
    if nf>=2:
        # The four true-over-foil margins equal the signed binding interaction
        # by construction, irrespective of chronological presentation order.
        quad=m.reshape(len(groups),2,nf)[:,:,:2].mean(dim=(1,2))
        terms["binding_hinge"]=F.relu(1.-quad).mean()
    if delay:
        with torch.no_grad():
            first_z=model.query(immediate[iq],qfeat.key,qfeat.context)
            first_m=gap(cache.runtime.head(first_z),y,foil)
        terms["retention"]=F.relu(first_m-m).mean()
    lang=book["language"]
    terms["language"]=language_loss(model,cache,state,[lang[(step+i)%len(lang)] for i in range(len(groups))])
    loss=sum(TERMS[k]*value for k,value in terms.items())
    if not torch.isfinite(loss):raise ArithmeticError("Nonfinite native objective")
    opt.zero_grad(set_to_none=True);loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    measures={k:float(v.detach()) for k,v in terms.items()}
    observations=[]
    for n in range(len(y)):
        g,a=lanes[ids[n]]; c=g["candidates"]
        observations.append({"group":g["group"],"assignment":a,"query":n%nf,
                "target":int(y[n]),"foil":int(foil[n]),"candidates":c,
                "own_top1":int(own[n].argmax()),"donor_top1":int(donor[n].argmax()),
                "own_log_partition":float(torch.logsumexp(own[n].detach(),0)),
                "own_candidate_logits":own[n,c].detach().tolist(),"donor_candidate_logits":donor[n,c].detach().tolist(),
                "fixed_own_margin":float(m[n].detach()),"fixed_donor_margin":float(md[n].detach())})
    return dict(kind=model.kind,seed=model.seed,step=step,tier=tier,count=nf,delay=delay,
                loss=float(loss.detach()),terms=measures,gradient_norm_before_clipping=float(grad),
                mean_memory_specific_shift=float((own_z-donor_z).detach().norm(dim=1).mean()),
                mean_zero_relative_shift=float((own_z-qfeat.context).detach().norm(dim=1).mean()),
                maximum_state_frobenius=float(state.detach().flatten(1).norm(dim=1).max()),
                seconds=time.monotonic()-started,observations=observations)


def schedule_tier(step,single_pass,crossed_pass):
    if step<=32:return "single"
    if step<=48:
        return "single" if not single_pass and step%2==0 else "crossed"
    if step%4==1 and not single_pass:return "single"
    if step%4==2 and not crossed_pass:return "crossed"
    return "retention"


def label(model):
    return f"{model.kind}.{model.seed}"


def fit(runtime,train_book,dev_book,dest,deadline):
    """Fit only train identities; return and save one immutable development selection."""
    from qualify20 import FeatureCache, evaluate, language_test
    dest=Path(dest)
    if train_book["split"]!="train" or dev_book["split"]!="dev":
        raise ValueError("Expected training and independent development books")
    train_values={v for g in train_book["groups"] for v in g["values"]}
    dev_values={v for g in dev_book["groups"] for v in g["values"]}
    if train_values & dev_values:raise ValueError("Training and development identities overlap")
    dest.mkdir(parents=True,exist_ok=True)
    cache=TrainingCache(runtime);dev_cache=FeatureCache(runtime)
    # Derive dimensions from actual native features. The selected model makes
    # no assumption about a vocabulary ID or label layout.
    cache.prefetch([g["facts"][a][q] for g in train_book["groups"] for a in ("0","1") for q in range(4)],writing=True)
    cache.prefetch([g["questions"][q] for g in train_book["groups"] for q in range(4)]+
                   [x["ids"][:-1] for x in train_book["language"]])
    width=cache.get([train_book["groups"][0]["questions"][0]]).context.shape[-1]
    models={}; opts={}
    for kind in KINDS:
        for seed in SEEDS:
            m=Memory(width,kind,seed)
            models[label(m)]=m;opts[label(m)]=torch.optim.AdamW(m.parameters(),lr=LEARNING_RATE,weight_decay=1e-4)
    single_pass={k:False for k in KINDS}
    crossed_pass={k:False for k in KINDS}
    language={}
    result={"status":"BLOCKED","selected_kind":None,"initial_eligible":False,"full_eligible":False,
            "seeds":list(SEEDS),"checkpoints":{},"ready_for_seal":False}
    votes={}
    logs=("training.jsonl","development.jsonl","fits.jsonl")
    with (dest/logs[0]).open("x",encoding="utf8",newline="\n") as training, \
         (dest/logs[1]).open("x",encoding="utf8",newline="\n") as development, \
         (dest/logs[2]).open("x",encoding="utf8",newline="\n") as fits:
        def assess(step,count,subset,references=False):
            if time.monotonic()>=deadline:raise TimeoutError("Development reserve")
            for m in subset.values():m.eval()
            with torch.no_grad():
                data=evaluate(runtime,subset,dev_book,lambda row:emit(development,row),
                              fact_count=count,delay=0,interference="immediate",
                              tag=f"step{step}",include_references=references,cache=dev_cache)
            cells={name:data["cells"][name] for name in subset}
            emit(fits,{"step":step,"fact_count":count,"cells":data["cells"]})
            for name,cell in cells.items():votes[step,count,name]=cell
        try:
            for step in range(STEPS+1):
                if step:
                    for name,m in models.items():
                        if time.monotonic()>=deadline:raise TimeoutError("Development reserve")
                        m.train()
                        tier=schedule_tier(step,single_pass[m.kind],crossed_pass[m.kind])
                        emit(training,optimize_one(m,opts[name],cache,train_book,step,tier))
                if step in (32,48,64):
                    for name,m in models.items():
                        path=dest/(f"{name}.pt" if step==64 else f"{name}.step{step}.pt")
                        m.save(path)
                        emit(fits,{"step":step,"checkpoint":path.name,"sha256":fingerprint(path)})
                if step in (0,32,64):
                    assess(step,1,models,references=step==64)
                if step==32:
                    for k in KINDS:
                        single_pass[k]=all(votes[step,1,f"{k}.{s}"]["initial_pass"] for s in SEEDS)
                if step==48:
                    assess(step,2,models)
                    for k in KINDS:
                        crossed_pass[k]=all(votes[step,2,f"{k}.{s}"]["initial_pass"] for s in SEEDS)
                if step==64:
                    assess(64,2,models,references=True)
                    language=language_test(runtime,models,dev_book,dev_book["language"],
                                           lambda row:emit(development,row),dev_cache,tag="step64")
                    emit(fits,{"step":64,"language":language})
            # Joint rule across seeds. Prefer a pair passing both immediate gates,
            # then a pair meeting the initial single milestone; break ties by mean own CE.
            candidates=[]
            for i,k in enumerate(KINDS):
                singles=[votes[64,1,f"{k}.{s}"] for s in SEEDS]
                crossed=[votes.get((64,2,f"{k}.{s}"),{}) for s in SEEDS]
                initial=all(c["initial_pass"] for c in singles) and all(language[f"{k}.{s}"]["pass"] for s in SEEDS)
                full=initial and all(c["full_pass"] for c in singles) and all(c.get("full_pass",False) for c in crossed)
                candidates.append((not full,not initial,sum(float(c["mean_own_nll"]) for c in singles)/len(SEEDS),i,k))
            no_full,no_initial,_,_,k=min(candidates)
            result.update(status="HOLD" if no_initial else "PASS",selected_kind=k,ready_for_seal=True,
                          initial_eligible=not no_initial,full_eligible=not no_full,steps_per_fit=64,
                          earlier_single_gates=single_pass,earlier_crossed_gates=crossed_pass,checkpoints={str(s):{"file":f"{k}.{s}.pt","sha256":fingerprint(dest/f"{k}.{s}.pt")}
                                                  for s in SEEDS})
        except TimeoutError:
            result["reason"]="development_budget_incomplete"
    fresh(dest/"selection.json",result)
    return result
