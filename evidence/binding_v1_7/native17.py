"""Sealed native comparisons. All model-facing functions receive token prompts, a bank and a fixed interface."""
from collections import defaultdict
from itertools import chain
import json
from pathlib import Path
import time
import torch

NAMES=("historical","novelty","plain","delta","projection_only","writer_only","combined")
ARMS=("own","swapped","zero","reset")
FORMS={"single":("single","single_donor"),"crossed":("A","C")}
DELAYS=(2,8,32)
TOKEN_BUDGET=144

def append(stream,entry):
    stream.write(json.dumps(entry,separators=(",",":"),allow_nan=False)+"\n")
    stream.flush()

def compact(z,candidates):
    z=z.flatten().float()
    scores=z[candidates]
    return {"c":candidates[int(scores.argmax())],"v":int(z.argmax()),
            "logsumexp":float(z.logsumexp(0)),"scores":scores.tolist()}

def groups(jobs):
    buckets=defaultdict(list)
    for job in jobs:
        buckets[len(job["ids"])].append(job)
    for length,bucket in buckets.items():
        if length<=0:raise ValueError("Empty native input")
        step=max(1,min(24,TOKEN_BUDGET//length))
        for start in range(0,len(bucket),step): yield bucket[start:start+step]

def plain_batch(base,jobs):
    from retention import last_position_head
    out={}
    with last_position_head(base):
        for batch in groups(jobs):
            z=base(input_ids=torch.tensor([b["ids"] for b in batch]),use_cache=False).logits[:,-1]
            for row,vec in zip(batch,z,strict=True):out[row["id"]]=compact(vec,row["candidates"])
    return out

def web_batch(web,configs,jobs,query,restore=False):
    import bridge17
    out={}
    for batch in groups(jobs):
        zs=bridge17.batch_run(web,torch.stack([j["bank"] for j in batch]),
                 torch.tensor([j["ids"] for j in batch]),[configs[j["cfg"]] for j in batch],query=query,
                 restore=torch.stack([j["restore"] for j in batch]) if restore else None)
        for i,j in enumerate(batch):
            if query:
                out[j["id"]]=(compact(zs["logits"][i],j["candidates"]),zs["injection"][i].detach().clone().reshape(-1))
            else:out[j["id"]]=zs["bank"][i].detach().clone()
    return out

def acquire(web,configs,ctx,forms):
    seed=web.initial_packets.reshape(-1,*web.initial_packets.shape[-2:])[0]
    states={(n,f):seed for n in configs for f in forms}
    count=len(ctx["form"][forms[0]]["histories"])
    for step in range(count):
        states=web_batch(web,configs,[dict(id=(n,f),cfg=n,bank=b,
            ids=ctx["form"][f]["histories"][step]) for (n,f),b in states.items()],False)
    return states

def continuation(web,configs,states,chunk):
    return web_batch(web,configs,[dict(id=(n,f),cfg=n,bank=b,ids=chunk) for (n,f),b in states.items()],False)

def intact_controls(base,panels,dest):
    jobs=[]; bare_jobs=[]; descriptions={}
    for p in panels:
        for ctx in p["contexts"]:
            rep=ctx["replicate"];c=ctx["context_id"]
            for tier,forms in FORMS.items():
                for f in forms:
                    row=ctx["form"][f]
                    for q,ids in enumerate(ctx["queries"][:1 if tier=="single" else 2]):
                        k=rep,c,tier,f,q
                        jobs.append(dict(id=k,ids=list(chain.from_iterable(row["histories"]))+ids,candidates=p["candidates"]))
                        if tier=="crossed" and f=="A":bare_jobs.append(dict(id=(rep,c,q),ids=ids,candidates=p["candidates"]))
                        descriptions[k]=dict(replicate=rep,context=c,tier=tier,assignment=f,query=q,
                            candidates=p["candidates"],target=row["answers"][q],foil=ctx["form"][forms[1-forms.index(f)]]["answers"][q])
    full=plain_batch(base,jobs); bare=plain_batch(base,bare_jobs)
    with (dest/"competence.jsonl").open("x",encoding="utf8",newline="\n") as sink:
        for k,d in descriptions.items():
            append(sink,dict(**d,intact=full[k],untouched_reset=bare[k[0],k[1],k[4]]))
    return full,bare

def observe(web,base,configs,chosen,ctx,book,tier,delay,kind,banks,history_delay,native_sink,base_sink,constants,competence):
    forms=FORMS[tier]
    queries=ctx["queries"][:1 if tier=="single" else 2]
    seed=web.initial_packets.reshape(-1,*web.initial_packets.shape[-2:])[0]
    jobs=[dict(id=(n,f,q),cfg=n,bank=b,ids=ids,candidates=book)
          for (n,f),b in banks.items() for q,ids in enumerate(queries)]
    natural=web_batch(web,configs,jobs,True)
    missing=[dict(id=(n,q,arm),cfg=n,bank=(torch.zeros_like(seed) if arm=="zero" else seed),ids=ids,candidates=book)
             for n in configs for q,ids in enumerate(queries) for arm in ("zero","reset") if (n,q,arm) not in constants]
    constants.update(web_batch(web,configs,missing,True))
    restoration=web_batch(web,configs,[dict(id=(f,q),cfg=chosen,bank=banks[chosen,forms[1-i]],ids=ids,
             candidates=book,restore=natural[chosen,f,q][1]) for i,f in enumerate(forms)
             for q,ids in enumerate(queries)],True,True)
    baseline={}
    for i,f in enumerate(forms):
        history=list(chain.from_iterable(ctx["form"][f]["histories"]))+history_delay
        for q,ids in enumerate(queries):baseline[f,q]=history+ids
    rep,c=ctx["replicate"],ctx["context_id"]
    full,bare=competence
    plain=({(f,q):full[rep,c,tier,f,q] for f,q in baseline} if delay==0 else
           plain_batch(base,[dict(id=k,ids=v,candidates=book) for k,v in baseline.items()]))
    for i,f in enumerate(forms):
        donor=forms[1-i]
        for q in range(len(queries)):
            meta=dict(replicate=ctx["replicate"],context=ctx["context_id"],tier=tier,delay=delay,condition=kind,
                      assignment=f,query=q,candidates=book,target=ctx["form"][f]["answers"][q],
                      foil=ctx["form"][donor]["answers"][q])
            append(base_sink,dict(**meta,intact=plain[f,q],untouched_reset=bare[rep,c,q]))
            for n in configs:
                score,injection=natural[n,f,q]
                donor_score,di=natural[n,donor,q]
                arms=dict(own=score,swapped=donor_score,zero=constants[n,q,"zero"][0],reset=constants[n,q,"reset"][0])
                if n==chosen:arms["donor_restore_recipient"]=restoration[f,q][0]
                append(native_sink,dict(**meta,model=n,arms=arms,
                    donor_bank_distance=float((banks[n,f]-banks[n,donor]).norm()),
                    donor_read_distance=float((injection-di).norm())))

def language_run(web,base,configs,selected,rows,sink):
    from retention import last_position_head
    import bridge17
    seed=web.initial_packets.reshape(-1,*web.initial_packets.shape[-2:])[0]
    names=list(dict.fromkeys(["historical",selected]))
    for form in ("intact","reset"):
        jobs=[dict(id=i,ids=r["tokens"][: -1] if form=="intact" else r["tokens"][r["split"]:-1],
                   target=r["tokens"][-1]) for i,r in enumerate(rows)]
        for group in groups(jobs):
            ids=torch.tensor([g["ids"] for g in group])
            with last_position_head(base): teacher=base(input_ids=ids,use_cache=False).logits[:,-1]
            n=len(group)
            student=bridge17.batch_run(web,seed.expand(n*len(names),-1,-1),ids.repeat(len(names),1),
                                       [configs[k] for k in names for _ in group],query=True)["logits"]
            for i,g in enumerate(group):
                def score(z):
                    z=z.float()
                    return dict(v=int(z.argmax()),target_logit=float(z[g["target"]]),logsumexp=float(z.logsumexp(0)))
                append(sink,dict(index=g["id"],form=form,target=g["target"],untouched=score(teacher[i]),
                                 models={k:score(student[j*n+i]) for j,k in enumerate(names)}))

@torch.inference_mode()
def run(base,web,panels,configs,receipt,rows,dest):
    chosen=receipt["selected"]
    if set(configs)!=set(NAMES) or chosen not in configs: raise ValueError("Unregistered configurations")
    allowed=receipt["tier"]
    if allowed not in ("single","crossed","delays"):raise ValueError("Unknown licensed tier")
    tick=time.monotonic()
    competence=intact_controls(base,panels,dest)
    with (dest/"language.jsonl").open("x",encoding="utf8",newline="\n") as sink:
        language_run(web,base,configs,chosen,rows,sink)
    with (dest/"native.jsonl").open("x",encoding="utf8",newline="\n") as raw,(dest/"context.jsonl").open("x",encoding="utf8",newline="\n") as plain:
        for tier in (("single",) if allowed=="single" else ("single","crossed")):
            # Finish immediate endpoints for both replications before any long-delay work.
            cache=[]
            for p in panels:
                for ctx in p["contexts"]:
                    constants={}
                    forms=FORMS[tier]
                    banks=acquire(web,configs,ctx,forms)
                    observe(web,base,configs,chosen,ctx,p["candidates"],tier,0,"immediate",banks,[],raw,plain,constants,competence)
                    print(json.dumps(dict(stage="native_context",tier=tier,panel=ctx["replicate"],context=ctx["context_id"],seconds=time.monotonic()-tick)),flush=True)
                    cache.append((ctx,p["candidates"],banks,constants))
            if tier!="crossed" or allowed!="delays": continue
            # Delay qualification tests the selected model alongside the historical and plain recurrence.
            comp={n:configs[n] for n in dict.fromkeys([chosen,"historical","plain"])}
            for ctx,book,banks,constants in cache:
                states={k:v for k,v in banks.items() if k[0] in comp}
                history=[]
                for step,chunk in enumerate(ctx["unrelated"],1):
                    if step in DELAYS:
                        alt=ctx["competing"][str(step)]
                        fork=continuation(web,comp,states,alt)
                        observe(web,base,comp,chosen,ctx,book,tier,step,"competing",fork,history+alt,raw,plain,constants,competence)
                    states=continuation(web,comp,states,chunk)
                    history+=chunk
                    if step in DELAYS:
                        observe(web,base,comp,chosen,ctx,book,tier,step,"unrelated",states,history,raw,plain,constants,competence)
