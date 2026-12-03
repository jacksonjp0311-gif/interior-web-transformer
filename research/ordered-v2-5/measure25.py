"""Matched paired evaluation. Predictions are complete before scoring labels are used."""
from collections import defaultdict
import json
import time

import torch

import paths25
from geometry24 import row_directions
from ordered25 import Interface, Scratch, generate, features, unpack_role, BATCH
from qualification21 import paired

SEEDS = (201,202)
ARMS = ("shared","partitioned","v24")


def emit(log,**row):
    log.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")


def locate(model,record,query,scratch,dev):
    if model.mode=="oracle":
        if not dev:
            raise ValueError("Oracle prohibited on qualification")
        return unpack_role(record)
    return model.locate(record["ids"],query,scratch)


def unique_roles(book,model,scratch,log):
    # Labels are used for this audit separately from predictions.
    pairs = [(False,c) for c in book["competitors"]]
    for g in book["groups"]:
        pairs.append((True,g["absent"]))
        for v in g["variants"]:
            pairs.extend((True,q) for q in v["questions"])
            pairs.extend((False,x) for records in v["facts"].values() for x in records)
    seen,score = {},{False:[],True:[]}
    for query,record in pairs:
        key = query,tuple(record["ids"])
        expected = unpack_role(record)
        if key in seen:
            if seen[key]!=expected:
                raise ValueError("Ambiguous training grammar")
            continue
        seen[key] = expected
        got = model.locate(record["ids"],query,scratch)
        emit(log,split=book["split"],seed=model.reader.seed,query=query,ids=key[1],
             predicted=got,expected=expected)
        score[query].append(got==expected)
    return all(sum(s)>=.95*len(s) for s in score.values())


def plan(book,dev):
    for g in book["groups"]:
        for v in ([g["group"]%8] if dev else range(8)):
            for a in (0,1):
                yield g,v,a


@torch.no_grad()
def write_batch(model,state,records,scratch,dev):
    traces = []
    for i in range(0,len(records),BATCH):
        batch = records[i:i+BATCH]
        ids = [r["ids"] for r in batch]
        x = state[i:i+BATCH]
        if model.legacy:
            k,ctx = map(torch.stack,zip(*scratch.lexical(ids)))
            v = row_directions(model.rt,[t[-1] for t in ids])
            x = model.reader.write(x,k,v,ctx)
            u = [[z.clone()] for z in model.reader.address(k)]
        else:
            loc = [locate(model,r,False,scratch,dev) for r in batch]
            x,u = model.commit(x,ids,loc)
        state[i:i+BATCH] = x
        traces.extend(u)
    return traces


@torch.no_grad()
def disabled(rt,book,scratch,dev):
    # Unchanged greedy generation for zero/reset. The zero residual is checked
    # independently at every actual prefix for each model family.
    qs = list(dict.fromkeys(tuple(q["ids"]) for g,v,_ in plan(book,dev)
                            for q in g["variants"][v]["questions"]))
    gen,ev = generate(rt,qs,scratch=scratch)
    return {q:(y,evs) for q,y,evs in zip(qs,gen,ev,strict=True)}


@torch.no_grad()
def verify_zero(model,book,zero,scratch,dev):
    unique = {}
    for g,v,a in plan(book,dev):
        for q in g["variants"][v]["questions"]:
            unique[tuple(q["ids"])] = q
    for p in range(4):
        qs = list(unique)
        for start in range(0,len(qs),BATCH):
            part = qs[start:start+BATCH]
            f = scratch.residuals([q+tuple(zero[q][0][:p]) for q in part])
            h,k = map(torch.stack,zip(*f))
            roles = None if model.legacy else [locate(model,unique[q],True,scratch,dev) for q in part]
            z,r,*_ = model.read(model.initial(len(part)),part,roles,p,h,k)
            if not torch.equal(h,z) or r.count_nonzero():
                raise ValueError("Disabled and zero diverged")
    return len(unique)*4


def strip_addresses(steps,trace):
    for p,step in enumerate(steps):
        u = step.pop("address")
        step["alignment"] = None if u is None or p>=len(trace) else float(u.double()@trace[p].double())


@torch.no_grad()
def trials(model,arm,book,scratch,zero,log,dev=False):
    if (book["split"]=="dev")!=dev or (not dev and model.mode!="learned"):
        raise ValueError("Development policy violation")
    began = time.monotonic()
    plans = list(plan(book,dev))
    nzero = verify_zero(model,book,zero,scratch,dev)
    results = []
    for n in (1,2):
        state = model.initial(len(plans))
        original = [{} for _ in plans]
        traces = [[] for _ in plans]
        for pos in range(n):
            idx = [[q for q in g["order"] if q<n][pos] for g,_,_ in plans]
            records = [g["variants"][v]["facts"][str(a)][q] for (g,v,a),q in zip(plans,idx,strict=True)]
            update = write_batch(model,state,records,scratch,dev)
            for i,(q,u) in enumerate(zip(idx,update,strict=True)):
                original[i][q] = u
                traces[i].extend(u)
        queries,meta,states = [],[],[]
        for d in range(33):
            if d:
                records = [book["competitors"][g["delay_order"][d-1]] for g,v,a in plans]
                if model.legacy:
                    scratch.lexical([r["ids"] for r in records])
                update = write_batch(model,state,records,scratch,dev)
                for trace,u in zip(traces,update,strict=True):
                    trace.extend(u)
            if d not in ((0,32) if dev else (0,2,8,32)):
                continue
            states.append(state.repeat_interleave(n,0))
            for i,(g,v,a) in enumerate(plans):
                stats = None
                if not model.legacy:
                    stats = model.core.stats(torch.stack(traces[i]) if traces[i] else torch.empty(0,62))
                for q in range(n):
                    queries.append(g["variants"][v]["questions"][q])
                    meta.append((i,g,v,a,q,d,stats))
        ids = [q["ids"] for q in queries]
        roles = None if model.legacy else [locate(model,q,True,scratch,dev) for q in queries]
        predicted,events = generate(model.rt,ids,model,torch.cat(states),roles,scratch)
        del states
        for (i,g,v,a,q,d,stats),x,y,steps in zip(meta,ids,predicted,events,strict=True):
            strip_addresses(steps,original[i][q])
            target = g["values"][q^a]
            row = dict(split=book["split"],seed=model.reader.seed,arm=arm,group=g["group"],
                       variant=v,facts=n,delay=d,a=a,q=q,target=target,generated=y,
                       zero=zero[tuple(x)][0],steps=steps,geometry=stats)
            emit(log,**row)
            results.append(row)
        log.flush()
    return results,dict(seconds=time.monotonic()-began,rows=len(results),zero_prefixes=nzero,
                        state_bytes=model.size,cursor_bytes=0 if model.legacy else 1)


@torch.no_grad()
def language(model,arm,book,scratch,log):
    prompts = book["language"]
    qs = [item["ids"][:-1] for item in prompts]
    f = features(model.rt,qs,scratch)
    h,k = map(torch.stack,zip(*f))
    roles = None if model.legacy else [model.locate(x,True,scratch) for x in qs]
    state = model.initial(len(qs))
    a,*_ = model.read(state,qs,roles,0,h,k)
    if not torch.equal(a,h):
        raise ValueError("Language zero control failed")
    for pos in range(2):
        batch = []
        for i in range(len(qs)):
            g = book["groups"][i%len(book["groups"])]
            batch.append(g["variants"][i%8]["facts"]["0"][g["order"][pos]])
        write_batch(model,state,batch,scratch,False)
    z,_,_,confidence,_ = model.read(state,qs,roles,0,h,k)
    def losses(x):
        return -model.rt.head(x).log_softmax(1)[range(len(x)),[p["ids"][-1] for p in prompts]].double()
    base = losses(h)
    fresh = losses(a)
    full = losses(z)
    for i in range(len(qs)):
        emit(log,split=book["split"],arm=arm,seed=model.reader.seed,index=i,base=float(base[i]),
             fresh=float(fresh[i]),full=float(full[i]),zero=float(fresh[i]-base[i]),
             carried=float(full[i]-base[i]),routed=bool(confidence is None or confidence[i]>0))
    return {mode:paired((x-base).tolist()) for mode,x in (("zero",fresh),("carried",full))}


def language_pass(results):
    return all(v["ci95"][1]<=.25 for v in results.values())


def selection(rows,langs):
    """One common choice by preservation, weakest delayed binding, mean exact, then shared."""
    scores = {}
    for arm in ARMS[:2]:
        chosen = [r for r in rows if r["arm"]==arm]
        pair = defaultdict(list)
        for r in chosen:
            if r["facts"]==2 and r["delay"]==32:
                pair[r["seed"],r["group"],r["a"]].append(r["generated"]==r["target"])
        byseed = [sum(all(v) for k,v in pair.items() if k[0]==s)/32 for s in SEEDS]
        scores[arm] = [all(language_pass(langs[f"dev/{s}/{arm}"]) for s in SEEDS),min(byseed),
                       sum(r["generated"]==r["target"] for r in chosen)/len(chosen),arm=="shared"]
    return max(scores,key=scores.get),scores


def gates(rows,lang):
    twins = defaultdict(dict)
    for r in rows:
        key = (r["facts"],r["delay"],r["variant"],r["group"])
        twins[key][r["a"],r["q"]] = r
    cells = defaultdict(dict)
    for (n,d,v,g),lane in twins.items():
        if len(lane)!=2*n:
            raise ValueError("Incomplete reciprocal set")
        hits = {(a,q):int(r["generated"]==r["target"]) for (a,q),r in lane.items()}
        own = sum(hits.values())/(2*n)
        swap = sum(lane[1-a,q]["generated"]==r["target"] for (a,q),r in lane.items())/(2*n)
        zero = sum(r["zero"]==r["target"] for r in lane.values())/(2*n)
        joint = sum(all(hits[a,q] for q in range(n)) for a in (0,1))/2
        cells[n,d,v][g] = (own,own-swap,own-zero,joint,len(lane[0,0]["target"]))
    if len(cells)!=64 or any(len(x)!=12 for x in cells.values()):
        raise ValueError("Incomplete grid")
    results = {}
    for (n,d,v),items in cells.items():
        basic = {k:paired([r[j] for r in items.values()]) for j,k in enumerate(("exact","swap_gain","zero_gain","joint"))}
        if d:
            basic["retention"] = paired([r[0]-.8*cells[n,0,v][g][0] for g,r in items.items()])
        basic["pass"] = (basic["exact"]["mean"]>=(.65 if d else .8)
            and min(basic[k]["ci95"][0] for k in ("swap_gain","zero_gain"))>0
            and (n==1 or basic["joint"]["mean"]>=.8)
            and (not d or basic["retention"]["ci95"][0]>=-1e-12))
        results[f"{n}/{d}/{v}"] = basic
    lengths = {}
    length_ok = True
    for n in (1,2):
        for d in (0,2,8,32):
            for size in range(1,5):
                values = [sum(cells[n,d,v][g][0] for v in range(8))/8
                          for g,r in cells[n,d,0].items() if r[-1]==size]
                if len(values)!=3:
                    raise ValueError("Lengths must be balanced")
                lengths[f"{n}/{d}/{size}"] = paired(values)
                length_ok &= lengths[f"{n}/{d}/{size}"]["mean"]>=(.65 if d else .8)
    passed = bool(all(r["pass"] for r in results.values()) and length_ok and language_pass(lang))
    return passed,dict(cells=results,lengths=lengths,language=lang)
