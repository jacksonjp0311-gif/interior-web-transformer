"""Prespecified references, absence diagnostics and conditional challenge set."""
import time

import torch

import paths25
from deploy20 import _pack_replay, _unpack_replay
from ordered25 import generate, Stream
from measure25 import emit, write_batch, strip_addresses


@torch.no_grad()
def references(rt,book,log,byte_limit):
    # Prefixes are historical text only in these two expressly separate references.
    cases = []
    for group,delay in [(j,0) for j in range(4)]+[(0,32)]:
        g = book["groups"][group]
        v = (group*3+(book["split"]=="B")*4)%8
        variant = g["variants"][v]
        for a in (0,1):
            history = [variant["facts"][str(a)][k]["ids"] for k in g["order"]]
            history.extend(book["competitors"][i]["ids"] for i in g["delay_order"][:delay])
            ring = _pack_replay(history,byte_limit)
            replay = _unpack_replay(ring)
            intact = sum(history,[])
            if ring.nbytes!=byte_limit or replay!=intact:
                raise ValueError("Replay payload differs")
            for q in (0,1):
                prompt = variant["questions"][q]["ids"]
                cases.append((group,delay,v,a,q,intact+prompt,replay+prompt,len(intact)))
    start = time.monotonic()
    # One actual frozen forward per distinct prefix, shared only after equality.
    result = [[] for _ in cases]
    for p in range(4):
        prefixes = [tuple(row[5]+out) for row,out in zip(cases,result,strict=True)]
        if any(tuple(row[6]+out)!=x for row,out,x in zip(cases,result,prefixes,strict=True)):
            raise ValueError("Replay continuation mismatch")
        unique = list(dict.fromkeys(prefixes))
        scores = rt.native(unique)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite reference")
        tokens = dict(zip(unique,scores.argmax(1).tolist(),strict=True))
        for x,out in zip(prefixes,result,strict=True):
            out.append(tokens[x])
    for row,out in zip(cases,result,strict=True):
        j,d,v,a,q,_,_,size = row
        emit(log,split=book["split"],group=j,variant=v,facts=2,delay=d,a=a,q=q,
             target=book["groups"][j]["values"][a^q],intact=out,replay=out,
             history_bytes=4*size,ring_bytes=byte_limit)
    log.flush()
    return dict(seconds=time.monotonic()-start,rows=len(cases),shared_equal_prefixes=True)


@torch.no_grad()
def absent(model,arm,book,scratch,log):
    groups = book["groups"]
    state = model.initial(len(groups))
    queries = [g["absent"]["ids"] for g in groups]
    for pos in range(2):
        write_batch(model,state,[g["variants"][0]["facts"]["0"][g["order"][pos]] for g in groups],scratch,False)
    for d in range(33):
        if d:
            write_batch(model,state,[book["competitors"][g["delay_order"][d-1]] for g in groups],scratch,False)
        if d in (0,32):
            pred,events = generate(model.rt,queries,model,state,scratch=scratch)
            no_bank,_ = generate(model.rt,queries,scratch=scratch,diagnostics=False)
            for j,steps in enumerate(events):
                strip_addresses(steps,[])
                emit(log,split=book["split"],seed=model.reader.seed,arm=arm,group=j,delay=d,
                     generated=pred[j],zero=no_bank[j],steps=steps)


@torch.no_grad()
def timing(model,book):
    g = book["groups"][1]
    v = g["variants"][7]
    start = time.monotonic()
    stream = Stream(model)
    for q in g["order"]:
        stream.store(v["facts"]["0"][q]["ids"])
    stored = time.monotonic()
    before = stream.bank.clone()
    out = [stream.recall(v["questions"][q]["ids"]) for q in (0,1,0)]
    end = time.monotonic()
    if out[0]!=out[2] or not torch.equal(before,stream.bank):
        raise ValueError("Unrelated query leaked state")
    return dict(group=1,variant=7,assignment=0,seed=model.reader.seed,order=[0,1,0],generated=out,
                store_seconds=stored-start,three_query_seconds=end-stored,state_bytes=model.size,
                cursor_reset=True,unchanged_bank=True)


def challenge_cases(book):
    """Separate fresh extra panels only. Targets stay outside the generation API."""
    for g in book["groups"]:
        v = g["variants"][g["group"]%8]
        pair = v["facts"]["0"]
        q0,q1 = v["questions"]
        for n in (1,2,4,8,16,32):
            facts = pair[:n]+[book["competitors"][i] for i in g["delay_order"][:max(0,n-2)]]
            for q in range(min(n,2)):
                yield g,"capacity"+str(n),facts,v["questions"][q],q,g["values"][q]
        second = g["other"]
        for q,query in enumerate((q0,second["question"])):
            yield g,"relations",pair+[second["fact"]],query,q,g["values"][q]
        replacement = v["facts"]["1"][0]
        for label,facts in (("revision",pair+[replacement]),("contradiction",pair+[replacement,pair[0]])):
            for q,query in enumerate((q0,q1)):
                target = g["values"][1 if label=="revision" else q]
                yield g,label,facts,query,q,target
        yield g,"absent",pair,g["absent"],0,None


@torch.no_grad()
def challenge(model,book,scratch,log):
    cases = list(challenge_cases(book))
    state = model.initial(len(cases))
    traces = [[] for _ in cases]
    for p in range(max(len(row[2]) for row in cases)):
        ix = [i for i,row in enumerate(cases) if p<len(row[2])]
        s = state[ix]
        us = write_batch(model,s,[cases[i][2][p] for i in ix],scratch,False)
        state[ix] = s
        for i,u in zip(ix,us,strict=True):
            traces[i].extend(u)
    out,events = generate(model.rt,[row[3]["ids"] for row in cases],model,state,scratch=scratch)
    for row,y,steps,us in zip(cases,out,events,traces,strict=True):
        g,task,history,_,q,target = row
        strip_addresses(steps,[])
        emit(log,split=book["split"],seed=model.reader.seed,group=g["group"],task=task,
             n=len(history),q=q,target=target,generated=y,steps=steps,
             geometry=model.core.stats(torch.stack(us) if us else torch.empty(0,62)))
    log.flush()
    return len(cases)
