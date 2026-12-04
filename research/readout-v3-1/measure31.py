"""Paired qualification and controlled stress tests, isolated from deployment."""
import time
import torch
import paths31
from ordered25 import unpack_role, features
from mutable26 import generate as legacy
from measure26 import dictionary_key, index
from interface30 import Memory, locate
from reader31 import lookup, generate, mix, Reader
from controller30 import read_rows
from plan30 import cases


def roles(book, plans, seed, markers):
    seen = set()
    for c in plans:
        for x in c["history"]+c["queries"]:
            ids = x["ids"]
            query = not x["value"]
            key = query,tuple(ids)
            if key in seen:
                continue
            seen.add(key)
            yield dict(seed=seed,split=book["split"],query=query,ids=ids,
                       predicted=locate(ids,markers,query),expected=unpack_role(x))


@torch.no_grad()
def build(root, prior, plan, scratch):
    m, old, symbolic = root.empty(),prior.initial(1),{}
    events = []
    for x in plan["history"]:
        ids, delete = x["ids"], bool(x.get("delete"))
        status = m.delete(ids) if delete else m.store(ids)
        events.append([status,m.bank.n,m.bank.facts])
        loc = locate(ids,m.markers,delete)
        if loc is not None:
            key = dictionary_key(ids,loc)
            if delete:
                symbolic.pop(key,None)
            else:
                symbolic[key] = [ids[i] for i in loc[2]]
        if not delete:
            old,_ = prior.commit(old,[ids],[prior.locate(ids,False,scratch)])
    return m,old[0],symbolic,events


def matched(rt,root,net,prior,book,plans,scratch,tick):
    start = time.perf_counter()
    rows,queries,memories,old,receipts,donors = [],[],[],[],[],{}
    for c in plans:
        m, frozen, symbols, events = build(root,prior,c,scratch)
        key = index(book,prior,c)
        receipts.append(dict(**key,writes=events,geometry=m.bank.geometry()))
        for j,query in enumerate(c["queries"]):
            ids = query["ids"]
            loc = locate(ids,m.markers,True)
            ref = symbols.get(dictionary_key(ids,loc))
            rows.append(dict(**key,q=j,query=ids,target=c["targets"][j],symbolic=ref))
            queries.append(ids)
            memories.append(m)
            old.append(frozen)
            if c["task"]=="reverse" and j==0:
                donors[c["group"],c["a"]] = (m,rows[-1])
    built = time.perf_counter()
    tick("built")
    out,steps = generate(rt,net,memories,queries,scratch)
    for row,y,log in zip(rows,out,steps,strict=True):
        row.update(active=y,active_steps=log,abstain=not log[0]["active"])
    score_effects(rt,memories,rows,scratch)
    tick("active")
    read = time.perf_counter()
    out,steps = legacy(rt,queries,prior,old,scratch)
    for row,y,log in zip(rows,out,steps,strict=True):
        row.update(frozen=y,frozen_steps=log)
    tick("frozen")
    done = time.perf_counter()
    unique = list(dict.fromkeys(map(tuple,queries)))
    empty,checks = generate(rt,net,[root]*len(unique),unique,scratch)
    bare,logs = legacy(rt,unique,scratch=scratch)
    if empty!=bare or root.bank.n or any(s["active"] for seq in checks for s in seq):
        raise ValueError("Empty read changed native answer")
    disabled = dict(zip(unique,zip(bare,logs,strict=True),strict=True))
    for row in rows:
        row["zero"],row["zero_steps"] = disabled[tuple(row["query"])]
        row["empty_verified"] = True
    # A real reset of a populated stream. Share its canonical empty bytes.
    cleared = donors[0,0][0].clone()
    if not cleared.bank.n:
        raise AssertionError("Expected populated donor")
    cleared.reset()
    if cleared.dumps()!=root.dumps():
        raise AssertionError("Reset payload differs")
    again,logs = generate(rt,net,[cleared]*len(unique),unique,scratch)
    if again!=empty or any(s["active"] for seq in logs for s in seq):
        raise AssertionError("Reset control differs")
    reset = dict(zip(unique,again,strict=True))
    for row in rows:
        row.update(reset=reset[tuple(row["query"])],reset_verified=True)
    tick("zero")
    return rows,receipts,donors,dict(build_s=built-start,active_s=read-built,
                                    frozen_s=done-read,empty_s=time.perf_counter()-done)


@torch.no_grad()
def language(rt,root,net,book,donors,scratch):
    prompts = [r["ids"] for r in book["language"]]
    qs = [x[:-1] for x in prompts]
    h = torch.stack([f[0] for f in features(rt,qs,scratch)])
    targets = [x[-1] for x in prompts]
    take = [donors[(i%24)//2,i%2] for i in range(len(qs))]
    banks,rows = zip(*take)
    def path(memories):
        r,_,conf,member,_ = lookup(memories,qs,0)
        if isinstance(net,Reader):
            return mix(net,h,r,member,conf)[:4]
        return read_rows(net,h,r,member,conf,0)
    fresh = path([root]*len(qs))[0]
    full,_,_,routed = path(banks)
    r,_,c,member,_ = lookup(banks,[x["query"] for x in rows],0)
    # Force open the relevance gate AND transplant the genuine requested gain.
    # The separate adaptive intervention recomputes alpha on the prose residual.
    gains = torch.tensor([x["active_steps"][0]["alpha"] for x in rows])
    bg = torch.tensor([x["active_steps"][0].get("background",1.) for x in rows])
    forced = bg[:,None]*h+gains[:,None]*r
    if isinstance(net,Reader):
        calibrated,adaptive,_ = net.blend(r,h)
        adaptive = adaptive.flatten()
    else:
        _,adaptive = net(h,r,member,torch.zeros(len(h)))
        calibrated = h+adaptive[:,None]*r
    base = rt.head(h)
    ref = base.double().log_softmax(1)
    def score(z):
        logits = rt.head(z)
        lp = logits.double().log_softmax(1)
        return (-lp[range(len(qs)),targets],(ref.exp()*(ref-lp)).sum(1).clamp_min(0),
                (logits-base).abs().max(1).values,logits.argmax(1))
    clean,carried = score(fresh)[0],score(full)[0]
    loss,kl,peak,top = score(forced)
    other,kl2,_,_ = score(calibrated)
    for i,x in enumerate(prompts):
        yield dict(split=book["split"],seed=root.reader.seed,arm="active",index=i,ids=x,
                   base=float(-ref[i,targets[i]]),fresh=float(clean[i]),full=float(carried[i]),
                   forced=float(loss[i]),kl=float(kl[i]),peak_logit_change=float(peak[i]),
                   force_gain=float(gains[i]),force_background=float(bg[i]),changed_top=bool(top[i]!=base[i].argmax()),
                   calibrated_loss=float(other[i]),calibrated_kl=float(kl2[i]),
                   calibrated_gain=float(adaptive[i]),routed=bool(routed[i]),
                   injected=bool(member[i] and gains[i]>0 and r[i].norm()>0),
                   stress_delta_norm=float((forced[i]-h[i]).norm()),donor_group=(i%24)//2,donor_a=i%2)


def rejections(rt,root,net,book,donors,scratch):
    mem,qs,records = [],[],[]
    for group in book["groups"]:
        j = group["group"]
        source,row = donors[j,0]
        q = row["query"]
        from panels26 import record
        other = record(book,group["J"],group["R"],(),group["variant"]^2)["ids"]
        m = source.clone()
        before = m.bank.packed.clone()
        rejected = m.store(group["invalid"])
        unchanged = torch.equal(m.bank.packed,before)
        def enqueue(name,memory,ids,target=None):
            mem.append(memory)
            qs.append(ids)
            records.append(dict(split=book["split"],seed=root.reader.seed,group=j,kind=name,
                                query=ids,target=target,invalid=group['invalid'],rejection=rejected,bank_unchanged=unchanged))
        enqueue("rejected",m,q)
        enqueue("unrelated",m,other,group["U"])
        enqueue("ambiguous",source,group["ambiguous"])
        enqueue("irrelevant",source,group["irrelevant"])
        missing = record(book,group["K"],group["T"],(),group["variant"])["ids"]
        enqueue("wrong_relation",source,missing)
        repaired = m.clone()
        new = record(book,group["K"],group["R"],group["A"],group["variant"])
        restore = repaired.store(new["ids"])
        enqueue("recovered",repaired,q,group["A"])
        records[-1]["restore"] = restore
    out,steps = generate(rt,net,mem,qs,scratch)
    for row,y,trace in zip(records,out,steps,strict=True):
        row.update(active=y,active_steps=trace,abstain=not trace[0]["active"])
    return records


@torch.no_grad()
def score_effects(rt, memories, rows, scratch):
    """Post-generation audit on actual paths. Never feed targets into generate()."""
    items = [(i,p) for i,row in enumerate(rows) if row["target"]
             for p in range(min(len(row["active"]),len(row["target"])))]
    for k in range(0,len(items),32):
        group = items[k:k+32]
        h = torch.stack([scratch.query[tuple(rows[i]["query"]+rows[i]["active"][:p])][0]
                         for i,p in group])
        reads = torch.stack([memories[i].read(rows[i]["query"],p)[0] for i,p in group])
        steps = [rows[i]["active_steps"][p] for i,p in group]
        gain = torch.tensor([s["g"] for s in steps])*torch.tensor([s["alpha"] for s in steps])
        targets = [rows[i]["target"][p] for i,p in group]
        ref = rt.head(h)
        bg = torch.tensor([s.get("background",1.) for s in steps])
        out = rt.head(bg[:,None]*h+gain[:,None]*reads)
        for name,scores in (("base",ref),("native",out)):
            lp = scores.log_softmax(1)
            for j,(step,t) in enumerate(zip(steps,targets,strict=True)):
                step[name+"_target_logit"] = float(scores[j,t])
                step[name+"_target_nll"] = float(-lp[j,t])
                step[name+"_target_rank"] = 1+int((scores[j]>scores[j,t]).sum())
