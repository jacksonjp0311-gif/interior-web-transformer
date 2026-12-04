"""Matched harness. All scoring takes place outside deployed generation."""
import time
import torch
import paths32
from influence32 import generate, Influence, digest
from ordered25 import features
from native30 import lookup
from mutable26 import generate as bare
from diagnostic31 import committed
from measure26 import index
from measure31 import roles, matched as old_matched, language as old_language, rejections as old_stress
from termination32 import ordered_cases


def build(root,plans):
    mem,qs,rows,tx=[],[],[],[]
    for c in plans:
        m=root.empty()
        key=dict(group=c["group"],task=c["task"],a=c["a"])
        events=[]
        for x in c["history"]:
            status=(m.delete if x.get("delete") else m.store)(x["ids"])
            events.append([status,m.bank.n,m.bank.facts])
        tx.append(dict(**key,writes=events,geometry=m.bank.geometry()))
        for j,q in enumerate(c["queries"]):
            mem.append(m)
            qs.append(q["ids"])
            rows.append(dict(**key,q=j,query=q["ids"],target=c["targets"][j]))
    return rows,mem,qs,tx


def run(rt,root,net,book,plans,scratch,prior,tick,reference=None):
    start=time.perf_counter()
    if not isinstance(net,Influence):
        rows,tx,donors,cost=old_matched(rt,root,net,prior,book,plans,scratch,tick)
        prose=list(old_language(rt,root,net,book,donors,scratch))
        reject=old_stress(rt,root,net,book,donors,scratch)
    else:
        rows,mem,qs,tx=build(root,plans)
        built=time.perf_counter()
        tick("built")
        for r in rows+tx:
            r.update(split=book["split"],seed=root.reader.seed)
        if tx!=reference[1]:
            raise ValueError("Changed numerical transactions")
        captured={}
        out,steps=generate(rt,net,mem,qs,scratch,captured)
        donors={}
        for i,(r,y,s,old) in enumerate(zip(rows,out,steps,reference[0],strict=True)):
            if not all(old[k]==v for k,v in r.items()):
                raise ValueError("Changed question")
            r.update(active=y,active_steps=s,abstain=not s[0]["active"])
            for field in ("frozen","frozen_steps","symbolic"):
                r[field]=old[field]
            if r["task"]=="reverse" and r["q"]==0:
                donors[r["group"],r["a"]]=mem[i],r,captured[i,0]
        score_effects(rt,captured,rows,scratch)
        tick("active")
        active=time.perf_counter()
        controls(rt,root,net,rows,mem,scratch)
        tick("zero")
        cost=dict(build_s=built-start,active_s=active-built,controls_s=time.perf_counter()-active)
        prose=list(language(rt,root,net,book,donors,scratch))
        reject=rejections(rt,root,net,book,donors,scratch)
    ordered,mem,qs,extra=build(root,list(ordered_cases(book)))
    if any(s[0]!="ok" for r in extra for s in r["writes"]):
        raise ValueError("Failed ordered write")
    for r in extra:
        r.update(split=book["split"],seed=root.reader.seed)
    out,steps=generate(rt,net,mem,qs,scratch)
    for r,y,s in zip(ordered,out,steps,strict=True):
        r.update(active=y,active_steps=s,abstain=not s[0]["active"],split=book["split"],seed=root.reader.seed)
    controls(rt,root,net,ordered,mem,scratch)
    cost["total_with_stress_s"]=time.perf_counter()-start
    return rows,tx,prose,reject,ordered,extra,cost


def controls(rt,root,net,rows,mem,scratch):
    unique=list(dict.fromkeys(tuple(x["query"]) for x in rows))
    cleared=mem[0].clone()
    if not cleared.bank.n:
        raise ValueError("Expected populated control")
    cleared.reset()
    if cleared.dumps()!=root.dumps():
        raise ValueError("Reset payload mismatch")
    disabled,log=bare(rt,unique,scratch=scratch)
    for control in (root,cleared):
        ys,steps=generate(rt,net,[control]*len(unique),unique,scratch)
        if ys!=disabled or any(s["active"] for seq in steps for s in seq):
            raise ValueError("Disabled parity")
    grid=dict(zip(unique,zip(disabled,log,ys,strict=True),strict=True))
    for row in rows:
        row["zero"],row["zero_steps"],row["reset"]=grid[tuple(row["query"])]
        row.update(empty_verified=True,reset_verified=True)


@torch.no_grad()
def language(rt,root,net,book,donors,scratch):
    prompts = [r["ids"] for r in book["language"]]
    qs = [x[:-1] for x in prompts]
    h = torch.stack([f[0] for f in features(rt,qs,scratch)])
    targets = [x[-1] for x in prompts]
    take = [donors[(i%24)//2,i%2] for i in range(len(qs))]
    banks,rows,deltas = zip(*take)
    def path(memories):
        r,_,conf,member,_ = lookup(memories,qs,0)
        on = member & (conf>0)
        delta,t = net.apply(rt,h,r,on)
        return h+delta,on.float(),t,on
    fresh = path([root]*len(qs))[0]
    full,_,_,routed = path(banks)
    r,_,c,member,_ = lookup(banks,[x["query"] for x in rows],0)
    # Force open the relevance gate AND transplant the genuine requested gain.
    # The separate adaptive intervention recomputes alpha on the prose residual.
    gains = torch.tensor([x["active_steps"][0]["alpha"] for x in rows])
    # Transplant the entire realized donor displacement. No recipient
    # normalization, clipping, gate or recalibration is permitted here.
    delta = torch.stack(deltas)
    forced = h+delta
    other_delta,adaptive = net.apply(rt,h,r,member)
    calibrated = h+other_delta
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
                   force_gain=float(gains[i]),force_background=1.,force_sha256=digest(delta[i]),
                   donor_norm=float(delta[i].norm()),changed_top=bool(top[i]!=base[i].argmax()),
                   calibrated_loss=float(other[i]),calibrated_kl=float(kl2[i]),
                   calibrated_gain=float(adaptive[i]),routed=bool(routed[i]),
                   injected=bool(member[i] and gains[i]>0 and r[i].norm()>0),
                   stress_delta_norm=float((forced[i]-h[i]).norm()),donor_group=(i%24)//2,donor_a=i%2)

def rejections(rt,root,net,book,donors,scratch):
    mem,qs,records = [],[],[]
    for group in book["groups"]:
        j = group["group"]
        source,row,_ = donors[j,0]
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
def score_effects(rt, captured, rows, scratch):
    """Post-generation audit on actual paths. Never feed targets into generate()."""
    items = [(i,p) for i,row in enumerate(rows) if row["target"]
             for p in range(min(len(row["active"]),len(row["target"])))]
    for k in range(0,len(items),32):
        group = items[k:k+32]
        h = torch.stack([scratch.query[tuple(rows[i]["query"]+rows[i]["active"][:p])][0]
                         for i,p in group])
        steps = [rows[i]["active_steps"][p] for i,p in group]
        targets = [rows[i]["target"][p] for i,p in group]
        ref = rt.head(h)
        out = rt.head(h+torch.stack([captured[i,p] for i,p in group]))
        for name,scores in (("base",ref),("native",out)):
            lp = scores.log_softmax(1)
            for j,(step,t) in enumerate(zip(steps,targets,strict=True)):
                step[name+"_target_logit"] = float(scores[j,t])
                step[name+"_target_nll"] = float(-lp[j,t])
                step[name+"_target_rank"] = 1+int((scores[j]>scores[j,t]).sum())
