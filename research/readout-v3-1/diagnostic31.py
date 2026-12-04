"""Development and historical diagnostics. No fresh qualification panel is accepted."""
import gzip
import json
import torch
from paths31 import V26, V30
from bank26 import Bank
from mutable26 import Mutable, generate as original
from ordered25 import features, Scratch
from plan30 import cases
from controller30 import read_rows, calibration, objective
from reader31 import lookup, generate
from measure25 import emit
from run21 import save
import geometry31


def archived(path):
    with gzip.open(path/"predictions.jsonl.gz","rt",encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["task"].startswith("load"):
                yield row


def identity(r):
    return tuple(r[k] for k in ("split","seed","group","task","a","q"))


def committed(root,c):
    m = root.empty()
    for x in c["history"]:
        (m.delete if x.get("delete") else m.store)(x["ids"])
    return m


@torch.no_grad()
def historical(rt,panel,readers,selectors,dest,tick):
    """Authenticity control includes original selector errors, with no v3 parser."""
    prior = {identity(r):r for r in archived(V26/"results/seal")}
    with (dest/"historical.jsonl").open("x",encoding="utf8") as log:
        for split in ("A","B"):
            scratch = Scratch(rt)
            plans = [c for c in cases(panel(split,V26)) if not c["task"].startswith("load")]
            for seed,reader in readers.items():
                model = Mutable(rt,reader,selectors[seed])
                qs,banks,keys = [],[],[]
                for c in plans:
                    bank = Bank()
                    for x in c["history"]:
                        model.update(bank,x["ids"],bool(x.get("delete")),scratch)
                    for j,q in enumerate(c["queries"]):
                        key = (split,seed,c["group"],c["task"],c["a"],j)
                        if prior[key]["target"] != c["targets"][j]:
                            raise ValueError("Historical target changed")
                        keys.append(key)
                        qs.append(q["ids"])
                        banks.append(bank)
                out,steps = original(rt,qs,model,banks,scratch)
                for key,y,trace in zip(keys,out,steps,strict=True):
                    old = prior[key]
                    emit(log,key=key,active=y,active_steps=trace,target=old["target"])
                log.flush()
                tick(f"historical/{split}/{seed}")


def first(rt,root,net,scratch,mem,qs,labels,prose=None):
    h = torch.stack([x[0] for x in features(rt,qs,scratch)])
    r,_,c,member,status = lookup(mem,qs,0)
    _,g,a,on = read_rows(net,h,r,member,c,0)
    extra = ()
    if prose is not None:
        other = torch.stack([x[0] for x in features(rt,[x[:-1] for x in prose],scratch)])
        extra = other,torch.tensor([x[-1] for x in prose])
    rows = geometry31.audit(rt,root.reader,h,r,torch.tensor(labels),g*a,*extra)
    for j,row in enumerate(rows):
        row.update(g=float(g[j]),alpha=float(a[j]),active=bool(on[j]),status=status[j],
                   member=bool(member[j]),confidence=float(c[j]),query=qs[j])
    return rows


@torch.no_grad()
def development(rt,panel,roots,nets,checks,dest,tick):
    book = panel("dev",V30)
    plans = [c for c in cases(book) if c["task"]=="reverse"]
    scratch = Scratch(rt)
    for seed,root in roots.items():
        net = nets[seed]
        # Replay only the old development objective on its original supervised
        # calibration prefixes. Never pass these prefixes into generated trials.
        valid = calibration(rt,root.reader,book,Scratch(rt))
        _,rec = objective(net,valid)
        frozen = checks[str(seed)]
        ref = next(x["dev"] for x in frozen["candidates"] if x["step"]==frozen["step"])
        n = len(valid["labels"])
        h,r,y = valid["h"][:n],valid["raw"][:n],valid["labels"]
        z = root.reader.blend(r,h)[0]
        dev26 = rt.head(z).argmax(1).tolist()
        del valid
        mem,qs,keys,targets = [],[],[],[]
        for c in plans:
            m = committed(root,c)
            for j,q in enumerate(c["queries"]):
                mem.append(m)
                qs.append(q["ids"])
                keys.append((c["group"],c["a"],j))
                targets.append(c["targets"][j])
        runs = {}
        for arm,reader in (("v26",root.reader),("v30",net)):
            out,trace = generate(rt,reader,mem,qs,scratch)
            runs[arm] = [dict(key=k,query=q,target=t,active=o,active_steps=s)
                         for k,q,t,o,s in zip(keys,qs,targets,out,trace,strict=True)]
        pick = [i for i,k in enumerate(keys) if k[1:]==(0,0)]
        prose = [x["ids"] for x in book["language"][:len(pick)]]
        rows = first(rt,root,net,scratch,[mem[i] for i in pick],[qs[i] for i in pick],
                     [targets[i][0] for i in pick],prose)
        for row,i,x in zip(rows,pick,prose,strict=True):
            row.update(group=keys[i][0],prose=x)
        save(dest/f"development.{seed}.json",
             dict(archived=ref,replay=rec,teacher26=dev26,teacher_targets=y.tolist(),
                  runs=runs,geometry=rows,summary=geometry31.summarize(rows)))
        tick(f"development/{seed}")


@torch.no_grad()
def failures(rt,panel,roots,nets,dest,tick):
    bad = [r for r in archived(V30/"results/resume/fresh")
           if r["target"] and r["target"][0]!=r["active"][0]]
    if len(bad)!=344:
        raise ValueError("Wrong error cohort")
    with (dest/"failures.jsonl").open("x",encoding="utf8") as log:
        for split in ("A","B"):
            scratch = Scratch(rt)
            plans = {(c["group"],c["task"],c["a"]):c for c in cases(panel(split,V30))}
            for seed,root in roots.items():
                take = [r for r in bad if (r["split"],r["seed"])==(split,seed)]
                for j in range(0,len(take),24):
                    batch = take[j:j+24]
                    mem,qs,labels = [],[],[]
                    for old in batch:
                        _,_,group,task,a,q = identity(old)
                        c = plans[group,task,a]
                        ids = c["queries"][q]["ids"]
                        if ids!=old["query"] or c["targets"][q]!=old["target"]:
                            raise ValueError("Historical question mismatch")
                        mem.append(committed(root,c))
                        qs.append(ids)
                        labels.append(old["target"][0])
                    rows = first(rt,root,nets[seed],scratch,mem,qs,labels)
                    for r,old in zip(rows,batch,strict=True):
                        emit(log,key=identity(old),**r)
                    log.flush()
                tick(f"failures/{split}/{seed}")
