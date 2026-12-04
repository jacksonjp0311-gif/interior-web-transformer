"""Run the registered v3.0 natural panels only after a complete primary pass."""
from paths32 import V30
from generalize30 import schedule, follow, _roles, SPLITS, SEEDS, decide
from audit26 import require
from measure32 import language
from ordered25 import Scratch
from independent30 import language_summary
from measure25 import emit
from run21 import save

def evaluate(root, net, book, scratch):
    from interface30 import locate
    from influence32 import generate

    require(book["split"] in SPLITS and root.reader.seed in SEEDS and root.bank.n == 0,
            "Natural evaluation requires a fresh registered root")
    rows, memories, cache = [], [], {}
    for lane, history, q, target in schedule(book):
        group,a,delay,variant,task = lane
        identity = (group,a,delay,task=="compose")
        if identity not in cache:
            m = root.empty()
            writes = []
            for x in history:
                status = m.store(x["ids"])
                writes.append(dict(status=status,n=m.bank.n,facts=m.bank.facts,
                                   parsed=_roles(locate(x["ids"],m.markers,False))))
            cache[identity] = m,writes
        m,writes = cache[identity]
        memories.append(m)
        rows.append(dict(split=book["split"],seed=root.reader.seed,group=group,a=a,delay=delay,
                         variant=variant,task=task,writes=writes,query=q["ids"],target=target,
                         parsed=_roles(locate(q["ids"],m.markers,True))))
    def run(streams,qs,cap=None):
        out,trace = generate(root.rt,net,streams,qs,scratch,cap)
        return [dict(active=y,active_steps=steps,abstain=not steps[0]["active"])
                for y,steps in zip(out,trace,strict=True)]
    queries = [r["query"] for r in rows]
    capture={}
    primary = run(memories,queries,capture)
    unique = list(dict.fromkeys(map(tuple,queries)))
    empty = dict(zip(unique,run([root]*len(unique),unique),strict=True))
    for row,pred in zip(rows,primary,strict=True):
        row.update(pred,zero=empty[tuple(row["query"])])
    ix = [i for i,r in enumerate(rows) if r["task"]=="compose"]
    for arm in ("active","zero"):
        second = [follow(book,rows[i]["group"],rows[i]["active"] if arm=="active"
                         else rows[i]["zero"]["active"]) for i in ix]
        streams = [memories[i] if arm=="active" else root for i in ix]
        predictions = run(streams,[x["ids"] for x in second])
        for i,x,pred in zip(ix,second,predictions,strict=True):
            row = rows[i]
            row[arm+"_second"] = dict(pred,query=x["ids"],
                                       parsed=_roles(locate(x["ids"],root.markers,True)))
            row["second_target"] = book["groups"][row["group"]]["Y" if row["a"] else "X"]
    require(root.bank.n == 0,"Empty root changed")
    return rows,{(r["group"],r["a"]):(memories[i],r,capture[i,0]) for i,r in enumerate(rows)
                 if r["task"]=="latest" and r["delay"]==0 and r["variant"]==0}



def run_natural(dest,panel,roots,nets,tick):
    rows,prose=[],{}
    with (dest/"natural.jsonl").open("x",encoding="utf8",newline="\n") as f, (dest/"natural_language.jsonl").open("x",encoding="utf8",newline="\n") as lang:
        for split in SPLITS:
            book=panel(split,V30)
            scratch=Scratch(roots[201].rt)
            for seed in SEEDS:
                net=nets[seed]
                batch,donors=evaluate(roots[seed],net,book,scratch)
                rows.extend(batch)
                for r in batch:
                    emit(f,**r)
                scores=list(language(roots[seed].rt,roots[seed],net,book,donors,scratch))
                for x in scores:
                    emit(lang,**x)
                prose[f"{split}/{seed}"]=language_summary(book,scores,{k:v[1] for k,v in donors.items()})
                tick(f"{split}/{seed}/complete")
    result=decide(rows)
    result["language"]=prose
    result["pass"] &= all(s["pass"] and s["forced_pass"] for s in prose.values())
    save(dest/"natural.json",result)
    return result["pass"]
