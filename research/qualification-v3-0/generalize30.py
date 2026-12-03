"""Conditional Stage 2. Only evaluate imports the deployment and model runtime."""
from collections import defaultdict
from hashlib import sha256
import json

from paths30 import HERE
from books30 import natural
from audit26 import require, estimate
from independent30 import check_active

SPLITS = ("naturalA", "naturalB")
SEEDS = (201, 202)
MISSING = ("ambiguous", "irrelevant", "absent")
POSITIVE = ("latest", "unchanged")


def schedule(book):
    """Both assignments get exactly the same questions and competing chunks."""
    for g in book["groups"]:
        j, v, k, other, r = (g[x] for x in ("group", "variant", "K", "J", "R"))
        competing = []
        for i in g["delay_order"]:
            c = book["competitors"][i]
            competing.append(natural(book,c["K"],c["R"],c["A"],c["variant"]))
        require(len(competing) == len(set(g["delay_order"])) == 32, "Wrong delay")
        for a in (0,1):
            old, new, stable, answer = (g["B"],g["A"],g["D"],g["Y"]) if a else (
                g["A"],g["B"],g["U"],g["X"])
            history = [natural(book,other,r,stable,v^2), natural(book,k,r,old,v),
                       natural(book,k,r,new,v^3)]
            for delay in (0,32):
                writes = history + competing[:delay]
                for variant in (0,1):
                    for task, key, value in (("latest",k,new),("unchanged",other,stable)):
                        q = natural(book,key,r,(),v ^ (1+variant))
                        yield (j,a,delay,variant,task), writes, q, value
            for name in MISSING:
                q = (natural(book,g["absent"],r,(),v^1) if name == "absent"
                     else dict(ids=g[name]))
                yield (j,a,32,0,name), writes, q, None
            chain = [natural(book,k,r,old,v),natural(book,other,g["T"],answer,v^2),
                     natural(book,k,r,[other],v^3)]
            yield (j,a,0,0,"compose"), chain, natural(book,k,r,(),v^1), [other]


def follow(book, group, first):
    """The second query is defined even when the first hop is wrong or inactive."""
    g = book["groups"][group]
    return natural(book,first[0],g["T"],(),g["variant"]^2)


def _roles(loc):
    return None if loc is None else [loc[0],loc[1],list(loc[2])]


def _expected(x):
    return [x["key"],x["relation"],x["value"]] if "key" in x else None


def evaluate(root, net, book, scratch):
    from interface30 import locate
    from native30 import generate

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
    def run(streams,qs):
        out,trace = generate(root.rt,net,streams,qs,scratch)
        return [dict(active=y,active_steps=steps,abstain=not steps[0]["active"])
                for y,steps in zip(out,trace,strict=True)]
    queries = [r["query"] for r in rows]
    primary = run(memories,queries)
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
    return rows


def _lane(r):
    return tuple(r[k] for k in ("group","a","delay","variant","task"))


def _binding(x):
    ids = x["ids"]
    return ids[x["key"]],ids[x["relation"]]


def _verify_steps(pred, empty=False):
    check_active(pred)
    for step in pred["active_steps"]:
        require(step["member"] == (step["status"]=="ok"),"Read status mismatch")
        if empty:
            require(not step["active"] and not step["member"],"Nonempty control")


def verify(book, rows):
    """Recover each requested association independently of the stored target labels."""
    table = {_lane(r): r for r in rows}
    require(len(table)==len(rows),"Repeated natural measurement")
    backgrounds, disabled = {}, {}
    for lane,history,q,target in schedule(book):
        g,a,d,variant,name = lane
        require(lane in table,"Missing natural trial")
        r = table.pop(lane)
        require(r["split"]==book["split"] and r["query"]==q["ids"],"Question mismatch")
        latest = {}
        for x in history:
            latest[_binding(x)] = [x["ids"][i] for i in x["value"]]
        answer = latest.get(_binding(q)) if "key" in q else None
        require(answer==target==r["target"],"Incorrect natural target")
        require(len(r["writes"])==len(history),"Incomplete write history")
        background = (g,a,d,name=="compose")
        require(backgrounds.setdefault(background,r["writes"])==r["writes"],"Bank history changed")
        for event in r["writes"]:
            require(0<=event["facts"]<=event["n"]<=61 and event["n"]<=4*event["facts"],
                    "Invalid natural slot ledger")
        _verify_steps(r)
        _verify_steps(r["zero"],True)
        require(disabled.setdefault(tuple(q["ids"]),r["zero"]["active"])==r["zero"]["active"],
                "Nonreproducible empty response")
        if name=="compose":
            intended = follow(book,g,answer)
            require(latest[_binding(intended)]==r["second_target"],"Wrong composition target")
            for arm in ("active","zero"):
                pred = r[arm+"_second"]
                first = r["active"] if arm=="active" else r["zero"]["active"]
                require(pred["query"]==follow(book,g,first)["ids"],"Second hop used a different prefix")
                _verify_steps(pred,arm=="zero")
    require(not table,"Unregistered natural trials")


def _score(book, rows):
    verify(book,rows)
    by_lane = {_lane(r):r for r in rows}
    def paired(items,fn):
        groups = defaultdict(list)
        for r in items:
            groups[r["group"]].append(float(fn(r)))
        return estimate([sum(v)/len(v) for _,v in sorted(groups.items())])
    def donor(r):
        g,a,d,v,t = _lane(r)
        other = by_lane[g,1-a,d,v,t]
        require(other["query"]==r["query"] and other["target"]!=r["target"],"Invalid physical donor")
        return other
    def hit(r):
        return int(not r["abstain"] and r["active"]==r["target"])
    def control(r,arm):
        pred = donor(r) if arm=="donor" else r["zero"]
        return int(pred["active"]==r["target"])
    def immediate(r):
        g,a,_,v,t = _lane(r)
        return by_lane[g,a,0,v,t]
    summary,checks = {},{}
    for delay in (0,32):
        for task in POSITIVE:
            rs = [r for r in rows if r["task"]==task and r["delay"]==delay]
            name = task+str(delay)
            floor = .65 if delay else .8
            cell = dict(n=len(rs),hits=sum(map(hit,rs)),exact=paired(rs,hit),
                        first_member=paired(rs,lambda r:r["active_steps"][0]["member"]),
                        routed=paired(rs,lambda r:not r["abstain"]),
                        raw=paired(rs,lambda r:[s["raw"] for s in r["active_steps"]]==r["target"]),
                        signed_end=paired(rs,lambda r:len(r["active"])==len(r["target"])
                                          and r["active_steps"][-1]["active"]
                                          and r["active_steps"][-1]["stop"]>0))
            checks[name] = cell["exact"]["mean"] >= (.65 if delay else .9)
            for arm in ("donor","zero"):
                cell[arm] = paired(rs,lambda r:control(r,arm))
                cell["vs_"+arm] = paired(rs,lambda r:hit(r)-control(r,arm))
                checks[name+"_"+arm] = cell["vs_"+arm]["ci95"][0]>0
            cell["lengths"] = {}
            for length in range(1,5):
                subset = [r for r in rs if len(r["target"])==length]
                cell["lengths"][str(length)] = paired(subset,hit)
            checks[name+"_lengths"] = all(x["mean"]>=floor for x in cell["lengths"].values())
            if delay:
                cell["retention"] = paired(rs,lambda r:hit(r)-.8*hit(immediate(r)))
                checks[name+"_retention"] = cell["retention"]["ci95"][0]>=-1e-12
            summary[name] = cell
        changed = [r for r in rows if r["task"]=="latest" and r["delay"]==delay]
        name = "joint"+str(delay)
        summary[name] = paired(changed,lambda r:hit(r)*hit(by_lane[(*_lane(r)[:-1],"unchanged")]))
        checks[name] = summary[name]["mean"] >= .8
    for task in MISSING:
        rs = [r for r in rows if r["task"]==task]
        summary[task] = paired(rs,lambda r:not any(s["active"] for s in r["active_steps"]))
        checks[task] = summary[task]["mean"]>=.95
    chains = [r for r in rows if r["task"]=="compose"]
    def second(r):
        return int(not r["active_second"]["abstain"] and r["active_second"]["active"]==r["second_target"])
    summary["compose"] = dict(first=paired(chains,hit),second=paired(chains,second),
                              both=paired(chains,lambda r:hit(r)*second(r)))
    checks["compose"] = summary["compose"]["both"]["mean"]>=.8
    roles = {False:{},True:{}}
    for lane,history,q,_ in schedule(book):
        r = by_lane[lane]
        for x,event in zip(history,r["writes"],strict=True):
            roles[False][tuple(x["ids"])] = event["parsed"]==_expected(x)
        roles[True][tuple(q["ids"])] = r["parsed"]==_expected(q)
    for query,label in ((False,"store_roles"),(True,"query_roles")):
        summary[label] = dict(n=len(roles[query]),correct=sum(roles[query].values()))
        checks[label] = sum(roles[query].values())>=.95*len(roles[query])
    summary["checks"] = checks
    summary["pass"] = all(checks.values())
    return summary


def decide(rows):
    """Portable grouped qualification. No access to torch, controller, or checkpoint."""
    panels = {}
    path = HERE/"panels"
    hashes = json.loads((path/"sha256.json").read_bytes())
    require(len(rows)==1152,"Expected two panels and two frozen seeds")
    for split in SPLITS:
        raw = (path/(split+".json")).read_bytes()
        require(sha256(raw).hexdigest()==hashes[split+".json"],"Natural book hash mismatch")
        book = json.loads(raw)
        require(book["split"]==split and len(book["groups"])==12,"Wrong natural panel")
        for seed in SEEDS:
            subset = [r for r in rows if r["split"]==split and r["seed"]==seed]
            require(len(subset)==288,"Wrong natural stratum size")
            panels[f"{split}/{seed}"] = _score(book,subset)
    return {"pass":all(p["pass"] for p in panels.values()),"panels":panels}
