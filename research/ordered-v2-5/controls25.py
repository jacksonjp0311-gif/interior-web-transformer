"""Supplementary v2.5 control audit. Uses recorded generations, no model or training code."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

PANELS = ("A", "B")
SEEDS = (201, 202)
ARMS = ("shared", "partitioned", "v24")
STATE = 4*((2048+1)*62+62*63//2)
WIDTH = 248320


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with (gzip.open if path.suffix==".gz" else open)(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def panel(root, split):
    path = root/(split+".json")
    need(sha(path)==read(root/"sha256.json")[path.name], "Panel digest")
    b = read(path)
    n = 12 if split in PANELS else 8
    need(b["split"]==split and [g["group"] for g in b["groups"]]==list(range(n)), "Group coverage")
    need(len(b["competitors"])==32, "Competitor count")
    for g in b["groups"]:
        need(sorted(g["delay_order"])==list(range(32)) and sorted(g["order"])==[0,1], "History order")
        unused = g["absent"]["ids"][g["absent"]["key"]]
        records = b["competitors"]+g["variants"][0]["facts"]["0"]
        need(unused not in (f["ids"][f["key"]] for f in records), "Absent key present")
    return b


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def token(x):
    return type(x)==int and 0<=x<WIDTH


def sequence(x, fixed=False):
    need(type(x)==list and 1<=len(x)<=4 and all(map(token,x)), "Invalid native tokens")
    need(not fixed or len(x)==4, "Fixed horizon must emit four tokens")
    return x


def verify_steps(row, arm):
    y = sequence(row["generated"], arm in ("disabled","v24"))
    steps = row["steps"]
    need(len(steps)==len(y), "Missing step receipt")
    for i,(t,step) in enumerate(zip(y,steps,strict=True)):
        margin = step["lead"]
        runner = step["runner"]
        need(token(runner) and step["winner"]==t and t!=runner and finite(margin)
             and (margin>0 or (margin==0 and t<runner)), "Winner or tie mismatch")
        stop,conf = step["stop"],step["confidence"]
        active = step["active"]
        if arm=="disabled":
            need(step["raw"] is None and step["address"] is None, "Disabled routing is present")
        else:
            need(token(step["raw"]) and step["alignment"] is None, "Invalid auxiliary step")
        if arm in ("disabled","v24"):
            need(stop is None and conf is None and active is (arm=="v24"), "Unexpected stopping metadata")
        else:
            need(finite(conf) and finite(stop) and active is (conf>0), "Incorrect activation")
            need((i==len(y)-1)==(i==3 or (active and stop>0)), "Incorrect termination")
    return y


def metrics(y,p):
    return {"n":1, "exact":int(y==p), "prefix":int(y==p[:len(y)]), "first":int(y[0]==p[0]),
            "tokens":sum(t==s for t,s in zip(y,p)), "target_tokens":len(y),
            "premature":int(len(p)<len(y)), "overrun":int(len(p)>len(y))}


def pair_interval(values):
    # Each entry is one twin's mean difference over reciprocal assignments and both questions.
    x = np.asarray(values,dtype=float)
    if len(x)==1:
        return dict(twins=1,mean=float(x[0]),ci95=None)
    idx = np.random.default_rng(210901).integers(0,len(x),size=(10000,len(x)))
    return dict(twins=len(x),mean=float(x.mean()),ci95=np.quantile(x[idx].mean(1),[.025,.975]).tolist())


def disabled(archive,books):
    queries = {(s,tuple(q["ids"])) for s,b in books.items()
               for g in b["groups"] for v in g["variants"] for q in v["questions"]}
    zero = {}
    for row in rows(archive/"disabled.jsonl"):
        key = row["split"],tuple(row["query"])
        need(key in queries and key not in zero,"Duplicate or unknown zero query")
        zero[key] = verify_steps(row,"disabled")
    need(zero.keys()==queries, "Missing disabled cases")
    return zero


def references(archive,books):
    expected = {}
    for split,b in books.items():
        for i,d in ((0,0),(1,0),(2,0),(3,0),(0,32)):
            g = b["groups"][i]
            v = (3*i+4*(split=="B"))%8
            for a in range(2):
                facts = g["variants"][v]["facts"][str(a)]
                history = [facts[k] for k in g["order"]]
                history.extend(b["competitors"][k] for k in g["delay_order"][:d])
                ids = [token_id for rec in history for token_id in rec["ids"]]
                # The ring reserves two uint32 words. All matched streams must fit.
                need(4*len(ids)+8<=STATE and all(map(token,ids)), "Replay would truncate")
                for q in range(2):
                    expected[split,i,v,2,d,a,q]=(g["values"][q^a],4*len(ids))
    refs = {}
    for r in rows(archive/"references.jsonl"):
        key = tuple(r[x] for x in ("split","group","variant","facts","delay","a","q"))
        need(key in expected and key not in refs, "Unexpected matched reference")
        target,size = expected[key]
        need(r["target"]==target and r["history_bytes"]==size and r["ring_bytes"]==STATE, "Replay mismatch")
        need(sequence(r["intact"],True)==sequence(r["replay"],True), "Divergent references")
        refs[key]=dict(intact=r["intact"], replay=r["replay"])
    need(refs.keys()==expected.keys(), "Incomplete matched history")
    return refs


def primary(archive,books,zero,refs):
    pending = set(product(PANELS,SEEDS,ARMS,range(12),range(8),(1,2),(0,2,8,32),(0,1),(0,1)))
    pending = {k for k in pending if k[-1]<k[5]}
    n = len(pending)
    timing = {}
    for r in rows(archive/"predictions.jsonl.gz"):
        s,seed,arm,i,v,f,d,a,q = key = tuple(r[k] for k in
            ("split","seed","arm","group","variant","facts","delay","a","q"))
        need(key in pending, "Unexpected or repeated prediction")
        pending.remove(key)
        g = books[s]["groups"][i]
        prompt = tuple(g["variants"][v]["questions"][q]["ids"])
        need(r["zero"]==zero[s,prompt] and r["target"]==g["values"][a^q],"Zero or target mismatch")
        out = sequence(r["generated"],arm=="v24")
        lane = (s,i,v,f,d,a,q)
        if lane in refs:
            refs[lane]["zero"] = r["zero"]
            refs[lane][f"{seed}/{arm}"] = out
        if (seed,i,v,f,d,a)==(201,1,7,2,0,0):
            timing[s,arm,q] = out
    need(not pending, "Incomplete predictions")
    return timing,n


def matched(refs,books):
    stats = defaultdict(Counter)
    effects = defaultdict(lambda:defaultdict(list))
    systems = ["intact","replay","zero"]+[f"{seed}/{arm}" for seed,arm in product(SEEDS,ARMS)]
    for (s,i,v,n,d,a,q),methods in sorted(refs.items()):
        y = books[s]["groups"][i]["values"][q^a]
        need(set(methods)==set(systems), "Incomplete matched arms")
        k = f"{s}/{d}"
        for label,pred in methods.items():
            actual = metrics(y,pred)
            stats[f"{k}/{label}"].update(actual)
            if not q:
                twin = refs[s,i,v,n,d,a,1][label]
                other = metrics(books[s]["groups"][i]["values"][1^a],twin)
                stats[f"{k}/{label}"].update(assignments=1,joint_exact=actual["exact"]*other["exact"],
                                                         joint_prefix=actual["prefix"]*other["prefix"])
            if label in ("intact","replay","zero"):
                continue
            ref = metrics(y,methods["intact"])
            for metric in ("exact","prefix","first"):
                effects[f"{k}/{label}/{metric}"][i].append(actual[metric]-ref[metric])
    cis = {k:pair_interval([sum(arr)/len(arr) for arr in clusters.values()]) for k,clusters in effects.items()}
    return dict(counts=dict(stats), versus_intact=cis)


def absent(archive,books):
    left = set(product(PANELS,SEEDS,ARMS,range(12),(0,32)))
    zero = {}
    stats = defaultdict(Counter)
    for r in rows(archive/"absent.jsonl"):
        s,seed,arm,i,d = key = tuple(r[k] for k in ("split","seed","arm","group","delay"))
        need(key in left, "Duplicate or invalid absent case")
        left.remove(key)
        y = verify_steps(r,arm)
        baseline = sequence(r["zero"],True)
        prompt = tuple(books[s]["groups"][i]["absent"]["ids"])
        need(zero.setdefault((s,prompt),baseline)==baseline, "Absent zero disagreement")
        out = stats[f"{s}/{seed}/{arm}/{d}"]
        out.update(n=1,different=int(y!=baseline),different_first=int(y[0]!=baseline[0]),
                   different_length=int(len(y)!=4), emitted_tokens=len(y))
        if arm!="v24":
            active = [int(step["active"]) for step in r["steps"]]
            out.update(activated=int(any(active)),activated_first=active[0],activated_tokens=sum(active))
    need(not left, "Absent rows missing")
    return dict(stats)


def time_checks(archive,selected,timing):
    resource = read(archive/"resources.json")
    reports = {}
    for s in PANELS:
        ref = resource[s]["references"]
        need(ref["rows"]==20 and ref["shared_equal_prefixes"] is True and
             finite(ref["seconds"]) and ref["seconds"]>0, "Missing reference timing")
        live = resource[s]["uncached"]
        need((live["group"],live["variant"],live["assignment"],live["seed"],live["order"])==
             (1,7,0,201,[0,1,0]), "Timing case changed")
        need(live["cursor_reset"] is True and live["unchanged_bank"] is True and live["state_bytes"]==STATE,
             "Cursor or bank receipt mismatch")
        for name in ("store_seconds","three_query_seconds"):
            need(finite(live[name]) and live[name]>0,"Invalid timing")
        outputs = list(map(sequence,live["generated"]))
        need(len(outputs)==3 and outputs[0]==outputs[2], "Cursor did not return to first answer")
        cached = [timing[s,selected,q] for q in live["order"]]
        reports[s] = dict(references=ref,uncached=live,matched_cached=cached,
                          same_generation_as_cached=outputs==cached)
        for seed,arm in product(SEEDS,ARMS):
            rec = resource[f"{s}/{seed}/{arm}"]
            need(rec["rows"]==2304 and rec["zero_prefixes"]==384 and finite(rec["seconds"]) and rec["seconds"]>0,
                 "Control coverage or timing")
            need(rec["cursor_bytes"]==int(arm!="v24") and rec["state_bytes"]==(523280 if arm=="v24" else STATE),
                 "Incorrect persistent allocation")
    return reports

def conditional(archive,panels,summary):
    selected = summary["selected"]
    flags = {f"{s}/{seed}" for s,seed in product(PANELS,SEEDS)}
    need(set(summary["structural"])==flags,"Structural decision coverage")
    primary = all(summary["passes"][key+"/"+selected] for key in flags)
    eligible = primary and all(summary["structural"].values())
    need(summary["primary"] is primary and summary["eligible"] is eligible, "Invalid challenge authorization")
    path = archive/"challenge.jsonl"
    if not eligible:
        need(summary["challenge_rows"]==0 and not path.exists(), "Conditional suite opened after rejection")
        return dict(status="blocked",rows=0)
    extra = {s:panel(panels,s) for s in ("extraA","extraB")}
    tasks = {f"capacity{n}":n for n in (1,2,4,8,16,32)}
    tasks.update(relations=3,revision=3,contradiction=4,absent=2)
    left = {(s,seed,i,task,q) for s,seed,i,task,q in product(extra,SEEDS,range(8),tasks,(0,1))
            if q==0 or task not in ("capacity1","absent")}
    total = len(left)
    counts,geometry = defaultdict(Counter),defaultdict(dict)
    outcomes = defaultdict(dict)
    for row in rows(path):
        s,seed,i,task,q = key = tuple(row[k] for k in ("split","seed","group","task","q"))
        need(key in left and row["n"]==tasks[task], "Challenge lane or count")
        left.remove(key)
        group = extra[s]["groups"][i]
        target = None if task=="absent" else group["values"][1 if task=="revision" else q]
        need(target==row["target"], "Inconsistent challenge target")
        generated = verify_steps(row,selected)
        label = f"{s}/{seed}/{task}"
        geom = row["geometry"]
        n = geom["count"]
        need(type(n)==int and 0<=n<=4*row["n"] and geom["pairs"]==n*(n-1)//2 and
             0<=geom["exact_collisions"]<=geom["collisions"]<=geom["pairs"] and
             0<=geom["rank"]<=min(62,n) and 0<=geom["max_abs_cosine"]<=1 and
             0<=geom["effective_rank"]<=min(n,62)+1e-6, "Geometry receipt mismatch")
        need(geometry[label].setdefault(i,geom)==geom,"Challenge geometry changed across queries")
        if task=="absent":
            active = [step["active"] for step in row["steps"]]
            counts[label].update(n=1,activated=int(any(active)),activated_first=int(active[0]))
        else:
            hits = metrics(target,generated)
            counts[label].update(hits)
            outcomes[label].setdefault(i,[]).append(hits["exact"])
    need(not left and total==summary["challenge_rows"],"Challenge coverage")
    stats = {}
    for key,table in geometry.items():
        data = list(table.values())
        stats[key] = dict(histories=len(data),collisions=sum(r["collisions"] for r in data),
                          pairs=sum(r["pairs"] for r in data),
                          mean_effective_rank=sum(r["effective_rank"] for r in data)/len(data),
                          mean_written_ordinals=sum(r["count"] for r in data)/len(data))
    intervals = {}
    for key,groups in outcomes.items():
        if not key.endswith("/capacity1"):
            counts[key].update(assignments=len(groups),joint_exact=sum(all(x) for x in groups.values()))
        intervals[key] = pair_interval([sum(x)/len(x) for _,x in sorted(groups.items())])
    passes = {}
    for key,z in counts.items():
        success = z["n"]-z["activated"] if key.endswith("/absent") else z["exact"]
        passes[key] = 5*success >= 4*z["n"]
    return dict(status="measured",rows=total,counts=dict(counts),geometry=stats,exact_intervals=intervals,
                passes=passes,qualified=all(passes.values()))


def audit(archive,panels):
    summary = read(archive/"summary.json")
    selected = summary["selected"]
    need(selected in ARMS[:2] and sha(archive/"predictions.jsonl.gz")==summary["predictions_sha256"],
         "Selection or primary digest mismatch")
    books = {s:panel(panels,s) for s in PANELS}
    zero = disabled(archive,books)
    refs = references(archive,books)
    timing,num = primary(archive,books,zero,refs)
    challenge = conditional(archive,panels,summary)
    release = "HOLD" if challenge["status"]=="blocked" else ("PASS" if challenge["qualified"] else "PARTIAL")
    return dict(selected=selected,disabled_prompts=len(zero),checked_predictions=num,release=release,
                reference_pairs=len(refs),matched=matched(refs,books),absent=absent(archive,books),
                timing=time_checks(archive,selected,timing),challenge=challenge,
                scope="Keys identify panel, delay, then method in matched counts. "
                "Paired differences subtract intact, within each panel, seed and delay. "
                "Intervals use 10,000 PCG64 draws with seed 210901 on whole twin groups. "
                "One delayed reference cluster per panel gives no interval. "
                "Each matched history contributes once to each reference, shared across fitted seeds. "
                "Both references use the same frozen forward after token equality. "
                "Exact includes output length. Prefix ignores extra tokens. First compares position one. "
                "Token counts exclude excess positions and count missing positions as misses. "
                "Disabled, intact, replay and v24 emit four tokens by design. "
                "Absent rates refer to unintended routing on at least one step or the first step. "
                "No presence test exists for v24. Compare output changes against disabled instead. "
                "Forward winners, history equality, timing, geometry and unchanged bank flags are native receipts. "
                "This audit does not recompute hidden states or alter any registered gate.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive","panels","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args = p.parse_args()
    result = audit(args.archive,args.panels)
    with args.out.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(result,stream,indent=2,allow_nan=False,sort_keys=True)
        stream.write("\n")
    print(json.dumps({k:result[k] for k in ("selected","disabled_prompts","checked_predictions","reference_pairs","release")}
                     | {"challenge_rows":result["challenge"]["rows"]}))
