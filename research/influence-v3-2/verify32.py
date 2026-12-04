"""Independent, model-free question, control and gate reconstruction."""
from pathlib import Path
import json
import math
from paths32 import HERE, V30
from audit26 import lines, partition, estimate, clustered, require, lane, STRATA
from independent30 import audit as original, stress, check_active, latest
from verify31 import audit as baselines, match
from termination32 import ordered_cases, ordered_summary, archive_report
from frontier32 import summarize
from plan30 import cases

ARMS=("v26","v30","candidate")
POLICIES=("span","contrast")


def read(p):
    return json.loads(Path(p).read_bytes())


def check_delta(step):
    require(step["g"]==float(step["member"] and step["confidence"]>0)
            and 0<=step["alpha"]<=.300001 and step["base_norm"]>0 and
            math.isclose(step["delta_norm"],step["base_norm"]*step["alpha"],rel_tol=3e-5,abs_tol=1e-6)
            and len(bytes.fromhex(step["displacement_sha256"]))==32,"Changed intervention")


def check_force(row,source):
    check_delta(source)
    require(source["active"] and source["alpha"]==row["force_gain"] and
            row["force_sha256"]==source["displacement_sha256"] and
            row["force_background"]==1. and row["donor_norm"]==source["delta_norm"] and
            math.isclose(row["stress_delta_norm"],row["donor_norm"],rel_tol=.001,abs_tol=1e-5),
            "Forced proposal was changed")


def select(dev):
    book=read(V30/"panels/dev.json")
    plans=[c for c in cases(book) if c["task"]=="reverse"]
    expected={(c["group"],c["a"],j):(q["ids"],t) for c in plans
              for j,(q,t) in enumerate(zip(c["queries"],latest(book["markers"],c),strict=True))}
    result={}
    for seed in (201,202):
        record=dev[seed]
        require(record["seed"]==seed and summarize(record["frontier"])==record["geometry"],"Geometry drift")
        require(len(record["frontier"])==len(expected)==48,"Development census")
        for item,k in zip(record["frontier"],expected,strict=True):
            q,t=expected[k]
            require((item["group"],item["a"],item["q"])==k and item["query"]==q and
                    item["target"]==t[0],"Geometry question")
        for arm in ("v26","v30",*POLICIES):
            data=record["records"][arm]
            rows,lang=data["rows"],data["language"]
            require(len(rows)==48 and len(lang)==len(book["language"])==16,"Development size")
            donors={}
            for r,k in zip(rows,expected,strict=True):
                require((r["group"],r["a"],r["q"])==k and (r["query"],r["target"])==expected[k]
                        and r["active"]==[s["winner"] for s in r["active_steps"]],"Development inputs")
                if k[-1]==0:
                    donors[k[:2]]=r["active_steps"][0]
            for i,l in enumerate(lang):
                donor=donors[i//2,i%2]
                require(l["ids"]==book["language"][i]["ids"] and l["index"]==i and
                        l["force_gain"]==donor["alpha"] and l["injected"],"Development language")
                if arm in POLICIES:
                    check_force(l,donor)
            hits=sum(not r["abstain"] and r["active"]==r["target"] for r in rows)
            forced=estimate([r["forced"]-r["base"] for r in lang])
            result.setdefault(arm,{})[str(seed)]=dict(hits=hits,n=len(rows),forced=forced,
                routed=sum(r["routed"] for r in lang))
    def rank(name):
        rows=list(result[name].values())
        recall=min(r["hits"]/r["n"] for r in rows)
        high=max(r["forced"]["ci95"][1] for r in rows)
        return (recall<.9 or high>.25 or any(r["routed"] for r in rows),recall<.9,
                high if recall>=.9 else -recall,high,POLICIES.index(name))
    return dict(selected=min(POLICIES,key=rank),development=result)


def check_shared(a,b):
    for x,y in zip(a["active_steps"],b["active_steps"]):
        check_delta(y)
        require(all(x[f]==y[f] for f in ("member","status","raw","confidence")) and
                x["stop"]==y["raw_stop"],"Changed bank read")


def paired(ref,rows):
    grid={lane(x):x for x in ref}
    def hit(r):
        return int(not r["abstain"] and r["active"]==r["target"])
    groups={}
    for r in rows:
        if r["target"] is not None and not r["task"].startswith("load"):
            groups.setdefault(r["task"],[]).append(r)
    groups["primary"]=[r for group in groups.values() for r in group]
    return {k:estimate(clustered(v,lambda r:hit(r)-hit(grid[lane(r)]))) for k,v in groups.items()}


def audit(directory,panels=HERE/"panels"):
    directory,panels=Path(directory),Path(panels)
    dev={s:read(directory/f"development.{s}.json") for s in (201,202)}
    chosen=select(dev)
    require(chosen==read(directory/"selection.json"),"Selection drift")
    history=archive_report()
    bench=baselines(directory,panels)
    results={k:bench[k] for k in ARMS[:2]}
    candidate=original(directory/"candidate",panels)
    candidate["stress"]=stress(directory/"candidate",panels)
    results["candidate"]=candidate
    def get(name):
        return {k:partition(lines(directory/k/name)) for k in ARMS}
    pred=get("predictions.jsonl.gz")
    extra=get("ordered.jsonl")
    events=get("ordered_tx.jsonl")
    neg=get("rejections.jsonl")
    prose=get("language.jsonl")
    for name in ("transactions.jsonl","roles.jsonl"):
        side=get(name)
        require(side["candidate"]==side["v26"],"Changed writer or roles")
    differences={}
    for key in STRATA:
        split,seed=key
        k=f"{split}/{seed}"
        book=read(panels/(split+".json"))
        ordered=list(ordered_cases(book))
        for arm in ARMS:
            c=results[arm]["panels"][k]
            c["stress_pass"]=results[arm]["stress"]["panels"][k]["pass"]
            c["ordered"]=ordered_summary(book,extra[arm][key])
            c["ordered_pass"]=all(10*x["exact"]>=9*x["n"] and x["signed_at_target"]==x["n"]
                                  and x["swapped"]==x["empty"]==x["reset"]==0
                                  for x in c["ordered"].values())
            for tx,plan in zip(events[arm][key],ordered,strict=True):
                n=0
                for i,(u,t) in enumerate(zip(tx["writes"],plan["targets"],strict=True)):
                    n+=len(t)
                    require(u==["ok",n,i+1],"Ordered occupancy")
                require((tx["task"],tx["a"],tx["geometry"]["n"])==(plan["task"],plan["a"],n),
                        "Ordered history")
            c["original_pass"]=c["pass"] and c["stress_pass"]
            c["pass"]=c["original_pass"] and c["ordered_pass"]
        rows=pred["candidate"][key]
        for a,b in match(pred["v26"][key],rows,lane,("target","query","symbolic","frozen","zero","reset")):
            check_shared(a,b)
            require(b["reset_verified"] and b["reset"]==b["zero"],"Reset mismatch")
        for a,b in match(extra["v26"][key],extra["candidate"][key],lane,("target","query","zero","reset")):
            check_shared(a,b)
        for a,b in match(neg["v26"][key],neg["candidate"][key],lambda r:(r["group"],r["kind"]),
                         ("target","query","invalid","rejection","bank_unchanged")):
            check_shared(a,b)
        donors={(r["group"],r["a"]):r["active_steps"][0] for r in rows if r["task"]=="reverse" and r["q"]==0}
        for x,y in match(prose["v26"][key],prose["candidate"][key],lambda r:r["index"],
                         ("base","ids","donor_group","donor_a")):
            check_force(y,donors[y["donor_group"],y["donor_a"]])
        differences[k]={name:paired(pred[name][key],rows) for name in ARMS[:2]}
    for result in results.values():
        result["original_pass"]=all(c["original_pass"] for c in result["panels"].values())
        result["pass"]=all(c["pass"] for c in result["panels"].values())
    precision=all(o["geometry"]["precision_ok"] for o in dev.values())
    return dict(selection=chosen,history=history,readers=results,paired=differences,
                frontier={str(s):x["geometry"] for s,x in dev.items()},precision=precision,
                stage1=precision and candidate["pass"])
