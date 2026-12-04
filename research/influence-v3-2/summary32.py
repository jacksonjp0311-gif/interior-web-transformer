"""Additional descriptive counts. None select a strategy or change a gate."""
import json
from collections import Counter
from statistics import mean
from paths32 import HERE
from audit26 import clustered, estimate, lines, partition, require


def positive(r):
    return r["target"] is not None and not r["task"].startswith("load")


def exact(r):
    return not r["abstain"] and r["active"]==r["target"]


def counts(rows):
    return dict(n=len(rows),hits=sum(map(exact,rows)),
                first=sum(r["active"][0]==r["target"][0] for r in rows),
                raw_first=sum(r["active_steps"][0]["raw"]==r["target"][0] for r in rows),
                initial_active=sum(not r["abstain"] for r in rows),
                signed_end=sum(r["active_steps"][-1]["stop"]>0 and
                               len(r["active"])==len(r["target"]) for r in rows),
                disabled=sum(r["zero"]==r["target"] for r in rows),
                reset=sum(r["reset"]==r["target"] for r in rows),
                accumulated=sum(r["frozen"]==r["target"] for r in rows),
                base_nll=mean(r["active_steps"][0]["base_target_nll"] for r in rows),
                native_nll=mean(r["active_steps"][0]["native_target_nll"] for r in rows))


def summarize(directory):
    from verify32 import ARMS, read
    from frontier32 import summarize as frontier
    arms={}
    prose={}
    for name in ARMS:
        d=directory/name
        full=lines(d/"predictions.jsonl.gz")
        rows=[r for r in full if positive(r)]
        loads=[r for r in full if r["task"].startswith("load")]
        order=lines(d/"ordered.jsonl")
        lang=lines(d/"language.jsonl")
        prose[name]=partition(lang)
        stress=lines(d/"rejections.jsonl")
        table={(r["split"],r["seed"],r["group"],r["task"],r["a"],r["q"]):r for r in rows}
        def swapped(r):
            donor=table[r["split"],r["seed"],r["group"],r["task"],1-r["a"],r["q"]]
            return int(not donor["abstain"] and donor["active"]==r["target"])
        def simple(batch):
            return dict(n=len(batch),hits=sum(map(exact,batch)),
                first=sum(r["target"][0]==r["active"][0] for r in batch),
                complete=sum(len(r["active"])==len(r["target"]) for r in batch),
                raw_first=sum(r["active_steps"][0]["raw"]==r["target"][0] for r in batch),
                signed_disagrees=sum((s.get("raw_stop",s["stop"])>0)!=(s["stop"]>0)
                                     for r in batch for s in r["active_steps"] if s["active"]))
        arms[name]=dict(primary=counts(rows),latest=counts([r for r in rows if r["q"]==0]),
             unchanged=counts([r for r in rows if r["q"]!=0]),swapped=sum(map(swapped,rows)),
             by_length={str(n):counts([r for r in rows if len(r["target"])==n]) for n in range(1,5)},
             tasks={task:counts([r for r in rows if r["task"]==task]) for task in sorted({r["task"] for r in rows})},
             loads={str(n):simple([r for r in loads if r["task"]=="load"+str(n)]) for n in (1,2,4,8,16,32,48,61)},
             ordered={str(n):simple([r for r in order if r["task"]=="ordered"+str(n)]) for n in (8,32,61)},
             inactive_null=sum(not any(s["active"] for s in r["active_steps"]) for r in full if r["target"] is None),
             routed=sum(r["routed"] for r in lang),injected=sum(r["injected"] for r in lang),
             changed=sum(r["changed_top"] for r in lang),
             recovered=sum(exact(r) for r in stress if r["kind"]=="recovered"),
             unrelated=sum(exact(r) for r in stress if r["kind"]=="unrelated"),
             active_groups={f"{s}/{seed}":counts(block) for (s,seed),block in partition(rows).items()})
    # Post hoc location only. This does not test a different cap.
    query=[r for r in lines(directory/"candidate"/"predictions.jsonl.gz") if positive(r)]
    error=[]
    for row in query:
        if not exact(row):
            m=next((i for i,(v,t) in enumerate(zip(row["active"],row["target"])) if v!=t),None)
            error.append((m, m is not None and row["active_steps"][m]["alpha"]>=.299999))
    saturation=dict(first_mismatches_by_ordinal={str(j):sum(m==j for m,_ in error) for j in range(4)},
                    at_bound=sum(capped for _,capped in error),errors=len(error),
                    capped_first=sum(r["active_steps"][0]["alpha"]>=.299999 for r in query),
                    capped_first_correct=sum(r["active_steps"][0]["alpha"]>=.299999 and
                                             r["active"][0]==r["target"][0] for r in query))
    dev=[r for s in (201,202) for r in read(directory/f"development.{s}.json")["frontier"]]
    # Descriptive post hoc contrast. Pair by the same prompt and donor.
    costs={}
    for key,lang in prose["candidate"].items():
        table={}
        for base in ("v26","v30"):
            diff=[]
            for a,b in zip(lang,prose[base][key],strict=True):
                require(all(a[f]==b[f] for f in ("ids","index","donor_group","donor_a","base")),
                        "Changed prompt or donor")
                diff.append(a["forced"]-b["forced"])
            table[base]=estimate(diff)
        costs[f"{key[0]}/{key[1]}"]=table
    return dict(arms=arms,geometry=frontier(dev),paired_forced_excess=costs,saturation=saturation)


if __name__=="__main__":
    print(json.dumps(summarize(HERE/"results/seal"),indent=2,allow_nan=False))
