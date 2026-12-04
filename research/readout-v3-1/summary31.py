"""Additional descriptive counts. None select a strategy or change a gate."""
import json
from collections import Counter
from statistics import mean
from paths31 import HERE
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


def recount(d):
    arms={}
    tables=[]
    for arm in ("v26","v30"):
        data=lines(d/arm/"predictions.jsonl.gz")
        rows=[r for r in data if positive(r)]
        tables.append(partition(rows))
        language=lines(d/arm/"language.jsonl")
        loads={str(n):counts([r for r in data if r["task"]=="load"+str(n)])
               for n in (1,2,4,8,16,32,48,61)}
        arms[arm]=dict(primary=counts(rows),latest=counts([r for r in rows if r["q"]==0]),
                       unchanged=counts([r for r in rows if r["q"]!=0]),
                       by_length={str(n):counts([r for r in rows if len(r["target"])==n])
                                  for n in range(1,5)},load=loads,
                       inactive_null=sum(not any(s["active"] for s in r["active_steps"])
                                         for r in data if r["target"] is None),
                       forced_top_changes=sum(r["changed_top"] for r in language))
    paired={}
    for k,left in tables[0].items():
        right=tables[1][k]
        require(all((a["query"],a["target"])==(b["query"],b["target"])
                    for a,b in zip(left,right,strict=True)),"Different question order")
        data=[dict(group=a["group"],delta=int(exact(a))-int(exact(b)))
              for a,b in zip(left,right,strict=True)]
        paired[f"{k[0]}/{k[1]}"]=estimate(clustered(data,lambda r:r["delta"]))
    rows=lines(d/"failures.jsonl")
    rivals=Counter(r["observed"]["winner"] for r in rows)
    return dict(arms=arms,primary_paired=paired,archived_winners=dict(sorted(rivals.items())),
                boundary_disagreements=sum(p["predicted"]!=p["winner"] for r in rows
                                           for p in r["boundaries"].values()))


if __name__=="__main__":
    print(json.dumps(recount(HERE/"results/seal"),indent=2,allow_nan=False))
