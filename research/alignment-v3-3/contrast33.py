"""Post-selection localization from closed records. No access to Qwen or fitting."""
import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"results"


def table(arm):
    items={}
    with gzip.open(ROOT/"seal"/arm/"predictions.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            if r["target"] is None or r["task"].startswith("load"):
                continue
            k=tuple(r[t] for t in ("split","seed","group","task","a","q"))
            if k in items:
                raise ValueError("Duplicate primary question")
            items[k]=r
    return items


def compare():
    x,y=table("candidate"),table("raw")
    if x.keys()!=y.keys() or len(x)!=1632:
        raise ValueError("Incomplete pairs")
    c=defaultdict(Counter)
    for k,r in x.items():
        s=y[k]
        t=r["target"]
        if r["query"]!=s["query"] or t!=s["target"]:
            raise ValueError("Wrong task")
        if len(r["active"])!=len(s["active"]) or len(t)!=len(r["active"]):
            raise ValueError("Length error requires separate diagnosis")
        cnt=Counter(n=1)
        cnt["both" if r["active"]==t==s["active"] else
            "aligned_only" if r["active"]==t else "raw_only" if s["active"]==t else "neither"]+=1
        # Compare exactly while the prefix equals the scoring reference on BOTH paths.
        # No forced continuation and no comparison of different generated prefixes.
        for j,token in enumerate(t):
            a,b=r["active_steps"][j],s["active_steps"][j]
            cnt["shared_correct_prefix"]+=1
            if not all(a[i]==b[i] for i in ("raw","member","confidence","status","stop")):
                raise ValueError("Changed numerical read")
            if not math.isclose(a["delta_norm"],b["delta_norm"],rel_tol=1e-4,abs_tol=1e-5):
                raise ValueError("Unmatched shared-prefix norm")
            if a["winner"]!=token:
                cnt["aligned_first_error_observable"]+=1
                cnt["same_raw_argmax_correct"]+=int(a["raw"]==token)
                cnt["raw_policy_correct_here"]+=int(b["winner"]==token)
                cnt["active_here"]+=int(a["active"])
                cnt["at_cap"]+=int(a["alpha"]>=.299999)
                cnt[f"error_at_{j+1}"]+=1
            if a["winner"]!=token or b["winner"]!=token:
                break
        for group in ("all",f"{k[0]}/{k[1]}"):
            c[group].update(cnt)
    return dict(c)


def claims():
    primary=json.loads((ROOT/"seal/primary.json").read_bytes())["paired"]
    forced=json.loads((ROOT/"descriptive.json").read_bytes())["paired_forced_excess"]
    result={}
    for name in next(iter(primary.values())):
        limits=[(row[name]["primary"]["ci95"][0],forced[k][name]["ci95"][1]) for k,row in primary.items()]
        result[name]=all(r>0 and n<=0 for r,n in limits) or all(r>=0 and n<0 for r,n in limits)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=dict(prefixes=compare(),joint_improvement=claims())
    dest=ROOT/"contrasts.json"
    if args.check:
        if result!=json.loads(dest.read_bytes()):
            raise ValueError("Changed contrasts")
        print("Matched prefixes and joint claim rules verified")
    else:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
