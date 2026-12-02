"""Descriptive paired error transitions. Read already recorded native rankings only."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

def examine(raw):
    scores=defaultdict(dict)
    with gzip.open(raw,"rt",encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line)
            if row["type"]!="trial":continue
            role,seed=row["model"].split(".")
            if role not in ("selected","v21"):continue
            cell=(row["split"],seed,row["facts"],row["delay"],row["interference"])
            lane=(row["group"],row["assignment"],row["query"])
            current=row["scores"]["correct"]
            record=(current["winner"],current["restricted_winner"],current["rank"],current["full_margin"],
                    row["target"],current["winner"] not in row["candidates"],current["rival"])
            if role in scores[cell,lane]:raise ValueError("Duplicate native response")
            scores[cell,lane][role]=record
    values=defaultdict(Counter);rivals=defaultdict(Counter)
    for (cell,lane),pair in scores.items():
        a,b=pair["v21"],pair["selected"]
        if a[4]!=b[4]:raise ValueError("Target mismatch")
        y=a[4]; initial=a[0]==y; final=b[0]==y
        category="retained" if initial and final else "regressed" if initial else "rescued" if final else "both_missed"
        v=values[cell]
        for name,amount in (("n",1),(category,1),("baseline_hits",initial),("selected_hits",final),
                            ("baseline_miss_to_outside",not initial and a[5]),("selected_miss_to_outside",not final and b[5]),
                            ("candidate_then_native",not initial and a[1]==y and final),
                            ("selected_restricted_hit",b[1]==y)):
            v[name]+=int(amount)
        if not initial and a[5] and a[1]==y:
            v["old_restricted_right_outside_won"]+=1
            v["rescued_from_that_subset"]+=int(final)
        if not final:rivals[cell][b[6]]+=1
    result={}
    for cell,v in sorted(values.items()):
        require=v["rescued"]-v["regressed"]==v["selected_hits"]-v["baseline_hits"]
        if not require:raise ValueError("Paired tallies disagree")
        counts={k:v[k] for k in ("n","retained","rescued","regressed","both_missed","baseline_hits","selected_hits","baseline_miss_to_outside","selected_miss_to_outside","selected_restricted_hit","old_restricted_right_outside_won","rescued_from_that_subset")}
        counts["top_native_rivals_on_misses"]=[list(x) for x in sorted(rivals[cell].items(),key=lambda z:(-z[1],z[0]))[:4]]
        result["/".join(map(str,cell))]=counts
    with raw.open("rb") as f:checksum=hashlib.file_digest(f,"sha256").hexdigest()
    return {"definition":"Paired, descriptive correct-bank responses. Candidate subsets are determined by the historical v2.1 prediction. No parameter or gate is selected from this analysis.",
            "qualification_sha256":checksum,"cells":result}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); result=examine(a.raw)
    with a.out.open("x",encoding="utf8",newline="\n") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
