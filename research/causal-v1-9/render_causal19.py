"""Build a postscore, model-free causal report from the completed diagnostic archive."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

SITES = ("L40.answer", "L34.all", "L7.answer", "L14.answer", "L21.answer", "L28.answer",
         "L34.answer", "L28.last2", "L34.last2", "L28+L34.answer", "L28+L34.last2", "L34.prefix")
ROLES = ("correct", "wrong", "same", "random", "zero")
TASKS = ("single", "crossed")
TOTAL = {"single":24,"crossed":48}


def rd(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def raw(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.is_file() else []


def vals(text):
    return f"{text:+.4f}"


def avg_ci(x):
    x = np.asarray(x,dtype=float)
    draws = np.random.default_rng(190307).integers(len(x),size=(10000,len(x)))
    lo,hi = np.quantile(x[draws].mean(1),[.025,.975])
    return f"{vals(x.mean())} [{vals(lo)}, {vals(hi)}]"


def tbl(header,body):
    line=lambda values:"| "+" | ".join(map(str,values))+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*(line(row) for row in body)])


def report(folder):
    r=rd(folder/"resource.json")
    if not r: raise ValueError("Only an archived, closed supervisor receipt can produce a report")
    rows=raw(folder/"teacher_predictions.jsonl")
    summary=rd(folder/"teacher_summary.json"); decision=rd(folder/"decision.json")
    competence=rd(folder/"competence.json").get("tasks",{})
    oracle=rd(folder/"oracle.json")
    work=rd(folder/"work.json")
    by=defaultdict(dict)
    for row in rows:
        key=row["group"],row["query"],row["assignment"]
        book=by[row["site"],row["task"],row["arm"]]
        if key in book:raise ValueError("Repeated signed row")
        book[key]=row
    n_correct=len([x for x in rows if x["arm"]=="correct"])
    completed=[name for name in SITES if all(len(by[name,t,arm])==TOTAL[t] for t in TASKS for arm in ROLES)]
    observed=[name for name in SITES if any(by[name,t,a] for t in TASKS for a in ROLES)]
    full=summary.get("status") in ("PASS","HOLD")
    heading="**"+decision.get("status", "BLOCKED")+"**"
    if summary:
        heading+=f". The registered intervention decision was {summary['status']} ({summary.get('reason')})."
    elif not rows:
        heading+=". The archive contains no completed intervention measurements."
    else:
        heading+=". The archive contains intervention rows and no final sweep summary."
    if summary.get("selected"):
        heading+=f" The selected interface was {summary['selected']['name']}."
    else:
        heading+=" No teacher interface was selected."
    parts=["# Causal interventions on the intact teacher",heading]
    if competence:
        s,c=competence["single"],competence["crossed"]
        parts.append(f"Untouched intact Qwen recovered {s['hits']}/{s['n']} single-fact and {c['hits']}/{c['n']} crossed targets across 12 development groups. Its 32-way counts were {s['restricted_hits']}/{s['n']} and {c['restricted_hits']}/{c['n']}. The intervention replaces Qwen activations. A successful intervention establishes native access from that donor activation. Packet recall requires a separate test.")
    parts.append(f"The sweep specifies {len(SITES)} placements. Of those, {len(completed)} have all 360 signed intervention observations and {len(observed)-len(completed)} have at least one observation with incomplete coverage. The archive contains {len(rows)} baseline and intervention score rows, including {n_correct} recipient-correct restoration rows. Reciprocal wrong-donor scores and matched same/zero duplicates can refer to the same physical forward. [Raw rows](diagnostic/teacher_predictions.jsonl) · [Frozen specification](PROTOCOL.md)")
    if rows:
        base=[]
        for t in TASKS:
            for arm in ("intact","reset"):
                obs=list(by["baseline",t,arm].values())
                if obs:base.append((t,arm,f"{sum(x['winner']==x['target'] for x in obs)}/{len(obs)}",f"{sum(x['candidate_winner']==x['target'] for x in obs)}/{len(obs)}"))
        parts.extend(["## Baseline at matched positions",tbl(["Task","Input","Native unrestricted","32-way"],base)])
    table=[]; controls=[]; pair=[]; coverage=[]
    for n in SITES:
        measured=n in observed
        explicit=summary.get("sites",{}).get(n)
        if n in summary.get("wiring",{}):mark="Wiring passed" if summary["wiring"][n] else "Wiring failed"
        elif explicit:
            statuses=[explicit[t]["passes"] for t in TASKS]
            mark=("Diagnostic" if n=="L34.prefix" else "PASS" if all(statuses) else "FAIL")
        elif not measured:mark="Unmeasured"
        else:mark="Descriptive only"
        counts=[sum(len(by[n,t,a]) for t in TASKS) for a in ROLES]
        coverage.append((n,mark,*counts))
        if not measured:continue
        for task in TASKS:
            m=by[n,task,"correct"];reset=by["baseline",task,"reset"];donor=by["baseline",task,"intact"]
            eligible={}; g=defaultdict(list); hits=restricted=0
            for key,row in m.items():
                if key not in reset or key not in donor:raise ValueError("Missing paired baseline")
                target=row["target"]; delta=row["margin"]-reset[key]["margin"]; denom=donor[key]["margin"]-reset[key]["margin"]
                good=row["winner"]==target==donor[key]["winner"]
                hits+=row["winner"]==target; restricted+=row["candidate_winner"]==target
                if denom>.5:eligible[key]=delta/denom
                g[key[0]].append((delta, good and denom>.5 and delta/denom>=.5))
            whole=[a for a in g.values() if len(a)==TOTAL[task]//12]
            table.append((n,task,f"{len(m)}/{TOTAL[task]}",f"{hits}/{len(m)}" if m else "—",f"{restricted}/{len(m)}" if m else "—",
                         f"{sum(v>=.5 for v in eligible.values())}/{len(eligible)}" if eligible else "—",
                         f"{sum(all(ok for _,ok in a) for a in whole)}/{len(whole)}" if whole else "—"))
            if whole:pair.append((n,task,len(whole),avg_ci([np.mean([d for d,_ in a]) for a in whole])))
            cc=[]
            for arm in ("wrong","random","zero"):
                groups=defaultdict(list)
                for k,row in by[n,task,arm].items():
                    groups[k[0]].append(row["winner"]==row["target"])
                whole_controls=[a for a in groups.values() if len(a)==TOTAL[task]//12]
                cc.append(f"{sum(any(a) for a in whole_controls)}/{len(whole_controls)}" if whole_controls else "—")
            self_rows=by[n,task,"same"]
            if self_rows:
                self_bad=sum(r["winner"]!=reset[k]["winner"] or r["max_reset_logit_error"]>.001 for k,r in self_rows.items())
                cc.append(f"{self_bad}/{len(self_rows)}")
            else:cc.append("—")
            controls.append((n,task,*cc))
    parts.extend(["## Raw coverage and adjudication",tbl(["Placement","Registered disposition",*ROLES],coverage)])
    if table:
        parts.extend(["## Native answers and binary-margin restoration",
          "Native and 32-way counts use the fixed recipient answer. The R column counts paired restorations of at least half the original true-over-foil margin increase among eligible denominators greater than 0.5. Group successes require every reciprocal trial in the group to restore the correct donor word over the whole vocabulary and R ≥ 0.5. Incomplete placements contribute descriptive counts only.",
          tbl(["Placement","Task","Measured/trials","Native hits","32-way hits","R ≥ 0.5 / eligible","Successful / fully measured groups"],table),
          "## Patches as paired logit interventions","Each value is mean correct patch minus position-matched reset in true-over-foil logits. Intervals resample complete groups within a task 10,000 times at the frozen seed. For partial placements these observed groups are a computationally ordered subset. Their intervals cannot qualify an interface.",
          tbl(["Placement","Task","Complete groups","Paired logit gain [95%]"],pair),
          "## Counterfactual controls","Wrong, random and zero columns count complete groups in which at least one recipient answer was produced under the named control. Self counts individual same-reset restorations with either a changed unrestricted winner or a maximum absolute vocabulary logit difference above 0.001.",
          tbl(["Placement","Task","Wrong / groups","Random / groups","Zero / groups","Self discrepancies / rows"],controls)])
    synergy=summary.get("synergy",{})
    if synergy:
        parts.extend(["## Joint interaction",
                      "The interaction J is the joint true-over-foil gain minus the two singleton gains at the same positions. A positive value means superadditivity on this measured logit contrast.",
                      tbl(["Query positions/task","J [95%]"],[(k,f"{vals(v['mean'])} [{vals(v['ci95'][0])}, {vals(v['ci95'][1])}]") for k,v in synergy.items()])])
    else:parts.append("The required joint and constituent measurements did not yield a registered interaction estimate.")
    w=work.get("counts",{})
    parts.append(f"The diagnostic supervisor recorded {r['wall_seconds']:.3f} wall seconds, {r['cpu_seconds']:.3f} CPU seconds, a peak working set of {r['peak_bytes']/2**30:.3f} GiB and {r['logical_cpus']} logical CPUs. Its worker status was {r['status']}. "+
                 (f"The worker counted {w.get('native_forwards',0)} native forwards and {w.get('packet_forwards',0)} graft forwards across {w.get('native_token_positions',0)+w.get('packet_token_positions',0):,} token positions." if w else "Final worker operation counters were unavailable.")+
                 " [Supervisor receipt](diagnostic/resource.json)")
    return "\n\n".join(parts)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    result=report(a.archive)
    with a.out.open("x",encoding="utf-8",newline="\n") as stream:stream.write(result)
