"""Write the v1.7 native report from a completed archive; no model or development fitting."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np


NAMES=("historical","novelty","plain","delta","projection_only","writer_only","combined")
ARMS=("own","swapped","zero","reset")
SLOTS=(("single",0,"immediate"),("crossed",0,"immediate"),
       *(("crossed",n,kind) for n in (2,8,32) for kind in ("unrelated","competing")))
SCOPE=("restricted","unrestricted")


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.is_file() else []


def num(v,d=3):
    if v is None:return "—"
    if 0<abs(v)<10**-d:return f"{v:.2g}"
    return f"{v:.{d}f}"


def interval(est,scale=1,d=3):
    if est is None:return "—"
    return (num(scale*est["mean"],d)+" ["+num(scale*est["ci95"][0],d)+", "
            +num(scale*est["ci95"][1],d)+"]")


def exact(x):
    if len(x)!=4:return None
    all_means=[]
    for i in combinations_with_replacement(range(4),4):
        mult=24//math.prod(math.factorial(n) for n in Counter(i).values())
        all_means+=[fmean(x[j] for j in i)]*mult
    return dict(mean=fmean(x),ci95=np.percentile(all_means,[2.5,97.5]).tolist())


def tab(out,headers,rows):
    out.extend(["","| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"])
    count=0
    for r in rows:
        if len(r)!=len(headers):raise ValueError("Report cell count")
        out.append("| "+" | ".join(map(str,r))+" |");count+=1
    if not count:out.append("| "+" | ".join(["No observations"]+["—"]*(len(headers)-1))+" |")
    out.append("")


def stem(rep,t,n,c):
    return f"{rep}/{t}/{n}/{c}"


def label(t,n,c):
    if n==0:return "One fact" if t=="single" else "Crossed, immediate"
    return f"Crossed, {n} {c}"


def scopes(rows,arm):
    if not rows:return "—"
    return " / ".join(str(sum(r[arm][k]==r["target"] for r in rows)) for k in ("c","v"))+f" of {len(rows)}"


def dev_qual(selection,t):
    return bool(selection.get("intact_development_qualified",{}).get(t,False))


def index_raw(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["replicate"],r["tier"],r["delay"],r["condition"],r["model"]].append(r)
    return groups


def hit_values(rows,field,arms=ARMS):
    return " / ".join(str(sum(r["arms"][a][field]==r["target"] for r in rows)) for a in arms)


def stage_header(out,sel,s,groups):
    w=s.get("selected") or "unavailable";tier=s.get("tier") or "unavailable"
    statuses=Counter(s["gates"].values())
    out+=["# Native binding qualification, v1.7.0","",
          f"The registered decision was **{s['decision']}**. Development selected **{w}** and licensed the **{tier}** tier. The summary contains {s['counts']['native_rows']:,} native prediction rows. There were {statuses['PASS']} passing gates, {statuses['FAIL']} failing gates and {statuses['BLOCKED']} blocked gates. [Preregistered criteria](PROTOCOL.md) · [Machine-readable estimates](summary.json)",""]
    for rep in ("A","B"):
        group=groups.get((rep,"single",0,"immediate",w),[])
        if not group:continue
        n=len(group)
        c=hit_values(group,"c",("own","swapped","zero"))
        v=hit_values(group,"v",("own","swapped","zero"))
        intact=s.get("competence",{}).get(rep+"/single",{}).get("intact")
        contextual=(f" Untouched Qwen with the statement in context recovered {intact['unrestricted']}/{intact['n']} unrestricted." if intact else "")
        out.append(f"In replication {rep}, own, swapped and zero packet banks recovered {c} of {n} candidate answers and {v} of {n} unrestricted answers on the immediate one-key test."+contextual)
    low=s.get("tier")=="single"
    if low:
        cc=s.get("competence",{})
        benchmarks=[cc.get(rep+"/crossed",{}).get("intact") for rep in ("A","B")]
        if all(benchmarks):
            out.extend(["",f"Intact unrestricted two-fact recall was {benchmarks[0]['unrestricted']}/{benchmarks[0]['n']} in A and {benchmarks[1]['unrestricted']}/{benchmarks[1]['n']} in B. The curriculum stopped at one fact. The selected adapter therefore has no held-out estimate of crossed binding D, of loss over delay, or of interference from a competing final statement. The separately preregistered historical stage audit can address observability on these crossed streams."])
    contrasts=[];identical=total=0;baseline_hits=shared_hits=0
    def uid(r):return r["context"],r["assignment"],r["query"]
    for rep in ("A","B"):
        hist={uid(r):r for r in groups.get((rep,"single",0,"immediate","historical"),[])}
        diffs=[]
        for r in groups.get((rep,"single",0,"immediate",w),[]):
            if uid(r) not in hist:continue
            before=hist[uid(r)]["arms"]["own"];after=r["arms"]["own"]
            identical+=int(before["v"]==after["v"]);total+=1
            diffs.extend(abs(a-b) for a,b in zip(before["scores"],after["scores"],strict=True))
        if diffs:contrasts.append(rep+" "+num(max(diffs),6))
        for r in groups.get((rep,"single",0,"immediate","plain"),[]):
            if r["arms"]["own"]["c"]==r["target"]:
                baseline_hits+=1
                shared_hits+=int(all(r["arms"][a]["c"]==r["target"] for a in ("swapped","zero","reset")))
    if total:
        out+=["",f"The selected and historical native heads returned the same unrestricted winner on {identical}/{total} matched correct-bank trials. Their maximum absolute candidate-logit differences by panel were "+", ".join(contrasts)+f". The plain recurrent baseline had {baseline_hits} correct-bank candidate hit(s). Its swapped, zero and seeded controls also returned the correct candidate on {shared_hits} of those trial(s)."]
    out+=["","The numerator counts paired score rows. One-key cells contain four contexts with two reciprocal assignments each. A complete crossed cell contains four contexts with two assignments and both queries, for 16 rows. Distinct configurations and controls see the same cases. The fixed word bank contains 32 candidates per split, including eight primary crossed targets. [Panels and exact denominators](PANELS.md)"]
    out+=["","## Development decisions and intact competence","",
          "Before qualification, the fit was restricted to training contexts and frozen using the development selection rule. Development selects the model with lowest own-bank full-vocabulary cross-entropy. For a two-key native binding claim the crossed tier must have been opened. A gated-off tier has no native evaluation result. Intact Qwen still receives both immediate benchmark tasks in each replication. An unrestricted claim requires at least 80% intact unrestricted recall in both development and that replication."]
    gates=sel.get("gates",{});dt=[]
    for t in ("single","crossed","delays"):
        info=gates.get(t,{})
        if not info:
            dt.append([t,"unavailable","—","—"]);continue
        dt.append([t,info.get("status","—"),info.get("selected","—"),info.get("reason",info.get("progression_scope","—"))])
    tab(out,["Development tier","Decision","Chosen configuration","Progression basis or blocking reason"],dt)


def competent(out,s,sel,competence):
    rows=[]
    def intv(raw,ctx,win):
        clusters=defaultdict(list)
        for r in raw:clusters[r[ctx]].append(float(win(r)==r["target"]))
        return interval(exact([fmean(x) for x in clusters.values()]),100,2)
    for t in ("single","crossed"):
        d=sel.get("intact_development_controls",{}).get(t,[])
        if d:
            rows.append(["Dev",t,len(d),"—",str(sum(r["winner"]==r["target"] for r in d)),intv(d,"context_id",lambda r:r["winner"]),"—","PASS" if dev_qual(sel,t) else "FAIL"])
        for rep in ("A","B"):
            x=[r for r in competence if r["replicate"]==rep and r["tier"]==t]
            g=s["gates"].get(stem(rep,t,0,"immediate")+"/intact_competence","BLOCKED")
            rows.append([rep,t,len(x),sum(r["intact"]["c"]==r["target"] for r in x),sum(r["intact"]["v"]==r["target"] for r in x),
                         intv(x,"context",lambda r:r["intact"]["v"]),scopes(x,"untouched_reset"),g])
    tab(out,["Panel","Task","n","Intact 32-way hits","Intact unrestricted hits","Intact full % [CI]","Query-only 32 / full hits","80% unrestricted competence"],rows)


def endpoint_gates(out,s,sel):
    out+=["## Decisions by panel and endpoint","",
          "Candidate and unrestricted thresholds are 50% and 25%, respectively, with positive paired lower 95% limits for own minus both swapped and zero accuracy. The crossed interaction uses four signed vocabulary-logit differences. Positive evidence requires its lower endpoint above zero. In the one-fact design the corresponding statistic measures preference for the correct bank and cannot test key–value binding. Each CI uses all 256 ordered resamples of four whole context families. The two replications are evaluated separately.","",
          "A zero immediate accuracy makes the retained fraction undefined. For an otherwise eligible delayed cell the registered implementation then fails the retention gate. A blocked native gate has no eligible conclusion, which can occur when curriculum did not reach the endpoint, data are incomplete, the intact prerequisite failed, or a mediation contrast had the wrong sign."]
    gates=s["gates"];w=s.get("selected")
    outrows=[];stats=[]
    for rep in ("A","B"):
        for t,n,c in SLOTS:
            k=stem(rep,t,n,c);g=lambda x:gates.get(k+"/"+x,"BLOCKED")
            cell=s["cells"].get(k+"/"+str(w))
            enabled=(t=="single" or s["tier"] in ("crossed","delays")) and (n==0 or s["tier"]=="delays")
            if cell is None:
                why="tier not licensed" if not enabled else "no complete four-context cell"
            elif not dev_qual(sel,t):
                why="development intact prerequisite failed"
            elif g("intact_competence")!="PASS":
                why="qualification intact prerequisite failed"
            else:why="immediate or delayed endpoint measured"
            binding="crossed_D" if t=="crossed" else "single_bank_margin"
            outrows.append([rep,label(t,n,c),g("intact_competence"),g("restricted"),g("unrestricted"),g(binding),
                            g("first_read_mediation") if not n else "—",g("retention_restricted") if n else "—",
                            g("retention_unrestricted") if n else "—",why])
            if cell:
                stats.append([rep,label(t,n,c),*[interval(cell.get(f"own-{a}/{sc}"),100,2) for sc in SCOPE for a in ("swapped","zero")],
                              interval(cell["own/margin"])])
    tab(out,["Rep.","Endpoint","Intact","32-way","Unrestricted","Margin / D","Mediation","Retained 32","Retained full","Interpretation"],outrows)
    tab(out,["Rep.","Measured endpoint","32 gain vs donor (pp)","32 gain vs zero (pp)","Full gain vs donor (pp)",
             "Full gain vs zero (pp)","Own cue margin or crossed D (logits)"],stats)


def record_table(out,s,groups):
    out+=["## All evaluated native interfaces","",
          "Each four-entry count is ordered own / swapped / literal-zero / reset-to-seeded-bank. Untouched Qwen sees either the full ordinary prompt or only the query, and is reported separately. Candidate losses use the 32-way normalization. Full-vocabulary losses use the archived log partition. All losses are in nats per answer. The native cue margin equals D in the crossed design and the signed bank preference in the one-key design."]
    for rep in ("A","B"):
        rows=[]
        for t,n,c in SLOTS:
            for model in NAMES:
                k=stem(rep,t,n,c)+"/"+model
                score=s["cells"].get(k);raw=groups.get((rep,t,n,c,model),[])
                if not raw:continue
                if score:
                    own=[interval(score["own/"+tag]) for tag in ("margin","candidate_ce","nll")]
                else:own=["incomplete"]*3
                rows.append([label(t,n,c),model,len(raw),hit_values(raw,"c"),hit_values(raw,"v"),*own])
        out+=["",f"### Replication {rep}",""]
        tab(out,["Endpoint","Configuration","n","Candidate hits","Unrestricted hits","Own margin [CI]","Own candidate loss [CI]","Own full loss [CI]"],rows)


def controls(out,raw):
    out+=["## Ordinary-context and swapped-read controls","",
          "The replay baseline sees each complete stored passage with the ordinary context present. The untouched reset baseline sees only the key query. For complete licensed cells its denominator equals the native denominator. These comparisons use the actual measured prompts at each delay. The donor-restoration intervention keeps the donor’s other computations and substitutes the recipient’s final-position first-splice read output."]
    grouped=defaultdict(list)
    for r in raw:grouped[r["replicate"],r["tier"],r["delay"],r["condition"]].append(r)
    rows=[]
    for rep in ("A","B"):
        for t,n,c in SLOTS:
            vals=grouped.get((rep,t,n,c),[])
            if vals: rows.append([rep,label(t,n,c),scopes(vals,"intact"),scopes(vals,"untouched_reset")])
    tab(out,["Rep.","Licensed endpoint","Ordinary replay 32 / full","Untouched reset 32 / full"],rows)


def mediation_retention(out,s):
    w=s.get("selected")
    med=[];ret=[]
    for rep in ("A","B"):
        for t,n,c in SLOTS:
            k=stem(rep,t,n,c)
            cell=s["cells"].get(k+"/"+str(w))
            if not cell:continue
            if n==0:
                med.append([rep,t,interval(cell.get("own-swapped/margin")),interval(cell.get("restore-swapped/margin")),
                            interval(cell.get("restore_above_half_contrast")),s["gates"][k+"/first_read_mediation"]])
                continue
            base=s["cells"].get(stem(rep,t,0,"immediate")+"/"+str(w))
            for sc in SCOPE:
                original=base["own/"+sc]["mean"] if base else 0
                now=cell["own/"+sc]["mean"]
                ret.append([rep,label(t,n,c),sc,num(original*100,2),num(now*100,2),
                            num(now/original,3) if original>0 else "unestimable",
                            interval(cell.get("retained_minus_80pct/"+sc),100,2),s["gates"][k+"/retention_"+sc]])
    tab(out,["Rep.","Immediate task","Own − donor (logits)","Restored − donor [CI]","Restoration above half of own − donor [CI]","Mediation gate"],med)
    out+=["","## Retention over cue-free chunks","",
          "A delayed success requires at least 80% of immediate recall in the same answer space. The paired contrast is delayed accuracy minus 0.8 times immediate accuracy, in percentage points. A competing endpoint replaces only the final, length-matched chunk of its otherwise shared prefix."]
    if ret:
        tab(out,["Rep.","Delay","Scope","Immediate %","Delayed %","Delayed / immediate","Paired contrast (pp)","Gate"],ret)
    else:
        out.append("No complete licensed native delay endpoint is available. The decay schedule has no measured native retention rate in this campaign.")


def edit_table(out,s):
    recs=[]
    for model in NAMES:
        for scope in SCOPE:
            row=s["development_edits"].get(model+"/"+scope)
            if not row:continue
            n=row["edited_queries"]
            recs.append([model,scope,n,row["old_correct"],row["new_correct"],num(row["target_preference_shift"]),
                         row["collateral_queries"],row["collateral_at_risk"],row["collateral_breaks"],
                         num(row["break_rate"],2) if row["break_rate"] is not None else "unestimable"])
    out+=["","## Target edits and collateral breakage","",
          "These measurements use two development contexts after candidate selection. A single edit replaces one value and leaves the other fact unchanged. Target preference shift is the post-edit minus pre-edit change in the replacement-minus-old value logit gap. A collateral break counts only when the unchanged answer was correct before the edit and then became wrong. The columns distinguish total collateral queries from that at-risk denominator. These are developmental diagnostics with no new held-out effect claim. [Edit protocol](edits17.py)"]
    tab(out,["Model","Scope","Edited n","Old cue correct","New cue correct","Target preference shift (logits)",
             "Collateral n","At risk","Broke","Break rate"],recs)


def language_table(out,s,raw):
    rows=[]
    for form in ("intact","reset"):
        cases=[r for r in raw if r["form"]==form]
        if not cases:continue
        names=list(dict.fromkeys(["historical",s.get("selected")]))
        for m in names:
            if not m or m not in cases[0]["models"]:continue
            def loss(z):return z["logsumexp"]-z["target_logit"]
            base=[r["untouched"] for r in cases]; own=[r["models"][m] for r in cases]
            rows.append([form,m,len(cases),sum(z["v"]==r["target"] for z,r in zip(base,cases)),
                         sum(z["v"]==r["target"] for z,r in zip(own,cases)),
                         num(fmean(map(loss,base))),num(fmean(map(loss,own))),
                         interval(s["language"].get(form+"/"+m)),s["gates"].get("language/"+form,"BLOCKED") if m==s.get("selected") else "comparator"])
    out+=["","## Ordinary-language preservation","",
          "One final token is scored for each of eight independently authored passages, under full and suffix-reset context. Excess loss is the selected or historical graft’s mean unrestricted negative log probability minus untouched Qwen’s mean, in nats. The paired 95% interval uses 20,000 fixed-seed passage resamples. The selected model passes each language gate at no more than +0.25 nats mean excess. This is a small preservation assay."]
    tab(out,["Input","Model","n","Untouched hits","Model hits","Untouched loss","Model loss","Excess loss [CI]","Gate"],rows)


def main(args):
    folder=args.campaign; pkg=args.package
    s=read(args.summary or folder/"summary.json")
    if not s:raise ValueError("Missing finalized summary")
    selected=read(folder/"development"/"selection.json")
    raw=lines(folder/"native"/"native.jsonl");baseline=lines(folder/"native"/"context.jsonl")
    lang=lines(folder/"native"/"language.jsonl");intact=lines(folder/"native"/"competence.jsonl")
    if {"native_rows":len(raw),"context_rows":len(baseline),"language_rows":len(lang)}!=s["counts"]:
        raise ValueError("Report row counts disagree with the frozen summary")
    out=[];groups=index_raw(raw)
    stage_header(out,selected,s,groups);competent(out,s,selected,intact);endpoint_gates(out,s,selected)
    record_table(out,s,groups);controls(out,baseline);mediation_retention(out,s);edit_table(out,s);language_table(out,s,lang)
    out+=["","## Scope of the evidence","",
          "The unrestricted winning ID and vocabulary log partition are archived along with all 32 candidate logits. Candidate rankings and candidate/full probabilities of the actual answer can be replayed. Recomputing a vocabulary winner outside those 32 candidates requires the privately held checkpoint or full logits. A significant one-key bank contrast would not establish key-dependent retrieval, and a positive crossed D alone would not establish complete native recall. A finite-state bound or a bank geometry difference also cannot satisfy the prediction gates. The historical write-stage audit examines a separate fixed mechanism on the same panels. There was one shared training seed. The two independent qualification replications test new names, values and text families. [Native predictions](native/native.jsonl) · [Unconditional competence](native/competence.jsonl) · [Ordinary context](native/context.jsonl) · [Postselection edits](native/development_edits.jsonl) · [Language data](native/language.jsonl)"]
    with args.out.open("x",encoding="utf8",newline="\n") as dst:dst.write("\n".join(out).rstrip()+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",type=Path,required=True)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--summary",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
