"""Render descriptive tables from the already scored archive. No model or holdout manifest is read."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np


CELLS = ((0,"immediate"), *((n,s) for n in (2,8,32) for s in ("unrelated","competing")))
WRITES = ("ordinary","gated","frozen_before_second","frozen_after_both")
READS = ("original","selected")
ARMS = ("own","swapped","zero","reset")
TITLE = {"ordinary":"ordinary","gated":"novelty-gated","frozen_before_second":"frozen after fact 1",
         "frozen_after_both":"frozen after both"}


def fetch(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def lines(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def fmt(x,p=3):
    if x is None or not math.isfinite(x):
        return "—"
    if x and abs(x)<10**(-p):
        return f"{x:.2g}"
    return f"{x:.{p}f}"


def interval(obj, scale=1, p=2):
    if not obj:
        return "—"
    return f"{fmt(obj['mean']*scale,p)} [{fmt(obj['ci95'][0]*scale,p)}, {fmt(obj['ci95'][1]*scale,p)}]"


def ci(values,draws=20000):
    if not values:
        return None
    x=np.array(values)
    samples=np.random.default_rng(160621).integers(len(x),size=(draws,len(x)))
    return dict(mean=float(x.mean()),ci95=np.quantile(x[samples].mean(1),[.025,.975]).tolist())


def table(out, headers, records):
    out.extend(["","| "+" | ".join(headers)+" |","|"+"|".join(["---"] * len(headers))+"|"])
    count=0
    for row in records:
        if len(row)!=len(headers):
            raise ValueError("Invalid report table")
        out.append("| "+" | ".join(str(s) for s in row)+" |")
        count+=1
    if not count:
        out.append("| "+" | ".join(["No complete observations"] + ["—"]*(len(headers)-1))+" |")
    out.append("")


def label(delay,cond):
    return "0" if delay==0 else f"{delay} {cond}"


def lane(row,arm):
    v=row["arms"][arm]; ids=row["candidates"]; target=row["cue"]
    arr=np.asarray(v["scores"],dtype=float)
    assert v["c"]==ids[int(arr.argmax())]
    assert abs(arr[ids.index(target)]-v["true_logit"])<1e-4
    ce=float(np.logaddexp.reduce(arr-v["true_logit"]))
    return dict(c=int(v["c"]==target),v=int(v["v"]==target),ce=ce,nll=v["logsumexp"]-v["true_logit"],
                m=v["true_logit"]-v["donor_logit"],binding=v["true_logit"]-v["other_logit"])


def findings(out,groups,final,controls,summary):
    def metric(d,c,arm,key):
        rows=[r for rep in ("A","B") for fact in (0,1) for r in groups.get((rep,d,c,"gated","selected",fact),[])]
        return f"{sum(r['metrics'][arm][key] for r in rows)}/{len(rows)}"
    def geom(d,c,write,key):
        values=[r["geometry"][key] for r in final if (r["delay"],r["condition"],r["write"])==(d,c,write)]
        return fmt(mean(values),4) if values else "—"
    d0=[r for r in controls if r["delay"]==0 and r["intact"] is not None]
    if not d0:
        return
    intact=" and ".join(f"{sum(r['intact'][k]==r['cue'] for r in d0)}/{len(d0)}" for k in ("c","v"))
    out.extend(["","## Findings","","The selected read with gated writes recalled "
                +metric(0,"immediate","own","c")+" cues from the registered candidates immediately. Swapping banks gave "
                +metric(0,"immediate","swapped","c")+". At 32 chunks, own and donor respectively scored "
                +metric(32,"unrelated","own","c")+" and "+metric(32,"unrelated","swapped","c")+" on unrelated endings, and "
                +metric(32,"competing","own","c")+" and "+metric(32,"competing","swapped","c")+" on competing endings. "
                +"Their unrestricted own-bank scores at immediate, unrelated-32 and competing-32 were "
                +", ".join(metric(d,c,"own","v") for d,c in ((0,"immediate"),(32,"unrelated"),(32,"competing")))
                +". Untouched Qwen with both facts present at immediate query scored "+intact+" in candidate and unrestricted recall.",
                "",
                "After 32 unrelated chunks, mean closed-loop twin distance was "+geom(32,"unrelated","ordinary","distance")
                +" with ordinary writes and "+geom(32,"unrelated","gated","distance")+" with gated writes. The gated bank retained a relative separation of "
                +geom(32,"unrelated","gated","relative_distance")+" and a cosine of "+geom(32,"unrelated","gated","alignment_to_initial")
                +" with its immediate twin contrast. This persistent difference did not meet the native accuracy and bank-swap criteria. At the longest delay the ordinary difference approaches numerical precision, making its angular direction a poor diagnostic.",
                ""])
    for c in ("unrelated","competing"):
        both=[summary.get("cells",{}).get(f"{rep}/32/{c}/gated/selected/all",{}).get("own/M") for rep in ("A","B")]
        if all(both):
            out.append(f"At the 32-chunk {c} endpoint, the selected native margin in logits was "+
                       interval(both[0],p=3)+" in A and "+interval(both[1],p=3)+" in B.")
    out+=["","The sign convention makes a negative margin a preference for the twin foil. The negative interval in replication B at both long-delay endpoints did not replicate in A. The two endings share their prefix and are paired measurements. [Native query predictions](qualification/qualification_predictions.jsonl) · [Untouched controls](qualification/context_controls.jsonl) · [Closed-loop bank geometry](qualification/qualification_geometry.jsonl) · [Crossed-fact development geometry](development/retention_geometry.jsonl) · [Language predictions](qualification/language_predictions.jsonl)",""]


def totals(rows,arm):
    return {key:(sum if key in ("c","v") else mean)(r["metrics"][arm][key] for r in rows)
            for key in ("c","v","ce","nll","m","binding")}


def quadruple(group,key,digits=2):
    if not group:
        return "—"
    return " / ".join(str(group[a][key]) if key in ("c","v") else fmt(group[a][key],digits) for a in ARMS)


def collect(raw):
    groups=defaultdict(list)
    targets={(r["replicate"],r["trial_id"],r["fact"]):r["cue"] for r in raw}
    for r in raw:
        r["metrics"]={arm:lane(r,arm) for arm in ARMS}
        r["foil"]=targets.get((r["replicate"],r["donor_trial_id"],r["fact"]))
        key=(r["replicate"],r["delay"],r["condition"],r["write"],r["read"],r["fact"])
        groups[key].append(r)
    return groups


def native_tables(out,groups,summary):
    out.extend(["## Native recall at the fixed query","",
      "Each policy was queried separately for the first and second stored fact. Correct, donor, zero, and reset in that order refer to the recipient bank, its matched twin, a literal zero bank, and the graft’s initial packet seed. An untouched query-only model is reported in the context controls below. Candidate selection uses the registered random order of 32 alternatives. Unrestricted winners come from the entire vocabulary.",
      "","The following gate rows use the selected read with the novelty-gated writer and pool both facts within each twin. Entries in the gain columns are percentage points with pointwise paired 95% intervals. Each complete replication contains six independent twins and 24 queried facts across twelve lanes."])
    gate_rows=[]
    for rep in ("A","B"):
        for d,c in ((0,"immediate"),(32,"unrelated"),(32,"competing")):
            key=f"{rep}/{d}/{c}/gated/selected/all"
            means=summary.get("cells",{}).get(key,{})
            cases = [r for f in (0,1) for r in groups.get((rep,d,c,"gated","selected",f),[])]
            values=summary.get("gates",{}).get(f"{rep}/native/{d}/{c}",{})
            if not cases:
                continue
            totals_by_arm={a:totals(cases,a) for a in ARMS}
            gate_rows.append([rep,label(d,c),len(cases),quadruple(totals_by_arm,"c"),quadruple(totals_by_arm,"v"),
                              *[interval(means.get("own-"+a+"/"+m),100) for m in ("c","v") for a in ("swapped","zero")],
                              values.get("status","INCOMPLETE")])
    table(out,["Rep.","Delay","n","32-way hits","Unrestricted hits","32 gain vs donor","32 gain vs zero",
               "Full gain vs donor","Full gain vs zero","Gate"],gate_rows)
    out.extend(["### Errors on the selected read with gated writes","",
        "These own-bank counts partition mistakes into predictions of the queried key’s donor cue, the recipient’s other fact, and every other wrong token. The registered candidate sets for different keys are disjoint, so the other-fact confusion is observable only with an unrestricted winner. Counts below pool the two independent replications."])
    tally=[]
    for d,c in CELLS:
        picked=[r for rep in ("A","B") for fact in (0,1) for r in groups.get((rep,d,c,"gated","selected",fact),[])]
        if not picked:
            continue
        for scope in ("c","v"):
            hits=other=donor=0
            for r in picked:
                win=r["arms"]["own"][scope]
                hits+=int(win==r["cue"]); other+=int(win==r["other_cue"]); donor+=int(win==r["foil"])
            tally.append([label(d,c),"32" if scope=="c" else "full",len(picked),hits,donor,other,len(picked)-hits-other-donor])
    table(out,["Delay","Scope","n","Correct","Twin cue","Other stored fact","Other wrong answer"],tally)
    out.extend(["### All registered interfaces and both fact positions","",
        "Each cell uses twelve lanes per fact in each complete replication. Each four-entry column orders own, donor, zero and seeded-reset controls. Two different losses are reported in natural-log units per query. M is the mean true-minus-twin logit difference, which equals the symmetric cue margin when both reciprocal lanes are present. Every arm’s five metrics and the paired control contrasts carry intervals in the machine-readable summary. [All estimates](summary.json)"])
    for rep in ("A","B"):
        out+=["",f"<details><summary>Replication {rep}, per-fact counts, losses and margins</summary>",""]
        details=[]
        for d,c in CELLS:
            for write in WRITES:
                for read in READS:
                    for fact in (0,1):
                        key=(rep,d,c,write,read,fact)
                        cases=groups.get(key,[])
                        if not cases:
                            continue
                        m={a:totals(cases,a) for a in ARMS}
                        details.append([label(d,c),TITLE[write],read,fact+1,len(cases),
                                        *[quadruple(m,k) for k in ("c","v","ce","nll","m")]])
        table(out,["Delay","Write policy","Read","Fact","n","32-way hits","Full hits","32-way CE (nats)",
                   "Full CE (nats)","M (logits)"],details)
        out.extend(["</details>",""])


def controls_table(out,raw):
    out.extend(["## Untouched Qwen with and without ordinary history","",
        "The intact prompt contains both original storage chunks, the actual intervening chunks, and the queried key in a single ordinary context. The delayed intact sample consists of the first whole twin in each replication. Untouched reset sees only that query key. For each fact and replication the immediate intact denominator is twelve and the delayed intact denominator is two. M is the signed true-minus-twin-foil logit preference."])
    by=defaultdict(list)
    for r in raw:
        for name in ("intact","untouched_reset"):
            arm=r.get(name)
            if arm is None: continue
            sample={**r,"arms":{name:arm}}
            by[r["replicate"],r["delay"],r["condition"],r["fact"],name].append(lane(sample,name))
    detail=[]
    for rep in ("A","B"):
        for d,c in CELLS:
            for fact in (0,1):
                line=[rep,label(d,c),fact+1]
                for a in ("intact","untouched_reset"):
                    vals=by.get((rep,d,c,fact,a),[])
                    if not vals:
                        line+=["—"]*4; continue
                    line+=[f"{sum(x['c'] for x in vals)} / {sum(x['v'] for x in vals)} of {len(vals)}",
                           fmt(mean(x["ce"] for x in vals)),fmt(mean(x["nll"] for x in vals)),fmt(mean(x["m"] for x in vals))]
                detail.append(line)
    table(out,["Rep.","Delay","Fact","Intact 32 / full","Intact CE32","Intact CEfull","Intact M",
               "Reset 32 / full","Reset CE32","Reset CEfull","Reset M"],detail)


def gates_table(out,s):
    out+=["## Preregistered decisions","",
      "The published criteria require both input replications for native and repair effects. The native gate requires at least 50% candidate recall, 25% unrestricted recall, and a positive lower paired confidence limit over both donor and literal zero in both answer spaces. The read-repair gate requires a 10-point unrestricted gain over the original read at immediate ordinary storage. Retention uses the original read to isolate its contribution. The language preservation tolerance is 0.25 nats excess over untouched Qwen. [Full threshold definitions](PROTOCOL.md)"]
    decisions=[]
    for tag,g in s.get("gates",{}).items():
        if "/native/" in tag:
            continue
        text=[]
        for k,v in g.items():
            if k=="status" or not isinstance(v,dict) or "mean" not in v:
                continue
            unit=" nats" if k=="excess_nats" else " pp"
            text.append(k.replace("_"," ")+" "+interval(v,1 if unit==" nats" else 100)+unit)
        decisions.append([tag,g["status"],", ".join(text) or "See associated receipts"])
    table(out,["Decision","Outcome","Paired estimates [95% interval]"],decisions)


def geometry_tables(out,development,final):
    out+=["## What persisted in the bank","",
          "Development elicited the five sparse deposits of each unique chunk from an independent literal-zero incoming state, then applied the same proposal sequence to crossed factual histories. This permits exact interventions on one cue while its other fact is fixed. Qualification ran all five splices of ordinary and novelty-gated writers in closed loop. Later deposits could depend on both prior states and read-induced residual shifts. At each probed delay the competing and unrelated last chunks shared their entire prior stream. [Derivation and numerical checks](RETENTION_MATH.md)",
          "","D is the observed Frobenius distance between twin banks. The common ordinary reference is 0.9 raised to the number of splice updates times the immediate twin difference. The signed contributions to actual contrast are the propagated initial difference, differential deposits, and differential gate coefficients. Columns give their norms separately. The common deposit is the norm of the mean absolute deposited component across twins. These quantities can change while the ordinary output head keeps predicting the wrong cue."]
    for heading,rows in (("C · Fixed proposals",development),("D · Actual closed-loop trajectories",final)):
        out+=["",f"### {heading}",""]
        by=defaultdict(list)
        for row in rows:
            by[(row["delay"],row["condition"],row["write"])].append(row)
        records=[]
        for d,c in CELLS:
            for write in WRITES:
                group=by.get((d,c,write),[])
                if not group: continue
                def avg(k):
                    return fmt(mean(x["geometry"][k] for x in group),4)
                def peak(k):
                    return fmt(max(x["geometry"][k] for x in group),4)
                facts=[]
                if heading.startswith("C"):
                    for k in ("first_main_norm","second_main_norm","interaction_norm"):
                        facts.append(fmt(mean(x["factorial"][k] for x in group),4))
                records.append([label(d,c),TITLE[write],len(group),avg("distance"),avg("relative_distance"),
                                avg("old_contrast_norm"),avg("differential_deposit_norm"),avg("differential_gate_norm"),
                                avg("common_deposit_norm"),avg("survival_mean"),peak("deviation_from_common_ordinary_max_abs"),
                                peak("closure_max_abs"),*facts])
        columns=["Delay","Write","Twins","D","Relative D","Initial contrast term","Deposit term","Gate term",
                 "Common deposit","Mean slot survival","Max deviation from ordinary common reference","Max additive error"]
        if heading.startswith("C"):
            columns+=["Fact 1 main norm","Fact 2 main norm","Interaction norm"]
        table(out,columns,records)
        if rows:
            out.append(f"The maximum per-slot bound excess in this regime was {fmt(max(x['geometry']['bound_excess'] for x in rows),7)}. Frozen arms have a distinct acquisition anchor and retain it exactly. Slot survival includes inactive slots. The numerical limit on the differential reconstruction check was 0.000002.")
            if heading.startswith("D"):
                out.append("The two cues both change in a swapped-bank comparison. This geometry does not isolate the contribution of each fact or establish native access to it.")
    out+=["","Each additional chunk has five splice updates. Under equal subsequent proposals the ordinary isolated amplitude for 2, 8 and 32 chunks is "+", ".join(fmt(0.9**(5*k),6) for k in (2,8,32))+", respectively. Absolute differences at the longest delay can approach float32 resolution. Neither the bound on slot norms nor the common-proposal contraction establishes correct memory."]


def matched_summary(by_rep):
    """Equal-rep pooled estimate with independent whole-twin resampling in A and B."""
    vectors=[np.array([v for _,v in sorted(by_rep.get(rep,{}).items())],dtype=float) for rep in ("A","B")]
    if not any(len(a) for a in vectors):
        return "—"
    if any(len(a)!=6 for a in vectors):
        xs=np.concatenate(vectors)
        return f"{fmt(float(xs.mean()))} ({len(xs)} defined)"
    rng=np.random.default_rng(160621)
    boot=[]
    for vals in vectors:
        idx=rng.integers(len(vals),size=(20000,len(vals)))
        boot.append(vals[idx].mean(1))
    est=dict(mean=float(np.concatenate(vectors).mean()),ci95=np.quantile(.5*(boot[0]+boot[1]),[.025,.975]))
    return interval(est,p=3)


def margin_geometry(out,final,groups,selected):
    out+=["## Direction of the surviving contrast and native cue preference","",
          "For each twin, the direction reference is its own write policy’s immediate difference between the two post-acquisition banks. Alignment is the cosine of that reference with the delayed twin difference. Relative separation divides the delayed twin distance by the mean of the two bank norms. A zero vector has no direction. Such twins are excluded from alignment; zero combined bank norm is excluded from relative separation. Undefined comparisons show their available denominator.",
          "",
          "For the same query and key, define a native preference as the true cue’s logit minus its twin foil’s logit. Subtract the preference obtained with the swapped bank from the preference with the correct bank. The symmetric native margin M is one half of this difference, averaged over both reciprocal lanes and both keys. The unhalved correct-minus-swapped preference is 2M. This identity follows from exact reciprocal scoring. Each row below gives independently stratified whole-twin 95% bootstrap intervals for the two geometry metrics and M. The unmodified native read is held fixed across writer policies and delays."]
    by=defaultdict(list)
    for r in final:
        by[r["delay"],r["condition"],r["write"]].append(r)
    distinct=selected not in ("original",None)
    records=[]
    for delay,cond in CELLS:
        for write in WRITES:
            unit=by.get((delay,cond,write),[])
            if not unit:
                continue
            geom={}
            for k in ("alignment_to_initial","relative_distance"):
                per_rep=defaultdict(dict)
                for r in unit:
                    g=r["geometry"]
                    if (k=="alignment_to_initial" and g["zero_current_or_initial_direction"]) or (k=="relative_distance" and not g["mean_bank_norm"]):
                        continue
                    per_rep[r["replicate"]][r["context_id"]]=g[k]
                geom[k]=matched_summary(per_rep)
            margins=[]
            for read in (READS if distinct else ("original",)):
                by_rep=defaultdict(dict)
                for rep in ("A","B"):
                    twins=defaultdict(list)
                    for f in (0,1):
                        for r in groups.get((rep,delay,cond,write,read,f),[]):
                            pref=r["metrics"]
                            twins[r["context_id"]].append(.5*(pref["own"]["m"]-pref["swapped"]["m"]))
                    by_rep[rep]={i:mean(v) for i,v in twins.items() if len(v)==4}
                margins.append(matched_summary(by_rep))
            records.append([label(delay,cond),TITLE[write],len(unit),geom["alignment_to_initial"],geom["relative_distance"],*margins])
    header=["Delay","Write","Twins","Alignment to immediate [CI]","Relative separation [CI]","Original native M, logits [CI]"]
    if distinct:
        header.append("Selected native M, logits [CI]")
    table(out,header,records)
    if not distinct:
        out+=["The selected and original native interfaces are identical in this comparison."]
    out+=["",
          "Holding the incoming bank after both ordinary acquisitions preserves the same native query input at every later delay. Its outcomes are reused exactly. Freezing after the first fact also prevents a second write, providing a baseline for what the first acquisition alone can answer. A decline with an updating writer and unchanged read identifies sensitivity of that read to the changed bank. It does not separate loss of cue information from movement into a representation the fixed reader handles poorly. Relative distance can fall when a common deposited component enlarges the bank norms, even when some cue difference survives. Alignment can stay high while the cue difference shrinks.",
          "",
          "The correct and swapped banks exchange both facts at once. A positive native M establishes a preference between those streams in this assay. The other-fact logit and the two separately queried keys provide evidence on binding. A bank displacement or positive margin alone cannot tell whether the bank preserves a particular key–value association, whether a different reader could recover it, or whether the unrestricted head will emit the correct token. The development factorial varies one stored cue at a time only under the fixed-proposal regime. The two closed-loop cues cannot be separated by that developmental contrast."]


def language_table(out,data,raw):
    out+=["## Ordinary-language preservation","",
          "The eight benign passages contribute one teacher-forced next-token target apiece. Intact uses the full ordinary context, reset uses the suffix only, and carried also supplies the graft’s separately encoded prefix bank. The untouched baseline for carried is the same suffix-only baseline. All losses and differences below are nats per target. The intervals resample the same passages together across arms."]
    records=[]
    for form in ("intact","reset","carried"):
        vals=data.get(form,{})
        rows=sorted((r for r in raw if r["form"]==form),key=lambda r:r["trial_id"])
        if not vals:
            continue
        n=len(rows)
        baseline=ci([r["arms"]["original"]["nll"]-r["arms"]["untouched"]["nll"] for r in rows])
        hits=" / ".join(str(sum(r["arms"][name]["v"]==r["target"] for r in rows)) for name in ("untouched","original","selected"))
        records.append([form,n,hits,*[interval(vals.get(arm+"/nll")) for arm in ("untouched","original","selected")],
                        interval(baseline),interval(vals.get("selected-untouched/nll")),interval(vals.get("selected-original/nll"))])
    table(out,["Input","n","Untouched / original / selected hits","Untouched CE","Original CE","Selected CE",
               "Original − untouched","Selected − untouched","Selected − original"],records)


def main(args):
    src=args.package
    s=fetch(args.summary or src/"summary.json")
    if not s:
        raise ValueError("Require an existing postscore numerical summary")
    dev=args.development or src/"development"
    final=args.qualification or src/"qualification"
    raw=lines(final/"qualification_predictions.jsonl")
    if len(raw)!=s["native_rows"]:
        raise ValueError("Native row count differs from the frozen results")
    groups=collect(raw)
    out=["# Native recall and retention, v1.6.0","",
         f"The overall decision was **{s['decision']}**. Development selected the **{s.get('selected','unavailable')}** read. The archive contains {len(raw):,} paired-arm native scoring rows. Replications A and B have independent synthetic contexts. The original familiar-cue study and this two-key qualification use different tasks and score spaces. [Frozen protocol](PROTOCOL.md) · [Analysis](analyze.py)"]
    controls=lines(final/"context_controls.jsonl")
    final_geometry=lines(final/"qualification_geometry.jsonl")
    findings(out,groups,final_geometry,controls,s)
    native_tables(out,groups,s)
    gates_table(out,s)
    controls_table(out,controls)
    geometry_tables(out,lines(dev/"retention_geometry.jsonl"),final_geometry)
    margin_geometry(out,final_geometry,groups,s.get("selected"))
    language_table(out,s.get("language",{}),lines(final/"language_predictions.jsonl"))
    out+=["## Evidence and interpretation limits","",
          "Each native 32-way comparison is restricted to the preregistered panel for that trial. The full-vocabulary head gets no such candidate information. A paired donor comparison tests dependence on the carried bank. Effects on a continuous margin, packet geometry, or an enrolled external reader do not by themselves qualify correct language-model output. The bootstrap intervals are pointwise and conditional on these contexts, this checkpoint and the selected read. These endpoints provide no untested population or open-domain capability guarantee. [Full numerical summary](summary.json) · [Replay](REPLAY.md)"]
    text="\n".join(out).rstrip()+"\n"
    with args.out.open("x",encoding="utf-8",newline="\n") as report:
        report.write(text)
    print(f"{len(out)} report lines; {len(raw)} scored rows")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package",type=Path,required=True)
    ap.add_argument("--summary",type=Path)
    ap.add_argument("--development",type=Path)
    ap.add_argument("--qualification",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args())
