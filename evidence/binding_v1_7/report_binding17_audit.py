"""Render the preregistered historical audit from finalized statistics and per-context Gram receipts."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


SITES=(1,2,3,4,5)
FIELDS=("input","address","sparse","value","deposit","commit","mixture","projected","residual")
STAGES=tuple(f"s{s}.{n}" for s in SITES for n in FIELDS)
CONTROLS=("native","query_only","order_only","bag","orthogonal","random_tied","random_untied")
NAMES={"input":"writer input","address":"dense address","sparse":"top-k address","value":"dense value",
       "deposit":"capped deposit","commit":"committed bank","mixture":"query mixture",
       "projected":"projected injection","residual":"post-addition residual","native":"native head",
       "query_only":"query only","order_only":"order plus query","bag":"given both values",
       "orthogonal":"given orthogonal keys and values","random_tied":"given matched random keys and values",
       "random_untied":"given independent random read/write keys and values"}
ARMS=("own","swapped","zero","cross_context")
SAMPLES=np.array(list(product(range(4),repeat=4)))


def read(path):
    return json.loads(path.read_bytes())


def describe(m):
    if "." in m:
        s,f=m.split(".")
        return f"{s[1:]} · {NAMES[f]}"
    return NAMES[m]


def num(v,digits=3):
    if v==0:return "0"
    return f"{v:.{digits}g}" if 0<abs(v)<.1 else f"{v:.{digits}f}".rstrip("0").rstrip(".")


def ci(o,percent=False,digits=3):
    scale=100 if percent else 1
    return f"{num(o['mean']*scale,digits)} [{num(o['ci95'][0]*scale,digits)}, {num(o['ci95'][1]*scale,digits)}]"


def describe_samples(x):
    x=np.asarray(x)
    return dict(mean=float(x.mean()),ci95=np.percentile(x[SAMPLES].mean(1),(2.5,97.5)).tolist())


def flag(ok):return "PASS" if ok else "FAIL"


def tbl(head,body):
    out=["| "+" | ".join(head)+" |","|"+"|".join(["---"]+["---:"]*(len(head)-1))+"|"]
    return "\n".join(out+["| "+" | ".join(str(x) for x in row)+" |" for row in body])


def failures(rs):
    missing=[]
    if rs["own"]["D"]["ci95"][0]<=0:missing.append("D interval")
    if rs["own"]["two"]["mean"]<.65:missing.append("65% two-choice")
    if rs["own-swapped"]["two"]["mean"]<.10:missing.append("10-point swap gain")
    if rs["own-swapped"]["two"]["ci95"][0]<=0:missing.append("swap gain interval")
    return ", ".join(missing) or "—"


def tally(rows,name,arm,mode="candidate"):
    out=0
    for r in rows:
        if r["form"] not in ("A","C"):continue
        i=r["query_index"];target=r["answers"][i]
        if mode=="vocabulary":win=r["native"][arm]["vocab_winner"]
        else:
            z=r["scores"][name][arm]
            win=r["candidates"][z.index(max(z))]
        out+=int(win==target)
    return out


def paths(d):
    notes=[]
    terminals=("s1.input","s5.commit","s1.mixture","s1.projected","s5.residual","native")
    for rep in ("A","B"):
        outcomes=d["replicates"][rep]
        local=[name for name in STAGES if outcomes[name]["passes_diagnostic"]]
        missing=[name for name in terminals if not outcomes[name]["passes_diagnostic"]]
        if missing:
            first=missing[0]
            description=f"the first unmet landmark was {describe(first)} ({failures(outcomes[first])})"
        else:description="all six listed landmarks passed"
        notes.append(f"In replication {rep}, {description}. {len(local)}/45 physical stage readers passed.")
    passed=[k for k in STAGES if d["replicated_diagnostic"][k]]
    if passed:
        notes.append(f"{len(passed)}/45 physical stage readers passed in both replications. Their identities and all failed votes appear in the table below.")
    else:
        notes.append("No physical-stage reader met the diagnostic criterion in both replications. This limits localization to what these readers could measure.")
    return " ".join(notes)


def report(d,raw,geo):
    reps=d["replicates"];assert set(reps)=={"A","B"} and len(raw)==80
    by={rep:[r for r in raw if r["split"]==rep] for rep in reps}
    gate=d["replicated_diagnostic"]
    blocks=["# Historical crossed-binding audit",
            "The fixed historical writer and native reader saw the same two values in crossed assignments A and C. Reversing their assignments changes which value each question should retrieve. Each replication has four independent contexts and 16 crossed query decisions (two assignments × two queried keys × four contexts). The one-value edits and order reversal use those same contexts. Replications A and B have disjoint word alphabets.",
            paths(d),
            "The six landmarks used in this summary are the first writer input, fifth committed bank, first query mixture and projection, fifth post-addition residual and native head. This is a descriptive traversal. Dense address, top-k address and dense value are parallel features. Input/value/deposit readers see both chronological write snapshots, whereas a commit reader sees only the named splice's second-event bank. The five writer features therefore do not form a serial causal ablation. Native recall is an observed output of the historical path; the external stage and ideal-control readers never feed it an answer.",
            "## Native output and diagnostic controls",
            "Intervals are pointwise percentiles from all 256 ordered resamples of four whole contexts with replacement. Percentages use the 16 crossed query decisions per replication. Candidate recall uses the split's 32 words. Full recall uses Qwen's unrestricted vocabulary. Native D is in logits. All other D values are in their respective external score units."]
    rows=[]
    for rep in reps:
        for arm in ARMS:
            s=reps[rep]["native"][arm]
            rows.append((rep,arm,ci(s["D"]),ci(s["two"],True),
                         f"{tally(by[rep],'native',arm)}/16 ({ci(s['top32'],True)}%)",
                         f"{tally(by[rep],'native',arm,'vocabulary')}/16 ({ci(s['unrestricted'],True)}%)",ci(s["full_nll"])))
    blocks.append(tbl(("Rep.","Native bank","D [95%]","Two-choice % [95%]","32-way hits (% [95%])","Full hits (% [95%])","Full NLL, nats [95%]"),rows))
    rows=[]
    for m in CONTROLS[1:]:
        for rep in reps:
            z=reps[rep][m]
            rows.append((describe(m),rep,ci(z["own"]["D"]),ci(z["own"]["two"],True),f"{tally(by[rep],m,'own')}/16",
                         ci(z["own-swapped"]["two"],True),flag(z["passes_diagnostic"])))
    blocks.append(tbl(("Diagnostic control","Rep.","D [95%]","Two-choice % [95%]","32-way hits","Own−swap, pp [95%]","Vote"),rows))
    blocks.append("The bag, orthogonal and random controls receive the identities of both stored values. The associative controls also receive idealized address assignments. Matched random keys share a dictionary between write and read. Independent random keys have a second read dictionary. Their bank shape matches the historical bank and all candidate vectors use the fixed lexical embedding Gram. Query-only and order-plus-query predictions are external baselines trained on the same four training contexts. [Exact controls and assumptions](MATH.md)")
    blocks.append("## Which stages preserve the measured interaction?")
    blocks.append("A stage passes only if the lower interval endpoint for D is positive, correct-bank two-choice accuracy is at least 65%, and its paired gain over reciprocal swap is at least 10 points with positive lower endpoint, separately in A and B.")
    routes={"First writer, value branch":("s1.input","s1.value","s1.deposit","s1.commit"),
            "First writer, address branch":("s1.input","s1.address","s1.sparse","s1.deposit","s1.commit"),
            "Query access to first read":("s5.commit","s1.mixture","s1.projected","s1.residual"),
            "Late read to native answer":("s5.mixture","s5.projected","s5.residual","native")}
    rows=[]
    for path,names in routes.items():
        items=[path]
        for rep in reps:
            stop=next((m for m in names if not reps[rep][m]["passes_diagnostic"]),None)
            items.append((describe(stop)+" ("+failures(reps[rep][stop])+")") if stop else "All measured stages passed")
        rows.append(items)
    blocks.append(tbl(("Measured feature sequence","A earliest unmet criterion","B earliest unmet criterion"),rows))
    rows=[]
    for m in STAGES:
        row=[describe(m)]
        for rep in reps:
            s=reps[rep][m]
            row.extend([ci(s["own"]["D"]),ci(s["own"]["two"],True),f"{tally(by[rep],m,'own')}/16",flag(s["passes_diagnostic"])])
        rows.append(row)
    blocks.append(tbl(("Splice · feature","A D [95%]","A two-choice % [95%]","A 32-way","A vote","B D [95%]","B two-choice % [95%]","B 32-way","B vote"),rows))
    blocks.append("## Address geometry")
    blocks.append("Each table entry first averages A and C within a context, then averages the four context values. Intervals resample whole contexts. The measured write vectors are normalized top-k write mass. Read vectors are normalized dense attention mass. Coherence is their within-pair cosine. The entropy effective rank is computed from the two normalized Gram eigenvalues. Values near one in the rank column correspond to nearly parallel directions.")
    rows=[]
    for rep in reps:
        for site in SITES:
            r=[x for x in geo if x["split"]==rep and x.get("site")==site and x["form"] in ("A","C")]
            contexts=sorted({x["context_id"] for x in r})
            def cg(fun,digits=3):
                return ci(describe_samples([np.mean([fun(x) for x in r if x["context_id"]==c]) for c in contexts]),digits=digits)
            rows.append((rep,site,cg(lambda x:x["write"]["coherence"]),cg(lambda x:x["write"]["effective_rank"]),
                         cg(lambda x:x["read"]["coherence"],8),cg(lambda x:x["read"]["effective_rank"],8),
                         cg(lambda x:.5*(x["read_write_gram"][0][0]+x["read_write_gram"][1][1]-
                                         x["read_write_gram"][0][1]-x["read_write_gram"][1][0]))))
    blocks.append(tbl(("Rep.","Splice","Write coherence [95%]","Write effective rank [95%]","Read coherence [95%]","Read effective rank [95%]","Mean matched−cross address cosine [95%]"),rows))
    blocks.append("## One-value changes and chronology")
    blocks.append("The target effect is the increase in preference for the new value over the replaced value at the edited key. The collateral effect measures the same preference change when asking about the other, unchanged key. A fixed-fact break is counted only when the original 32-way winner for that other key was correct. Conditional break rates can be undefined. Reversal stability counts equal 32-way winners on A and its reverse-order history; stable wrong answers also contribute.")
    rows=[]
    for rep in reps:
        z=reps[rep]["native"]
        for ch in ("change1","change2"):
            e=z["edit"][ch]
            rows.append((rep,ch,ci(e["target_preference_change"]),ci(e["collateral_preference_change"]),
                         ci(e["target_minus_collateral"]),f"{e['fixed_fact_broken']}/{e['fixed_fact_correct_before']}",
                         ci(z["reverse_order_top1_stable"],True)))
    blocks.append(tbl(("Rep.","Changed fact","Target, logits [95%]","Collateral, logits [95%]","Target−collateral [95%]","Other broken / previously correct","Reversal stable % [95%]"),rows))
    blocks.append("D cancels additive query-only and bank-only preferences. Positive D alone does not guarantee correct next-token prediction. The lexical probes extrapolate from just four train contexts and predict directions restricted to the span of the training answers. The 32 candidate embeddings and the natural question are available to each external reader. A negative result leaves other readers and binding representations unresolved. With only four independent context clusters per replication, intervals have coarse resolution and are not simultaneous across stages. The 256 label shuffles use a common candidate-column permutation within each draw. [All paired diagnostics and edit effects](PHASE_A_COUNTERFACTUALS.md) · [Methods](MATH.md)")
    blocks.append("The write recurrence and mixture closure receipts, independently recomputed stage votes and analytical control counts are available alongside the frozen observations. [Raw candidate scores](audit/audit_predictions.jsonl) · [Raw geometry](audit/audit_geometry.jsonl) · [Numerical intervals and controls](audit/audit_results.json) · [Independent verification](independent_audit.json)")
    return "\n\n".join(blocks)+"\n"


def supplement(d):
    blocks=["# Historical audit counterfactuals",
            "All 45 historical stage readers, the native head and six diagnostic controls appear below. Own, reciprocal swap, zero and shuffled-bank D are recomputed at the same query positions. The shuffled-bank arm uses the same assignment from the next context. A second null shuffles word-label columns. Its exceedance count uses greater-than-or-equal, retaining ties. Candidate-score units have separate calibrations. Half credit is given for a two-choice tie.",
            "## Crossed controls and threshold votes"]
    for rep in ("A","B"):
        rows=[]
        for m in (*STAGES,*CONTROLS):
            x=d["replicates"][rep][m];p=x["permuted_D"]
            rows.append((describe(m),ci(x["own"]["D"]),ci(x["swapped"]["D"]),ci(x["zero"]["D"]),
                         ci(x["cross_context"]["D"]),ci(x["own-swapped"]["two"],True),
                         ci(x["own-zero"]["two"],True),ci(x["own-cross_context"]["two"],True),
                         f"{p['ge']}/256",f"{num(p['central95'][0])} to {num(p['central95'][1])}",
                         failures(x)))
        blocks.append("### Replication "+rep)
        blocks.append(tbl(("Stage","Own D","Swap D","Zero D","Other-context D","Own−swap, pp","Own−zero, pp",
                           "Own−other, pp","Shuffles ≥ D","Shuffle central 95%","Unmet thresholds"),rows))
    blocks.append("## Target and collateral changes")
    blocks.append("The intervals below resample the four paired contexts. A 0/0 fixed-fact break count means no originally correct 32-way answer was exposed to a break. Each disputed value comparison uses new-minus-old preference on the changed and unchanged queries. Values are in the native logits or the respective reader's score units.")
    for rep in ("A","B"):
        blocks.append("### Replication "+rep)
        rows=[]
        for m in (*STAGES,*CONTROLS):
            x=d["replicates"][rep][m]
            for f in ("change1","change2"):
                a=x["edit"][f]
                rows.append((describe(m),f,ci(a["target_preference_change"]),ci(a["collateral_preference_change"]),
                             ci(a["target_minus_collateral"]),f"{a['fixed_fact_broken']}/{a['fixed_fact_correct_before']}",
                             ci(x["reverse_order_top1_stable"],True)))
        blocks.append(tbl(("Stage","Edit","Target [95%]","Collateral [95%]","Target−collateral [95%]",
                           "Breaks / initially correct","Order stable % [95%]"),rows))
    blocks.append("Per-context values, 32-way accuracies and their intervals in each arm, literal candidate vectors, query-independent key Gram matrices, raw vocabulary winners and native log partitions are preserved in the linked archive. [Historical audit results](PHASE_A_RESULTS.md) · [Methods](MATH.md)")
    return "\n\n".join(blocks)+"\n"


def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument("--archive",required=True,type=Path)
    pa.add_argument("--output-dir",required=True,type=Path);args=pa.parse_args()
    docs=read(args.archive/"audit_results.json")
    def raw(n):return [json.loads(x) for x in (args.archive/n).read_bytes().splitlines()]
    rows=raw("audit_predictions.jsonl");geo=raw("audit_geometry.jsonl")
    d=args.output_dir
    paths=(d/"PHASE_A_RESULTS.md",d/"PHASE_A_COUNTERFACTUALS.md")
    if not d.is_dir() or any(x.exists() for x in paths):raise ValueError("The two report filenames must be fresh")
    for p,text in zip(paths,[report(docs,rows,geo),supplement(docs)],strict=True):
        with p.open("x",encoding="utf-8",newline="\n") as sink:sink.write(text)


if __name__=="__main__":main()
