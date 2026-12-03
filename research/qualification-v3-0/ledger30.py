"""Render the decision ledger and post-run stage-localization diagnostics."""
from collections import Counter
from statistics import mean
from replay30 import HERE,D,read,lines,require,V26
from audit26 import estimate


def fmt(e):
    lo,hi=e["ci95"]
    return f'{e["mean"]:.3f} [{lo:.3f}, {hi:.3f}]'


def count(e):
    return str(e["hits"])+"/"+str(e["n"])


def verdict(v):
    return "PASS" if v else "FAIL"


def table(out,header,rows):
    out.extend(["| "+" | ".join(header)+" |","|"+"---|"*len(header)])
    for row in rows:
        out.append("| "+" | ".join(map(str,row))+" |")
    out.append("")


def ledger():
    out=["# v3.0 qualification ledger", "",
         "**Stage 1 HOLD.** Stages 2 and 3 are blocked. The [protocol](PREREGISTRATION.md) requires "
         "every panel and seed to pass. Intervals below are pointwise 95% paired intervals, "
         "resampling 12 whole contexts or 32 ordinary prompts. Proportions are on the 0–1 scale. "
         "The two seeds share contexts. No pooled fraction determines eligibility.", ""]
    require(not read(D/"summary.json")["stage1"],"Unexpected stage decision")
    for cohort in ("fresh","historical"):
        path=D/cohort
        rows=lines(path/"predictions.jsonl.gz")
        decision=read(path/"decision.json")
        panels=decision["panels"]
        out.extend(["## "+cohort.title()+" marked records","",
                    f"[Machine-readable gates](results/resume/{cohort}/decision.json) · "
                    f"[Predictions](results/resume/{cohort}/predictions.jsonl.gz) · "
                    f"[Role audit](results/resume/{cohort}/roles.jsonl) · "
                    f"[Language](results/resume/{cohort}/language.jsonl) · "
                    f"[Transactions](results/resume/{cohort}/transactions.jsonl)",""])
        table(out,["Panel / seed","STORE","Query","Revision","Capacity","Ordinary","Forced"],
              [[k,count(v["roles"]["store"]),count(v["roles"]["query"])]
               +[verdict(v[t+"_pass"]) for t in ("revision","capacity","language","forced")]
               for k,v in panels.items()])
        out.extend(["### Native answers","",
                    "Latest and unchanged count exact free-running sequences. Joint counts all present "
                    "queries correct for one bank. Gain compares latest accuracy against accumulated v2.5. "
                    "Failed checks retain their scorer names. All remaining checks passed. "
                    "The machine-readable table includes per-length, swap, zero and retention intervals.",""])
        entries=[]
        for key,v in panels.items():
            for name,rec in v["tasks"].items():
                latest=rec.get("latest")
                entries.append([key,name,count(latest["active"]) if latest else "–",
                    count(rec["unchanged"]["active"]),count(rec["joint"]["active"]),
                    fmt(latest["vs_frozen"]) if latest else "–",
                    ", ".join(k for k,ok in rec["checks"].items() if not ok) or "PASS"])
        table(out,["Panel / seed","Task","Latest","Unchanged","Joint","Latest gain","Failed checks"],entries)
        out.extend(["### All-address sweep","",
                    "Each value is exact hits over attempts including both assignments. An asterisk marks "
                    "failure of the 90% gate. One shared background per load precludes a rowwise interval.",""])
        ns=list(next(iter(panels.values()))["capacity"])
        table(out,["Panel / seed",*ns],[[k]+[count(v["active"])+("" if v["pass"] else " *")
              for v in cell["capacity"].values()] for k,cell in panels.items()])
        out.extend(["### Language intervention","",
                    "Excess NLL and KL are in nats. Top counts changed argmax tokens on 32 prompts. "
                    "The adaptive diagnostic recomputes strength on prose. It does not decide the forced gate.",""])
        table(out,["Panel / seed","Carried excess","Forced excess","Forced KL","Mean peak logit change",
                   "Top","Adaptive excess","Adaptive KL"],
              [[k,fmt(l["full"]),fmt(l["forced"]),fmt(l["kl"]),fmt(l["peak_logit_change"]),
                l["changed_top"],fmt(l["calibrated_loss"]),fmt(l["calibrated_kl"])]
               for k,cell in panels.items() for l in (cell["language"],)])
        out.extend(["### Post-run localization","",
                    "Non-load positive questions only. Raw exact applies the frozen head to the unblended read "
                    "at the recorded steps. Native exact uses the blended residual. Intervals on both "
                    "columns average within context. First error counts the ordinal of the first wrong emission. "
                    "NLL is per intended token on the actual prefix, before and after the blend.",""])
        entries=[]
        for k in panels:
            sample=[r for r in rows if r["split"]+"/"+str(r["seed"])==k and r["target"]
                    and not r["task"].startswith("load")]
            steps=[s for r in sample for s in r["active_steps"]]
            def score(raw):
                def hit(r):
                    pred=[x["raw" if raw else "winner"] for x in r["active_steps"]]
                    return int(pred==r["target"] and not r["abstain"])
                return fmt(estimate([mean(hit(r) for r in sample if r["group"]==j) for j in range(12)]))
            errors=Counter()
            for r in sample:
                for i,(a,b) in enumerate(zip(r["active"],r["target"])):
                    if a!=b:
                        errors[i+1]+=1
                        break
            entries.append([k,score(True),score(False),sum(s["active"] for s in steps),
                            "/".join(str(errors[j]) for j in (1,2,3,4)),
                            "%.3f"%mean(s["base_target_nll"] for s in steps),
                            "%.3f"%mean(s["native_target_nll"] for s in steps)])
        table(out,["Panel / seed","Raw","Native","Active steps","First error 1/2/3/4","Base NLL","Native NLL"],entries)
        if cohort=="historical":
            old=lines(V26/"results/seal/predictions.jsonl.gz")
            key=lambda x:tuple(x[t] for t in ("split","seed","group","task","a","q"))
            former={key(x):x for x in old}
            entries=[]
            for k in panels:
                rs=[r for r in rows if r["split"]+"/"+str(r["seed"])==k and r["target"]
                    and not r["task"].startswith("load")]
                require(all(former[key(r)]["target"]==r["target"] for r in rs),"Legacy target mismatch")
                change=lambda r:int(not r["abstain"] and r["active"]==r["target"])-int(
                    former[key(r)]["active"]==r["target"])
                diff=estimate([mean(change(r) for r in rs if r["group"]==g) for g in range(12)])
                entries.append([k,sum(former[key(r)]["active"]==r["target"] for r in rs),
                                sum(r["active"]==r["target"] for r in rs),len(rs),fmt(diff)])
            out.extend(["### Post-run comparison with archived v2.6","","Same primary histories and questions. "
                        "The controller and selector both changed. This is not a single-factor ablation.",""])
            table(out,["Panel / seed","v2.6","v3.0","Questions","Paired difference"],entries)
    out.extend(["## Failed replacement and ambiguity","","The fresh probes use one attempted malformed update "
                "per context. The stale query must remain quarantined at every step. Asterisks mark failed "
                "rates. [Raw checks](results/resume/fresh/rejections.jsonl) · [Intervals](results/resume/rejections.json)",""])
    probes=read(D/"rejections.json")["panels"]
    names=[k for k in next(iter(probes.values())) if k!="pass"]
    table(out,["Panel / seed",*names],[[k]+[count(v[s])+("" if v[s]["pass"] else " *")
              for s in names] for k,v in probes.items()])
    return "\n".join(out).rstrip()+"\n"


if __name__=="__main__":
    import sys
    p=HERE/"QUALIFICATION.md"
    if sys.argv[1:]==["--write"]:
        with p.open("x",encoding="utf8",newline="\n") as f:
            f.write(ledger())
    else:
        require(p.read_text(encoding="utf8")==ledger(),"Ledger mismatch")
        print("Ledger matches")
