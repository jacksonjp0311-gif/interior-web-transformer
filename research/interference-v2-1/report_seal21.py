"""Render v2.1 frozen native evidence. No model, no scoring, no changes to original files."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def native_archive(path):
    owners={}; refs={}; counts=defaultdict(Counter); observations=defaultdict(list)
    tally=Counter(); langs=Counter(); costs=defaultdict(float)
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line); kind=r["type"]; tally[kind]+=1
            if kind=="language":
                langs[r["split"],r["model"],r["bank"]]+=1
                continue
            if kind in ("timing","reference_timing"):
                costs[kind]+=r["seconds"]
                continue
            cell=f"{r['facts']}/{r['delay']}/{r['interference']}"
            key=(r["split"],cell,r["group"],r["assignment"],r["query"])
            y=r["target"]
            if kind=="reference":
                require(key not in refs,"Duplicate reference lane")
                refs[key]=(y,{c:(s["winner"]==y,s["restricted_winner"]==y) for c,s in r["scores"].items()})
                continue
            require(kind=="trial","Unknown archive row")
            if not r["model"].startswith("selected."):
                continue
            seed=r["model"].split(".")[1]
            idx=r["split"],seed,cell
            owner_key=(seed,*key)
            require(owner_key not in owners,"Duplicate selected lane")
            b=r["scores"]["correct"]
            owners[owner_key]=(y,b["winner"]==y,b["restricted_winner"]==y)
            for name,s in r["scores"].items():
                counts[idx][name+"_full"]+=int(s["winner"]==y)
                counts[idx][name+"_restricted"]+=int(s["restricted_winner"]==y)
            counts[idx]["lanes"]+=1
            state=r["storage"]
            ob=(int(b["rank"]),int(b["rival"]),b["winner"]!=y,state["cap_product_applicable"],state["cap_product"],
                float(np.mean(state["later_abs_overlap_target_key"])) if state["later_abs_overlap_target_key"] else None,
                state["read_norm"],state["read_anchor_cosine"],state.get("ridge"))
            observations[idx].append(ob)
    return owners,refs,counts,observations,tally,langs,costs


def fmt(x,n=2):
    return f"{x:.{n}f}"


def stat(s, scale=1, n=2, sign=False):
    if s is None:
        return "—"
    def f(v):
        v=scale*v
        if abs(v)<.5*10**(-n):
            v=0.
        return f"{v:+.{n}f}" if sign else f"{v:.{n}f}"
    a,b=s["ci95"]
    return f"{f(s['mean'])} [{f(a)}, {f(b)}]"


def tick(value):
    return "pass" if value else "fail"


def hdr(lines, names):
    lines.extend(["","| "+" | ".join(names)+" |","|"+"|".join(["---"]*len(names))+"|"])


def row(lines, values):
    lines.append("| "+" | ".join(map(str,values))+" |")


def condition(k):
    n,d,noise=k.split("/")
    return f"{n} / {d} / "+("immediate" if noise=="immediate" else noise)


def ordered(keys):
    def key(k):
        n,d,noise=k.split("/")
        return int(d),("immediate","unrelated","competing").index(noise),int(n)
    return sorted(keys,key=key)


def paired(values):
    x=np.array(values,dtype=float); g=len(x)
    if g<2:
        return None
    ix=np.random.default_rng(210901).integers(g,size=(10000,g))
    return {"mean":float(x.mean()),"ci95":np.quantile(x[ix].mean(axis=1),[.025,.975]).tolist()}


def gate_rows(report):
    for split,panel in report["panels"].items():
        for seed,g in panel.get("gates",{}).items():
            cells=g["cells"]
            imm=[v for k,v in cells.items() if k.split("/")[1]=="0"]
            late=[v for k,v in cells.items() if k.split("/")[1]!="0"]
            yield [split,seed, f"{sum(v['accuracy_pass'] for v in imm)}/{len(imm)}",
                   f"{sum(v['accuracy_pass'] for v in late)}/{len(late)}",
                   f"{sum(v['retention_pass'] for v in late)}/{len(late)}",
                   f"{sum(v['bank_specific_pass'] for v in cells.values())}/{len(cells)}",
                   f"{sum(v['binding_pass'] for k,v in cells.items() if k.startswith('2/'))}/"+
                   str(sum(k.startswith("2/") for k in cells)),
                   tick(g['language_pass']),tick(g['pass'])]


def render(seal, recount=None):
    summary=read(seal/"summary.json")
    path=seal/"qualification.jsonl.gz"
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    require(digest==summary["raw_sha256"],"Raw qualification digest mismatch")
    verified=None if recount is None else read(recount)
    if verified is not None:
        require(verified["raw_sha256"]==digest and verified["status"]==summary["status"],"Recount disagrees")
    owners,refs,counts,obs,tally,langs,costs=native_archive(path)
    completed=[]
    for s,panel in summary["panels"].items():
        for ident in ordered(panel["cells"]):
            for seed in ("201","202"):
                name="selected."+seed
                x=panel["cells"][ident][name]; idx=s,seed,ident; cc=counts[idx]
                require(cc["lanes"]==x["trials"],"Raw lane coverage differs")
                for bank,measures in x["banks"].items():
                    for metric in ("full","restricted"):
                        require(abs(cc[bank+"_"+metric]-x["trials"]*measures[metric]["mean"])<1e-7,
                                "Native hits differ from archived estimate")
                completed.append((s,seed,ident,idx,x))
    status=summary["status"]
    lead={"FULL":"All registered primary gates passed on both panels and both fitted seeds.",
          "HOLD":"At least one registered primary gate failed.",
          "INCOMPLETE":"The time ceiling left unobserved cells. Completed cells and available references appear below."}
    gates=[]
    gates.extend(["# v2.1 qualification decisions","",f"**{status}.** {lead[status]}",
                  "", "Each fraction counts passing task cells. A cell combines a fact count, delay and interference condition. Both optimizer seeds use the same contexts within each panel."])
    hdr(gates,["Panel","Seed","Immediate ≥80%","Delayed ≥65%","Paired retention","Bank gains","Crossed binding","Ordinary language","All gates"])
    for g in gate_rows(summary):
        row(gates,g)
    if not any("gates" in p for p in summary["panels"].values()):
        gates.append("\nThe archive does not contain a complete primary gate decision.")
    text=["# v2.1 native recall and interference qualification","",*gates[2:],
          "",f"The compressed archive contains {tally['trial']:,} memory trials across selected and comparator arms, {tally['reference']:,} intact/replay rows and {tally['language']:,} ordinary-language measurements. The tables preserve the two training seeds separately. Both reciprocal assignments within a context remain paired. Intervals resample complete independent contexts and are conditional on the registered cue pools.",
          "", "## Immediate unrestricted and 32-way answers",
          "", "Every hit count uses the recipient’s target. The accuracy differences compare the same queries in percentage points. Full-vocabulary and restricted answers use separate decisions."]
    hdr(text,["Panel","Seed","Facts","Correct full","Swapped full","Zero full","Disabled full","Correct 32-way","Correct − swap [95%]","Correct − zero [95%]","Both queries [%]","Crossed D [logits]"])
    for s,seed,k,idx,x in completed:
        if k.split("/")[1]!="0":
            continue
        cc=counts[idx];N=cc["lanes"]
        row(text,[s,seed,k.split("/")[0],*[f"{cc[b+'_full']}/{N}" for b in ("correct","swapped","zero","none")],
                  f"{cc['correct_restricted']}/{N}",stat(x["gains"]["swapped_full"],100,1,True),
                  stat(x["gains"]["zero_full"],100,1,True),stat(x["joint"],100,1),stat(x["D"])])
    text.extend(["","## All matched conditions","",
                 "The condition column gives fact count, number of intervening chunks and interference type. Entries for each bank give unrestricted / 32-way hit counts out of the listed N. The delayed margin is delayed accuracy minus 0.8 times immediate accuracy in percentage points. A passing retention gate requires its lower paired bound to reach zero. The delayed absolute floor is 65%. Crossed D is the fixed four-cell signed logit interaction. Joint correctness requires both addresses under one reciprocal assignment to produce the correct unrestricted output."])
    hdr(text,["Panel","Seed","Condition","N","Correct","Swapped","Zero","Disabled","Paired retention [pp]","Both queries [%]","All four [%]","D [logits]"])
    for s,seed,k,idx,x in completed:
        cc=counts[idx];gate=summary["panels"][s].get("gates",{}).get(seed,{}).get("cells",{}).get(k,{})
        row(text,[s,seed,condition(k),cc["lanes"],*[f"{cc[b+'_full']} / {cc[b+'_restricted']}" for b in ("correct","swapped","zero","none")],
                  stat(gate.get("paired_retention"),100,1,True),stat(x["joint"],100,1),stat(x["all_four"],100,1),stat(x["D"])])
    text.extend(["","## Output competition and storage","",
                 "Rank uses the full native vocabulary, including words outside the registered candidates. NLL is in nats. The rival column gives the most frequent winning wrong token ID among misses and its count. The mean cap product measures subsequent global rescaling for additive writers. The overlap is the mean absolute target-key overlap with later written keys over eligible recipient queries. The storage cosine compares the prebridge read with the native value anchor. These summaries describe how state and native output changed together."])
    hdr(text,["Panel","Seed","Condition","Rank p10 / median / p90","Mean full margin [logits]","Native target NLL","Rival ID (misses)","Mean cap product","Mean overlap","Read cosine"])
    for s,seed,k,idx,x in completed:
        data=obs[idx]; ranks=x["quantiles_0_10_25_50_75_90_100"]["rank"]
        rivals=Counter(v[1] for v in data if v[2]); overlaps=[v[5] for v in data if v[5] is not None]
        rival="—" if not rivals else " / ".join(f"{a} ({b})" for a,b in sorted(rivals.items(),key=lambda t:(-t[1],t[0])) if b==max(rivals.values()))
        caps=[v[4] for v in data if v[3]]; cap=fmt(np.mean(caps),4) if caps else "n/a"
        row(text,[s,seed,condition(k)," / ".join(fmt(ranks[i],1) for i in (1,3,5)),stat(x["own_full_margin"]),stat(x["own_nll"]),
                  rival,cap,fmt(np.mean(overlaps),3) if overlaps else "—",fmt(np.mean([v[7] for v in data]),3)])
    text.extend(["","## Trained and initialized interfaces","",
                 "Each difference is trained minus comparator on the same groups, with a paired pointwise 95% interval. Positive accuracy and full-margin differences favor the trained interface; lower NLL favors it. The warm comparator starts from v2.0 fitted weights with the selected writer and readout before additional training. The fresh comparator uses the v2.0 random initialization and the selected writer/readout. Historical checkpoint and historical initializer keep the original v2.0 additive-gated architecture."])
    for role,title in (("warm","Selected architecture at its warm start"),("selected_init","Selected architecture at fresh initialization"),("v20","Historical fitted checkpoint"),("v20_init","Historical initializer")):
        text.extend(["",f"### {title}","",f"<details><summary>All matched {title.lower()} contrasts</summary>"])
        hdr(text,["Panel","Seed","Condition","Δ unrestricted [pp]","Δ full margin [logits]","Δ NLL [nats]"])
        for s,seed,k,idx,x in completed:
            cc=summary["panels"][s]["training_contrasts"][k][seed][role]
            row(text,[s,seed,condition(k),stat(cc["full"],100,1,True),stat(cc["full_margin"],1,2,True),stat(cc["nll"],1,2,True)])
        text.extend(["","</details>"])
    text.extend(["","## Matched history controls","",
                 "Independent counts below use only lanes shared by each learned arm and the two reference paths. A complete immediate reference cell has four groups, and each delayed reference cell has one. Gains versus replay are paired over the observed groups. A one-group cell has no independent-group interval."])
    hdr(text,["Panel","Seed","Condition","Groups","N","Correct full / 32","Intact full / 32","Replay full / 32","Only correct / only replay, full","Correct − replay [pp]"])
    for s,seed,k,idx,x in completed:
        tuples=[]; differences=defaultdict(list)
        for (split,cell,g,a,q),(y,baselines) in refs.items():
            if s!=split or k!=cell:
                continue
            y0,h,hr=owners[seed,split,cell,g,a,q]; require(y==y0,"Unmatched recipient")
            ifull,ir=baselines["intact"];rfull,rr=baselines["replay"]
            tuples.append((h,hr,ifull,ir,rfull,rr,h and not rfull,rfull and not h))
            differences[g].append(int(h)-int(rfull))
        if not tuples:
            continue
        sums=[sum(int(v) for v in col) for col in zip(*tuples,strict=True)]
        a=paired([np.mean(ds) for ds in differences.values()])
        row(text,[s,seed,condition(k),len(differences),len(tuples),*[f"{sums[i]} / {sums[i+1]}" for i in (0,2,4,6)],stat(a,100,1,True) if a else f"{100*(sums[0]-sums[4])/len(tuples):+.1f} (one group)"])
    text.extend(["","## Ordinary next-token checks","",
                 "The primary language tolerance is an upper paired 95% bound on excess target NLL of 0.25 nats for both a fresh and a carried matrix. An increase means the target became less probable."])
    hdr(text,["Panel","Seed","Prompts","Excess NLL, fresh [nats]","Excess NLL, carried [nats]","Decision"])
    for s,panel in summary["panels"].items():
        for seed in ("201","202"):
            key="selected."+seed
            if key in panel.get("language",{}):
                x=panel["language"][key]
                row(text,[s,seed,langs[s,key,"carried"],stat(x["zero"],1,4,True),stat(x["carried"],1,4,True),tick(x["pass"])])
    text.extend(["","## Resources and reproducibility","",
                 f"The qualification function recorded {summary['wall_seconds']:,.1f} wall seconds. Additive global scaling, selective updates and ridge updates have different retention semantics. The per-write trace records the state size, cap applicability, local scaling and overlaps. For ridge it includes covariance eigenvalue extrema, symmetry error and each update denominator.",
                 "", "The raw candidate logits and partition reproduce candidate decisions, target NLL and the crossed interaction. Full-vocabulary rank, argmax, strongest rival and partition come from measured native forward-time receipts. The public rows preserve the 32 candidate logits, and do not expose all vocabulary logits. Group intervals describe uncertainty over synthetic context groups. Training and evaluation use known fact fields and one-token answers.",
                 "",f"SHA-256 of the compressed observations is `{digest}`."])
    if verified:
        text.append("\nThe supplied independent verifier receipt agreed with the archived decision and raw SHA-256.")
    text.append("\n[Native predictions](results/seal/qualification.jsonl.gz) · [Cell estimates and gates](results/seal/summary.json) · [Statistical protocol](STATS.md) · [Independent recount](verify21.py)")
    return "\n".join(text)+"\n","\n".join(gates)+"\n"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seal",required=True,type=Path)
    ap.add_argument("--recount",type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--gates-output",type=Path)
    args=ap.parse_args()
    text,gates=render(args.seal,args.recount)
    paths=[args.output]+([args.gates_output] if args.gates_output else [])
    require(len(set(p.resolve() for p in paths))==len(paths) and not any(p.exists() for p in paths),"New distinct report destinations required")
    for p,doc in zip(paths,(text,gates)):
        with p.open("x",encoding="utf8",newline="\n") as f:
            f.write(doc)


if __name__=="__main__":
    main()
