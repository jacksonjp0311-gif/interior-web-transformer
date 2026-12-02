"""Model-free independent recount from actual optimizer and fresh validation predictions."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WEIGHTS={"ce":1.,"full_hinge":.8,"donor":.4,"teacher":.15,"language":.5,"binding":.25,
         "key_overlap":.05,"collateral":.10,"retention":.2}
WRITERS=("additive64","additive62","selective62","ridge62")
READERS=("original","corrected")
SEEDS=(201,202)

def check(test,why):
    if not test: raise ValueError(why)

def close(x,y):
    check(math.isclose(x,y,abs_tol=1e-5,rel_tol=4e-6),f"Arithmetic mismatch: {x} and {y}")

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f: yield json.loads(line)

def interval(group_values):
    x=np.array(group_values,dtype=float)
    i=np.random.Generator(np.random.PCG64(210901)).integers(0,len(x),size=(10000,len(x)))
    return np.quantile(x[i].mean(1),[.025,.975])

def training(folder,train):
    count=Counter()
    examples=0
    largest=0.
    schedule={}
    for batch in rows(folder/"training.jsonl.gz"):
        for m in batch["models"]:
            name,step=m["model"],m["step"]
            check(step==count[name]+1,"Training order or duplicate")
            count[name]+=1
            data=m["observations"]
            signature=tuple((r["group"],r["assignment"],r["query"],r["target"]) for r in data)
            key=(m["seed"],step)
            check(schedule.setdefault(key,(m["facts"],m["delay"],m["interference"],signature))==
                  (m["facts"],m["delay"],m["interference"],signature),"Unmatched optimizer examples")
            ce=[];h=[];don=[];bygroup=defaultdict(list)
            for r in data:
                g=train[r["group"]]
                target=g["values"][r["assignment"]^r["query"]]
                check(target==r["target"] and r["rival"]!=target and (r["rank"]==1)==(r["winner"]==target),"Wrong native rank/target")
                d=data[r["donor_index"]]
                check((d["group"],d["assignment"],d["query"])==(r["group"],1-r["assignment"],r["query"]),"Wrong reciprocal donor")
                check((r["donor_target_logit"],r["donor_foil_logit"])==(d["foil_logit"],d["target_logit"]),"Donor scores differ from reciprocal forward")
                margin=r["target_logit"]-r["rival_logit"]
                close(margin,r["full_margin"])
                ce.append(r["native_ce"]);h.append(max(0.,1-margin))
                largest=max(largest,abs(r["log_partition"]-r["target_logit"]-r["native_ce"]))
                m1=r["target_logit"]-r["foil_logit"]
                don.append(max(0.,1-m1+r["donor_target_logit"]-r["donor_foil_logit"]))
                bygroup[r["group"]].append(m1)
            terms=m["terms"]
            for k,v in (("ce",ce),("full_hinge",h),("donor",don)):
                close(terms[k],sum(v)/len(v))
            b=np.mean([max(0.,1-np.mean(v)) for v in bygroup.values()]) if m["facts"]==2 else 0.
            close(terms["binding"],b)
            close(m["loss"],sum(terms[k]*w for k,w in WEIGHTS.items()))
            check(math.isfinite(m["grad_before_clip"]) and m["mechanism"]["state_bytes"]<=524288,"Gradient or memory")
            examples+=len(ce)
    return {"updates":sum(count.values()),"updates_by_model":dict(count),"observations":examples,
            "largest_separate_log_partition_minus_target_vs_native_ce_nats":largest}

def audit(folder,panels):
    selection=read(folder/"selection.json")
    t=training(folder,read(panels/"train.json")["groups"])
    if not selection["ready_for_seal"]:
        return {"training":t,"development_status":selection["status"]}
    step=selection["common_step"]
    models={f"{w}.{r}.{s}" for w in WRITERS for r in READERS for s in SEEDS}
    check(set(t["updates_by_model"])==models and t["updates_by_model"]==selection["attempted_updates"]
          and min(t["updates_by_model"].values())>=step,"Incomplete or inconsistent training counts")
    named=f"selection-step{step}"
    dev=read(panels/"dev.json")
    book=dev["groups"]
    val=read(folder/"validation.json")
    expected={"1/0/immediate","2/0/immediate","2/8/competing","2/8/unrelated","2/32/competing","2/32/unrelated"}
    check(set(val["models"])==expected,"Incomplete validation conditions")
    grouped=defaultdict(dict)
    lang=defaultdict(dict)
    for r in rows(folder/"development.jsonl.gz"):
        if r["tag"]!=named: continue
        model=r["model"]
        if r["type"]=="language":
            key=(model,r["bank"])
            check(r["target"]==dev["language"][r["item"]]["ids"][-1] and r["item"] not in lang[key],"Language target/duplicate")
            lang[key][r["item"]]=(r["log_partition"]-r["target_logit"])-(r["base_log_partition"]-r["base_target_logit"])
        elif r["type"]=="trial":
            g,a,q=r["group"],r["assignment"],r["query"]
            y=book[g]["values"][a^q]
            check(r["target"]==y and r["candidates"]==book[g]["candidates"],"Validation target or candidates")
            c=r["scores"]["correct"]
            check(c["winner"]!=(y if c["rank"]!=1 else -1) and (c["rank"]==1)==(c["winner"]==y),"Rank")
            ix=r["candidates"].index(y)
            close(c["target_logit"],c["candidate_logits"][ix])
            check(c["rival"]!=y,"Rival equals target")
            close(c["full_margin"],c["target_logit"]-c["rival_logit"])
            ident=f"{r['facts']}/{r['delay']}/{r['interference']}"
            items=grouped[ident,model]
            check((g,a,q) not in items,"Duplicate validation case")
            items[g,a,q]=(int(c["winner"]==y),int(r["scores"]["swapped"]["winner"]==y),int(r["scores"]["zero"]["winner"]==y),
                            c["log_partition"]-c["target_logit"],c["candidate_logits"][r["candidates"].index(book[g]["values"][0])]-c["candidate_logits"][r["candidates"].index(book[g]["values"][1])])
    ranks=[]
    means={}
    for i,(wr,rd) in enumerate((w,r) for w in WRITERS for r in READERS):
        enough=True; safe=True; acc=[]; nll=[]
        for s in SEEDS:
            m=f"{wr}.{rd}.{s}"
            for bank in ("zero","carried"):
                l=lang[m,bank];check(set(l)==set(range(32)),"Missing language context")
                safe &= interval([l[k] for k in sorted(l)])[1]<=.25
            for ident in val["models"]:
                n,d,_=ident.split("/");n=int(n);d=int(d)
                items=grouped[ident,m]
                check(set(items)=={(g,a,q) for g in range(4,12) for a in (0,1) for q in range(n)},"Missing validation group")
                cube=np.asarray([[items[g,a,q] for a in (0,1) for q in range(n)] for g in range(4,12)])
                by=cube.mean(1);own=by[:,0]; avg=own.mean()
                means[m,ident]=own
                acc.append(avg);nll.append(by[:,3].mean())
                reported=val["models"][ident][m]
                close(reported["own_full"]["mean"],avg);close(reported["own_nll"]["mean"],by[:,3].mean())
                enough &= avg >= (.65 if d else .80)
                enough &= all(interval(own-by[:,k])[0]>0 for k in (1,2))
                if n==2:
                    fixed=cube[:,:,4]
                    D=(fixed[:,0]-fixed[:,2]-fixed[:,1]+fixed[:,3])/4
                    joint=cube[:,:,0].reshape(-1,2,2).prod(2).mean(1).mean()
                    close(joint,reported["joint"]["mean"]);close(D.mean(),reported["D"]["mean"])
                    enough &= joint>=.8 and interval(D)[0]>0
                if d:
                    immediate=np.array([np.mean([grouped[f"{n}/0/immediate",m][g,a,q][0] for a in (0,1) for q in range(n)]) for g in range(4,12)])
                    enough &= interval(own-.8*immediate)[0]>=-1e-12
        ranks.append((not safe,not enough,-min(acc),-np.mean(acc),np.mean(nll),i,wr,rd))
    choice=min(ranks)
    check(choice[-2:]==(selection["selected_writer"],selection["selected_readout"]),"Selected configuration differs")
    return {"training":t,"common_step":step,"validation_cells":len(grouped),"selected_writer":choice[-2],
            "selected_readout":choice[-1],"validation_observations":sum(map(len,grouped.values())),
            "language_observations":sum(map(len,lang.values())),"status":"reproduced"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--panels",type=Path,default=HERE/"panels")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=audit(a.archive,a.panels)
    if a.out:
        with a.out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(result))
