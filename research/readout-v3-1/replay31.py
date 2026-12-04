"""Rebuild all reached decisions from the released evidence without a model."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
from paths31 import HERE,V30,V21,V22,V24,V25,V26
from audit26 import lines,require
from verify31 import audit
from collections import Counter
import math
import numpy as np
import books31
from plan30 import cases

BASE = "a1fcfc1057184acac2755b3defed006fdf2402e8"
REG = "cec213b297fd56f6a4b825a281bf90c4e875c046"
ROOT = HERE.parents[1]
PKG = HERE.relative_to(ROOT).as_posix()
RESULTS = HERE/"results"
D = RESULTS/"seal"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args]).decode().strip()


def integrity(history):
    expected=read(HERE/"evidence_sha256.json")
    actual={p.relative_to(HERE).as_posix():sha(p) for p in RESULTS.rglob("*") if p.is_file()}
    require(expected==actual,"Numerical archive changed")
    if history:
        require(git("rev-parse",REG+"^")==BASE,"Changed study parent")
        git("merge-base","--is-ancestor",REG,"HEAD")
        fixed=git("ls-tree","-r","--name-only",REG,"--",PKG).splitlines()
        require(not git("diff","--name-only",REG,"--",*fixed),"Changed preregistration")
        require(all(x.startswith(PKG+"/") or x in ("README.md","STUDY_REVIEW.md","WHITEPAPER.md")
                    for x in git("diff","--name-only",BASE,"--").splitlines()),"Changed historical file")
    env=read(D/"environment.json")
    require(env["stage_commit"]==REG and env["deterministic"],"Wrong worker revision")
    for version,parent in ((21,V21),(22,V22),(24,V24),(25,V25)):
        require(env[f"v{version}_checkpoints"]==read(parent/"results/freeze.json")["checkpoints"],
                "Inherited asset drift")
    native=read(D/"runtime_resource.json")
    require(native["provenance"]==read(V26/"results/seal/runtime_resource.json")["provenance"] and
            native["frozen_parameters_requiring_grad"]==0,"Backbone mismatch")
    reset=read(D/"reset.json")
    require(reset["status"]=="PASS" and reset["reference_frames_valid"] and
            reset["between_histories_max_logit_difference"]<=.001 and
            reset["full_vocabulary_size"]==248320,"Reset evidence mismatch")
    guard=read(D/"resource.json")
    require(guard["exit_code"]==0 and guard["status"]=="complete" and guard["stage"]=="seal"
            and 0<guard["cpu_seconds"] and 0<guard["wall_seconds"]<=16200
            and 0<guard["peak_bytes"]<48*1024**3 and 0<guard["logical_cpus"]<=8
            and guard["campaign_bytes_before_receipt"]<1024**3,"Budget mismatch")
    fr=read(D/"freeze.json")
    require(fr==read(RESULTS/"freeze.json") and fr["protocol_commit"]==REG
            and fr["inherited_sha256"]==sha(V30/"results/freeze.json")
            and fr["controller_files"]=={k:v["checkpoint_sha256"] for k,v in
                                         read(V30/"results/freeze.json")["controllers"].items()}
            and fr["bank_payload"]==515636+16+32 and fr["cursor_bytes"]==1,"State or checkpoint drift")
    seen=books31.excluded()
    texts=set()
    for s in books31.SEEDS:
        path=HERE/"panels"/(s+".json")
        b=read(path)
        require(fr["panel_hashes"][path.name]==sha(path) and b["seed"]==books31.SEEDS[s],"Book drift")
        keys,values=books31.old.identities(b)
        require(seen.isdisjoint(keys+values) and set(keys).isdisjoint(values),"Identity overlap")
        seen.update(keys+values)
        texts.update(tuple(x["ids"]) for x in b["language"])
    require(len(texts)==64,"Repeated language prompt")


def indexed(path):
    rows=lines(path)
    out={tuple(r["key"]):r for r in rows}
    require(len(out)==len(rows),"Duplicate historical observation")
    return out


def archived(path):
    fields=("split","seed","group","task","a","q")
    return {tuple(r[k] for k in fields):r for r in lines(path/"predictions.jsonl.gz")
            if not r["task"].startswith("load")}


def history(d):
    previous=archived(V26/"results/seal")
    got=indexed(d/"historical.jsonl")
    require(got.keys()==previous.keys() and len(got)==1824,"Historical coverage")
    def signature(r):
        return [(s["winner"],s["raw"],s["member"],s["active"],s["active"] and s["stop"]>0)
                for s in r["active_steps"]]
    different=[]
    positives=correct=0
    for key,old in previous.items():
        row=got[key]
        require(row["target"]==old["target"],"Historical target")
        if row["active"]!=old["active"] or signature(row)!=signature(old):
            different.append(key)
        if old["target"]:
            positives+=1
            correct+=int(old["target"]==row["active"] and row["active_steps"][0]["active"])
    return dict(queries=len(got),positive=positives,correct=correct,disagreements=different)


def geometry(rows):
    for r in rows:
        require(r["vocabulary"]==248320 and 0<=r["b"]<=r["cap"]<=16 and
                math.isclose(r["b"],r["g"]*r["alpha"],abs_tol=1e-6),"Gain mismatch")
        require(r["direction_correct"]==(r["target"]==r["raw_winner"]),"Raw score")
        lo,hi=0.,r["cap"]
        lc=hc=True
        flat=False
        for j,c,d in r["support"]:
            inclusive=j>r["target"]
            if d>0:
                x=-c/d
                if x>lo or x==lo and not inclusive:
                    lo,lc=x,inclusive
            elif d<0:
                x=-c/d
                if x<hi or x==hi and not inclusive:
                    hi,hc=x,inclusive
            elif c<0 or c==0 and not inclusive:
                flat=True
        v=r["region"]
        require((lo,hi,lc,hc)==(v["lo"],v["hi"],v["lo_closed"],v["hi_closed"]) and
                (not flat and (lo<hi or lo==hi and lc and hc))==v["feasible"],"Support disagreement")
        require(r["below_window"]==(v["feasible"] and (r["b"]<lo or r["b"]==lo and not lc)),
                "Window mismatch")
        for x in [r["observed"],r["at_cap"],r["v26"],r["witness"],*r["boundaries"].values()]:
            if x:
                require(0<=x["error"]<=r["max_error"] and x["missed_by"]<=2*x["error"]+1e-10,
                        "Probe disagreement")
    return dict(rows=len(rows),checks=sum(r["checks"] for r in rows),
                winner_disagreements=sum(r["winner_disagreements"] for r in rows),
                max_error=max(r["max_error"] for r in rows),
                valid=all(r["precision_ok"] and r["max_error"]<.005 and r["v26_radius_ok"] for r in rows))


def failures(d):
    old={k:r for k,r in archived(V30/"results/resume/fresh").items()
         if r["target"] and r["target"][0]!=r["active"][0]}
    got=indexed(d/"failures.jsonl")
    require(got.keys()==old.keys() and len(got)==344,"Failure coverage")
    different=[]
    counts=Counter()
    for k,row in got.items():
        x=old[k]
        s=x["active_steps"][0]
        require(row["query"]==x["query"] and row["target"]==x["target"][0],"Wrong error target")
        if (row["observed"]["winner"],row["active"],row["member"],row["raw_winner"])!=(
                s["winner"],s["active"],s["member"],s["raw"]):
            different.append(k)
        rescue=any(p and p["gain"]>row["b"] and p["winner"]==row["target"]
                   for p in [row["at_cap"],row["witness"]]) and row["observed"]["winner"]!=row["target"]
        require(row["rescue"]==rescue,"Rescue discrepancy")
        reason=("inactive" if not row["active"] else "wrong_raw" if not row["direction_correct"]
                else "insufficient" if row["below_window"] and rescue else "unresolved")
        counts[reason]+=1
    rows=list(got.values())
    return dict(geometry=geometry(rows),disagreements=different,classes=dict(counts),
                v26_first=sum(r["v26"]["winner"]==r["target"] for r in rows),
                at_cap=sum(r["at_cap"]["winner"]==r["target"] for r in rows),
                median_threshold=float(np.median([r["region"]["lo"] for r in rows])),
                median_applied=float(np.median([r["b"] for r in rows])))

def development(d,seed):
    obj=read(d/f"development.{seed}.json")
    frozen=read(V30/"results/freeze.json")["controllers"][str(seed)]
    prior=next(c["dev"] for c in frozen["candidates"] if c["step"]==frozen["step"])
    require(obj["archived"]==prior,"Wrong development comparator")
    replay=obj["replay"]
    counts=("hit","n","routed","false_positive","negatives")
    book=read(V30/"panels/dev.json")
    expected={}
    for c in cases(book):
        if c["task"]=="reverse":
            for j,x in enumerate(c["queries"]):
                expected[c["group"],c["a"],j]=x["ids"],c["targets"][j]
    teacher=[y for j in range(12) for y in expected[j,0,0][1]]
    require(teacher==obj["teacher_targets"] and len(teacher)==len(obj["teacher26"])==prior["n"],
            "Calibration labels")
    runs={}
    for arm,data in obj["runs"].items():
        table={tuple(x["key"]):x for x in data}
        require(table.keys()==expected.keys() and len(data)==48,"Development rows")
        hits=0
        for k,x in table.items():
            require((x["query"],x["target"])==expected[k] and
                    x["active"]==[t["winner"] for t in x["active_steps"]],"Development labels")
            hits+=int(x["active"]==x["target"] and x["active_steps"][0]["active"])
        runs[arm]=hits
    rows=obj["geometry"]
    require(len(rows)==12 and set(runs)=={"v26","v30"},"Development coverage")
    for i,row in enumerate(rows):
        q,y=expected[i,0,0]
        require((row["group"],row["query"],row["target"],row["prose"])==
                (i,q,y[0],book["language"][i]["ids"]),"Pair assignment")
    wins=np.asarray([r["sweep"]["wins"] for r in rows])
    excess=np.asarray([r["sweep"]["excess"] for r in rows])
    require(wins.shape==excess.shape==(12,65) and np.isfinite(excess).all(),"Grid shape")
    samples=np.random.default_rng(31055).integers(0,12,size=(10000,12))
    sufficient=[]
    safe=[]
    for k,p in enumerate(obj["summary"]["points"]):
        values=excess[:,k]
        lower,upper=np.quantile(values[samples].mean(axis=1),[.025,.975])
        require(k==p["index"] and p["hits"]==int(wins[:,k].sum()) and
                np.allclose([lower,upper,values.mean()],[p["lower"],p["upper"],p["mean"]],
                            atol=1e-10,rtol=0),"Grid recount")
        if wins[:,k].sum()>=11:
            sufficient.append(k)
        if upper<=.25:
            safe.append(k)
    overlap=sorted(set(sufficient)&set(safe))
    require(len(obj["summary"]["points"])==65 and bool(overlap)==obj["summary"]["overlap"],
            "Grid overlap")
    return dict(geometry=geometry(rows),matched=all(prior[k]==replay[k] for k in counts),
                differences={k:replay[k]-v for k,v in prior.items()},v30_hits=replay["hit"],
                v26_hits=sum(t==w for t,w in zip(teacher,obj["teacher26"],strict=True)),
                free=runs,recall=sufficient,preserve=safe,overlap=overlap,
                nonmonotone=sum(bool((np.diff(x)>1e-5).any() and (np.diff(x)<-1e-5).any()) for x in excess),
                paired_overlap=int(np.any(wins & (excess<=.25),axis=1).sum()))


def decisions(d=D):
    past=history(d)
    failed=failures(d)
    dev={str(s):development(d,s) for s in (201,202)}
    valid=(not past["disagreements"] and not failed["disagreements"] and failed["geometry"]["valid"]
           and all(x["matched"] and x["geometry"]["valid"] for x in dev.values()))
    scored=audit(d,HERE/"panels")
    return dict(historical=past,failures=failed,development=dev,diagnostics_pass=valid,
                qualification=scored,decision="PASS" if valid and scored["pass"] else "HOLD")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history",action="store_true")
    args=ap.parse_args()
    integrity(args.history)
    from summary31 import recount
    require(json.loads(json.dumps(recount(D)))==read(RESULTS/"descriptive.json"),"Descriptive counts changed")
    result=decisions()
    require(json.loads(json.dumps(result,allow_nan=False))==read(RESULTS/"decision.json"),"Decision drift")
    print(json.dumps(dict(verified=True,decision=result["decision"],historical=result["historical"]["queries"],
         diagnoses=result["failures"]["classes"],v26=result["qualification"]["v26"]["pass"],
         v30=result["qualification"]["v30"]["pass"],fixtures=sum(sum(read(RESULTS/name).values()) for name in ("fixture_totals.json","older.json")))))
