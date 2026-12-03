"""Rebuild all reached decisions from the released evidence without a model."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
from paths30 import HERE,V21,V22,V24,V25,V26
from audit26 import lines,require
from independent30 import audit,stress,language_summary
from books30 import identities,excluded
from plan30 import cases

BASE = "93bd60be36abbbc465da17b1110b229fbce081b6"
REG = "a0f853f32014096c25d43df5a60aa01c967d102b"
ROOT = HERE.parents[1]
PKG = HERE.relative_to(ROOT).as_posix()
RESULTS = HERE/"results"
CAL = RESULTS/"seal"
D = RESULTS/"resume"
CONT = "8ef231fa91700812c1cf9ccb0da5e15c1ca4a6cf"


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
    require(env["stage_commit"]==CONT and env["deterministic"],"Wrong worker revision")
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
    first=read(CAL/"resource.json")
    require(first["status"]=="worker_failed" and first["exit_code"]==1 and
            first["peak_bytes"]<48*1024**3 and read(CAL/"environment.json")["stage_commit"]==REG and
            read(CAL/"runtime_resource.json")["provenance"]==native["provenance"] and
            read(CAL/"reset.json")["status"]=="PASS" and sha(CAL/"freeze.json")==sha(D/"freeze.json"),
            "Pre-scoring receipt mismatch")
    if history:
        require(git("rev-parse",CONT+"^")==REG,"Unexpected continuation parent")
        git("merge-base","--is-ancestor",CONT,"HEAD")
        fixed=git("ls-tree","-r","--name-only",CONT,"--",PKG).splitlines()
        require(not git("diff","--name-only",CONT,"--",*fixed),"Changed continuation")
    guard=read(D/"resource.json")
    require(guard["exit_code"]==0 and guard["status"]=="complete" and guard["stage"]=="resume"
            and 0<guard["wall_seconds"]<=15826 and guard["wall_seconds"]+first["wall_seconds"]<=16200
            and 0<guard["peak_bytes"]<48*1024**3 and 0<guard["logical_cpus"]<=8
            and guard["campaign_bytes_before_receipt"]<1024**3,"Budget mismatch")


def selection():
    freeze=read(D/"freeze.json")
    require(freeze["protocol_commit"]==REG and read(RESULTS/"freeze.json")==freeze,
            "Controller selection receipt mismatch")
    books=read(HERE/"panels/sha256.json")
    require(books==freeze["panel_hashes"] and set(books)=={n+".json" for n in
            ("train","dev","A","B","naturalA","naturalB")},"Changed panel list")
    seen=excluded()
    prompts=set()
    for name,h in books.items():
        path=HERE/"panels"/name
        require(h==sha(path),"Changed source panel")
        book=read(path)
        keys,answers=map(set,identities(book))
        require(not keys.intersection(answers) and not seen.intersection(keys|answers),"Identity leakage")
        seen.update(keys|answers)
        for row in book["language"]:
            ids=tuple(row["ids"])
            require(ids not in prompts,"Repeated ordinary prompt")
            prompts.add(ids)
    def rank(r):
        d=r["dev"]
        feasible=(d["hit"]>=.9*d["n"] and d["false_positive"]==0)
        return (not feasible,d["forced_kl"] if feasible else d["loss"],d["loss"],r["step"])
    selected={}
    for key in ("201","202"):
        s=freeze["controllers"][key]
        options=s["candidates"]
        require([v["step"] for v in options]==[0,8,16,32,48,64],"Changed development budget")
        win=min(options,key=rank)
        require(s["step"]==win["step"] and win["sha256"]==s["sha256"]
                and s["shared_bytes"]==8232 and max(s["train_head_max_error"],s["dev_head_max_error"])<.005,
                "Wrong controller or calibration check")
        for opt in options:
            for name in ("train","dev"):
                x=opt[name]
                value=x["ce"]+.25*x["margin_penalty"]+x["bce"]+.25*x["forced_kl"]+x["adaptive_kl"]
                require(abs(x["loss"]-value)<1e-4 and x["n"]==30 and x["negatives"]==40,"Calibration loss")
        selected[key]=s["step"]
    progress=[r["key"] for r in lines(CAL/"progress.jsonl")]+[r["key"] for r in lines(D/"progress.jsonl")]
    require(progress[:13]==[f"fit/{s}/step-{i}" for s in (201,202) for i in (0,8,16,32,48,64)]+["frozen"]
            and progress[13]=="frozen" and progress[-1]=="decision","Out-of-order study markers")
    return selected


def transactions(folder,source):
    tx=lines(folder/"transactions.jsonl")
    for split in ("A","B"):
        plans=list(cases(read(source/"panels"/(split+".json"))))
        for seed in (201,202):
            actual=[r for r in tx if r["seed"]==seed and r["split"]==split]
            for c,r in zip(plans,actual,strict=True):
                require(all(c[k]==r[k] for k in ("task","group","a")),"Transaction key")
                previous=(0,0)
                for x,(status,n,facts) in zip(c["history"],r["writes"],strict=True):
                    require(0<=facts<=n<=61 and n<=4*facts and
                            (status=="ok" or previous==(n,facts)),"Transaction size")
                    previous=n,facts
                g=r["geometry"]
                require(previous==(g["n"],g["facts"]) and g["bytes"]==515636 and
                        1<=g["condition"]<=1+4*n*1.0001**2+1e-8 and g["exact_collisions"]==0,
                        "Packed bank geometry")
    require(len(tx)==4*len(plans),"Transaction count")


def replay(history=False):
    integrity(history)
    steps=selection()
    decisions={}
    for cohort,source in (("historical",V26),("fresh",HERE)):
        folder=D/cohort
        transactions(folder,source)
        decision=audit(folder,source/"panels")
        require(decision==read(folder/"decision.json"),"Gate mismatch")
        decisions[cohort]={k:v for k,v in decision.items() if k!="panels"}
    rejection=stress(D/"fresh",HERE/"panels")
    require(rejection==read(D/"rejections.json"),"Rejection recount")
    eligible=all(v["pass"] for v in decisions.values()) and rejection["pass"]
    summary=read(D/"summary.json")
    require(eligible==summary["stage1"] and summary["freeze_sha256"]==sha(D/"freeze.json"),
            "Wrong eligibility or controllers")
    if not eligible:
        require(summary["stage2"]==summary["stage3"]=="blocked" and
                not any(D.glob("natural*")) and summary["release"]=="HOLD","Illicit advance")
    else:
        from generalize30 import decide
        natural=lines(D/"natural.jsonl")
        general=decide(natural)
        lang=lines(D/"natural_language.jsonl")
        prose={}
        for split in ("naturalA","naturalB"):
            book=read(HERE/"panels"/(split+".json"))
            for seed in (201,202):
                positive={(r["group"],r["a"]):r for r in natural if r["split"]==split and
                          r["seed"]==seed and r["task"]=="latest" and r["variant"]==r["delay"]==0}
                prose[f"{split}/{seed}"]=language_summary(book,[r for r in lang if
                    r["seed"]==seed and r["split"]==split],positive)
        general["language"]=prose
        general["pass"] &= all(v["pass"] and v["forced_pass"] for v in prose.values())
        require(general==read(D/"natural.json") and summary["stage2"]==general["pass"],
                "Wrong conditional outcome")
    return dict(selection=steps,**decisions,rejections=rejection["pass"],**summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",action="store_true")
    args=parser.parse_args()
    print(json.dumps(replay(args.history),indent=2))
