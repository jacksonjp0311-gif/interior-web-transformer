"""Rebuild all reached decisions from the released evidence without a model."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
from paths32 import HERE,V30,V21,V22,V24,V25,V26
from audit26 import lines,require
from verify32 import audit
from collections import Counter
import math
import numpy as np
import books32
from plan30 import cases

BASE = "83afc3e9d2f7e524f5d8949504c82f20113f5798"
REG = "97dd17c553f3666a0326a039eaa94bf3ca5f9e2d"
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
    seen=books32.excluded()
    texts=set()
    for s in books32.SEEDS:
        path=HERE/"panels"/(s+".json")
        b=read(path)
        require(fr["panel_hashes"][path.name]==sha(path) and b["seed"]==books32.SEEDS[s],"Book drift")
        keys,values=books32.old.identities(b)
        require(seen.isdisjoint(keys+values) and set(keys).isdisjoint(values),"Identity overlap")
        seen.update(keys+values)
        texts.update(tuple(x["ids"]) for x in b["language"])
    require(len(texts)==64,"Repeated language prompt")


    steps=[x["key"] for x in lines(D/"progress.jsonl")]
    require(steps[:4]==["frozen","development/201","development/202","selection/locked"]
            and steps[-1]=="closed" and "primary/closed" in steps,"Protocol order")
    require(len([x for x in steps if x.endswith("/complete") and x.split("/")[0] in
                 ("v26","v30","candidate")])==12,"Incomplete primary schedule")
    factor=read(D/"metric.json")
    require(factor["bytes"]==2048*2048*4 and len(bytes.fromhex(factor["sha256"]))==32,"Wrong metric")


def recount():
    from summary32 import summarize
    primary=audit(D,HERE/"panels")
    require(json.loads(json.dumps(primary,allow_nan=False))==read(D/"primary.json"),"Decision changed")
    computed=summarize(D)
    require(json.loads(json.dumps(computed,allow_nan=False))==read(RESULTS/"descriptive.json"),
            "Descriptive summary changed")
    status=read(D/"summary.json")
    require(primary["stage1"]==status["stage1"],"Primary gate drift")
    if not primary["stage1"]:
        require(status==dict(stage1=False,stage2="blocked",stage3="blocked",release="HOLD") and
                not any(D.glob("natural*")),"Unqualified continuation")
    else:
        from generalize30 import decide
        from independent30 import language_summary
        from verify32 import check_force
        rows=lines(D/"natural.jsonl")
        score=decide(rows)
        lang=lines(D/"natural_language.jsonl")
        scores={}
        for split in ("naturalA","naturalB"):
            for seed in (201,202):
                data=[r for r in lang if (r["split"],r["seed"])==(split,seed)]
                positive={(x["group"],x["a"]):x for x in rows if (x["split"],x["seed"])==(split,seed)
                          and x["task"]=="latest" and x["variant"]==x["delay"]==0}
                for rec in data:
                    check_force(rec,positive[rec["donor_group"],rec["donor_a"]]["active_steps"][0])
                scores[f"{split}/{seed}"]=language_summary(read(V30/"panels"/(split+".json")),data,positive)
        score["language"]=scores
        score["pass"] &= all(x["pass"] and x["forced_pass"] for x in scores.values())
        require(score==read(D/"natural.json") and score["pass"]==status["stage2"],"Stage 2 drift")
    return status


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history",action="store_true")
    args=ap.parse_args()
    integrity(args.history)
    s=recount()
    print(json.dumps(dict(verified=True,**s,selected=read(D/"selection.json")["selected"],
                     fixtures=sum(sum(read(RESULTS/k).values()) for k in ("fixture_totals.json","older.json")))))
