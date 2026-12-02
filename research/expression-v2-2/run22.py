"""Run one registered CPU stage from a verified clean commit."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import torch
from paths22 import HERE, V21
from run21 import sha, read, save, verify_assets

REPO=HERE.parents[1]
PREFIX=HERE.relative_to(REPO).as_posix()

def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args])

def panel(s):
    path=HERE/"panels"/(s+".json")
    if sha(path)!=read(path.parent/"sha256.json")[path.name]:
        raise ValueError("Panel hash mismatch")
    book=read(path)
    if book["split"]!=s:raise ValueError("Wrong data split")
    return book

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("fit","seal"),required=True)
    for name in ("model","adapter","surgery-dir","ggml-lib","v21-fit","dest"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--published-commit",required=True)
    a=ap.parse_args()
    if git("rev-parse","HEAD").decode().strip()!=a.published_commit or git("status","--porcelain").strip():
        raise ValueError("Worker revision must be the exact clean, published revision")
    refs=read(V21/"results/freeze.json")["checkpoints"]
    old=verify_assets(a.v21_fit,refs)
    if a.stage=="seal":
        fitdir=a.dest.parent/"fit"
        freeze=json.loads(git("show",a.published_commit+":"+PREFIX+"/results/freeze.json"))
        for k in ("selection","reset"):
            if freeze[k+"_sha256"]!=sha(fitdir/(k+".json")):raise ValueError("Published fit receipt differs")
        if freeze["checkpoints"]!=read(fitdir/"selection.json")["checkpoints"]:
            raise ValueError("Published checkpoint selection differs")
        selected=verify_assets(fitdir,freeze["checkpoints"])
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    deadline=time.monotonic()+int(os.environ["V19_SOFT_SECONDS"])-12
    from runtime20 import Runtime
    rt=Runtime.load(a,deadline)
    try:
        train=panel("train")
        g=train["groups"][0]
        reset=rt.reset_check(g["facts"]["0"][0],g["facts"]["1"][0],g["questions"][0])
        save(a.dest/"reset.json",reset)
        if reset["status"]!="PASS":raise ValueError("Frozen native reset parity failed")
        if a.stage=="fit":
            from fit22 import fit
            fit(rt,train,panel("dev"),old,a.dest,deadline)
        else:
            from qualification22 import qualify
            qualify(rt,{s:panel(s) for s in ("A","B")},selected,old,a.dest,deadline,reset)
    finally:
        save(a.dest/"runtime_resource.json",rt.resources())
        save(a.dest/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,
            "numpy":__import__("numpy").__version__,"platform":platform.system(),"architecture":platform.machine(),
            "stage_commit":a.published_commit,"torch_threads":torch.get_num_threads(),
            "deterministic":torch.are_deterministic_algorithms_enabled(),"v21_checkpoints":refs})
if __name__=="__main__": main()
