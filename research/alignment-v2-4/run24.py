"""Run one registered CPU stage from a verified clean commit."""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import torch
from geometry24 import Geometry
from paths24 import HERE, V21, V22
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
    for name in ("model","adapter","surgery-dir","ggml-lib","v21-fit","v22-fit","dest"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--published-commit",required=True)
    a=ap.parse_args()
    if git("rev-parse","HEAD").decode().strip()!=a.published_commit or git("status","--porcelain").strip():
        raise ValueError("Worker revision must be the exact clean, published revision")
    refs=read(V21/"results/freeze.json")["checkpoints"]
    ridge=verify_assets(a.v21_fit,refs)
    refs22=read(V22/"results/freeze.json")["checkpoints"]
    old=verify_assets(a.v22_fit,refs22)
    from reader22 import Reader as Prior, Memory, state_digest
    for seed,source in old.items():
        previous=Memory.load(ridge[seed])
        native_reader=Prior.load(source,previous)
        if native_reader.arm!="D" or state_digest(native_reader.frozen)!=state_digest(previous):
            raise ValueError("Incorrect inherited readout or writer")
    if a.stage=="seal":
        fitdir=a.dest.parent/"fit"
        freeze=json.loads(git("show",a.published_commit+":"+PREFIX+"/results/freeze.json"))
        for k in ("selection","reset"):
            if freeze[k+"_sha256"]!=sha(fitdir/(k+".json")):raise ValueError("Published fit receipt differs")
        selection=read(fitdir/"selection.json")
        if not selection.get("ready_for_seal") or any(freeze[k]!=selection[k] for k in ("checkpoints","all_checkpoints","selected_arm")):
            raise ValueError("Published checkpoint selection differs")
        from reader24 import ARMS, Reader
        selected=freeze["selected_arm"]
        models,provenance={},{}
        for seed in (201,202):
            source=Prior.load(old[seed])
            for arm in ARMS:
                name=f"{arm}.{seed}"
                ck=freeze["all_checkpoints"][name]
                if arm==selected and ck!=freeze["checkpoints"][str(seed)]:
                    raise ValueError("Incorrect winning pair")
                if Path(ck["file"]).name!=ck["file"] or sha(fitdir/ck["file"])!=ck["sha256"]:
                    raise ValueError("Incorrect controller hash")
                models[name]=Reader.load(fitdir/ck["file"],source).eval().requires_grad_(False)
                provenance[name]=dict(sha256=ck["sha256"],source_sha256=sha(old[seed]))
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
        from store24 import OfflineCache
        geometry=Geometry(rt)
        books={"train":train,"dev":panel("dev")} if a.stage=="fit" else {s:panel(s) for s in ("A","B")}
        with gzip.open(a.dest/"geometry.jsonl.gz","xt",encoding="utf8",newline="\n",compresslevel=1) as log:
            caches={s:OfflineCache(rt,geometry,s,log) for s in books}
            try:
                if a.stage=="fit":
                    from fit24 import fit
                    # Batch the stateless training prompts. No STORE or label is handled here.
                    train_queries=[q for g in train["groups"] for q in g["questions"][:2]]
                    train_queries.extend(p["ids"][:-1] for p in train["language"])
                    caches["train"].for_arm("A")(train_queries)
                    fit(rt,train,books["dev"],old,a.dest,deadline,caches["train"],caches["dev"])
                else:
                    from qualification24 import qualify
                    from diagnose24 import diagnose
                    from secondary24 import secondary
                    summary=qualify(rt,books,models,selected,a.dest,deadline,reset,caches,provenance,diagnose)
                    secondary(rt,books,models,selected,a.dest,summary,geometry,deadline)
            finally:
                save(a.dest/"store_resource.json",dict(geometry=geometry.resources(),
                     splits={k:c.resources() for k,c in caches.items()}))
    finally:
        save(a.dest/"runtime_resource.json",rt.resources())
        save(a.dest/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,
            "numpy":__import__("numpy").__version__,"platform":platform.system(),"architecture":platform.machine(),
            "stage_commit":a.published_commit,"torch_threads":torch.get_num_threads(),
            "deterministic":torch.are_deterministic_algorithms_enabled(),"v21_checkpoints":refs,"v22_checkpoints":refs22})
if __name__=="__main__": main()
