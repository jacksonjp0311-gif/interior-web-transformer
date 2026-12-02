"""Run a clean, pinned development or sealed qualification revision against local assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"associative-v2"
sys.path.append(str(OLD))
REPO=HERE.parents[1]
REL=HERE.relative_to(REPO).as_posix()

def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args])

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def save(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")

def verify_assets(directory, records):
    paths={}
    for seed in (201,202):
        r=records[str(seed)]
        if Path(r["file"]).name!=r["file"]:
            raise ValueError("Invalid checkpoint name")
        path=directory/r["file"]
        if sha(path)!=r["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        paths[seed]=path
    return paths

def panel(split):
    directory=HERE/"panels"
    path=directory/(split+".json")
    if sha(path)!=read(directory/"sha256.json")[path.name]:
        raise ValueError("Panel checksum mismatch")
    b=read(path)
    if b["split"]!=split:
        raise ValueError("Wrong split")
    return b

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("fit","seal"),required=True)
    for s in ("dest","model","surgery-dir","ggml-lib","adapter","v20-fit"):
        ap.add_argument("--"+s,type=Path,required=True)
    ap.add_argument("--published-commit",required=True)
    a=ap.parse_args()
    if git("rev-parse","HEAD").decode().strip()!=a.published_commit or git("status","--porcelain").strip():
        raise ValueError("Study must run from its clean published revision")
    original=verify_assets(a.v20_fit,read(OLD/"results/freeze.json")["checkpoints"])
    if a.stage=="seal":
        fit_dir=a.dest.parent/"fit"
        pub=json.loads(git("show",a.published_commit+":"+REL+"/results/freeze.json"))
        if any(sha(fit_dir/(k+".json"))!=pub[k+"_sha256"] for k in ("selection","reset")):
            raise ValueError("Selected development receipts differ from their public freeze")
        ck=verify_assets(fit_dir,pub["checkpoints"])
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    deadline=time.monotonic()+int(os.environ["V19_SOFT_SECONDS"])-10
    from runtime20 import Runtime
    rt=Runtime.load(a,deadline)
    try:
        # Train identities only are used for the apparatus probe in either process.
        train=panel("train")
        g=train["groups"][0]
        reset=rt.reset_check(g["facts"]["0"][0],g["facts"]["1"][0],g["questions"][0])
        save(a.dest/"reset.json",reset)
        if reset["status"]!="PASS":
            raise RuntimeError("Memory-disabled reset failed")
        if a.stage=="fit":
            from fit21 import fit
            fit(rt,train,panel("dev"),original,a.dest,deadline)
        else:
            from qualification21 import qualify
            from secondary21 import run_secondary
            books={s:panel(s) for s in ("A","B")}
            qualify(rt,{**books,"reset_receipt":reset},ck,original,a.dest,deadline)
            run_secondary(rt,books,ck,original,a.dest,read(a.dest/"summary.json"),deadline)
    finally:
        save(a.dest/"runtime_resource.json",rt.resources())
        save(a.dest/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,
            "numpy":__import__("numpy").__version__,"platform":platform.system(),"arch":platform.machine(),
            "seeded_deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
            "torch_intraop":torch.get_num_threads(),"torch_interop":torch.get_num_interop_threads(),
            "stage_commit":a.published_commit,"previous_checkpoints":read(OLD/"results/freeze.json")["checkpoints"]})

if __name__=="__main__":
    main()
