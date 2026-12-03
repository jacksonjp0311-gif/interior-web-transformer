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
from paths26 import HERE, V21, V22, V24, V25
from ordered25 import Scratch, Interface
from measure25 import SEEDS, emit
from mutable26 import Mutable
from measure26 import audit_roles, measure, language, references, timing, challenge
from saturation26 import stress
from tasks26 import cases
from audit26 import assess, audit
import selector25
from contextlib import ExitStack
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
    ap.add_argument("--stage",choices=("seal",),required=True)
    for name in ("model","adapter","surgery-dir","ggml-lib","v21-fit","v22-fit","v24-fit","v25-fit","dest"):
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
    refs24=read(V24/"results/freeze.json")["checkpoints"]
    aligned=verify_assets(a.v24_fit,refs24)
    from reader24 import Reader
    readers={s:Reader.load(aligned[s],Prior.load(old[s])).eval().requires_grad_(False) for s in SEEDS}
    if any(m.arm!="B_gate" or any(p.requires_grad for p in m.parameters()) for m in readers.values()):
        raise ValueError("Wrong legacy arm or unfrozen historical parameters")
    frozen=read(V25/"results/freeze.json")
    if frozen["selected_arm"]!="shared":
        raise ValueError("Unexpected historical selection")
    refs25=frozen["checkpoints"]
    paths=verify_assets(a.v25_fit,refs25)
    selectors={s:selector25.load(paths[s]) for s in SEEDS}
    if any(s!=selectors[s].seed for s in SEEDS):
        raise ValueError("Unexpected frozen selector seed")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    deadline=time.monotonic()+int(os.environ["V19_SOFT_SECONDS"])-12
    from runtime20 import Runtime
    rt=Runtime.load(a,deadline)
    dest=a.dest
    try:
        g=read(V25/"panels/train.json")["groups"][0]["variants"][0]
        reset=rt.reset_check(g["facts"]["0"][0]["ids"],g["facts"]["1"][0]["ids"],g["questions"][0]["ids"])
        save(dest/"reset.json",reset)
        if reset["status"]!="PASS":
            raise ValueError("Context reset failed")
        resources,role_rows,language_rows={},[],[]
        primary=[]
        with ExitStack() as stack:
            def log(name):
                return stack.enter_context((dest/(name+".jsonl")).open("x",encoding="utf8",newline="\n"))
            out=stack.enter_context(gzip.open(dest/"predictions.jsonl.gz","xt",encoding="utf8",newline="\n",compresslevel=1))
            roles,lang,progress,tx,order,history,policy=map(log,(
                "roles","language","progress","transactions","order","references","policy"))
            def tick(key):
                emit(progress,key=key,remaining_seconds=deadline-time.monotonic())
                progress.flush()
            def write(port,items):
                for item in items:
                    emit(port,**item)
                port.flush()
            for split in ("A","B"):
                book=panel(split)
                scratch=Scratch(rt)
                plans=list(cases(book))
                for seed in SEEDS:
                    key=f"{split}/{seed}"
                    args=rt,readers[seed],selectors[seed]
                    model,prior=Mutable(*args),Interface(*args,"shared")
                    parsed=list(audit_roles(model,book,plans,scratch))
                    write(roles,parsed)
                    role_rows.extend(parsed)
                    batch,events,cost=measure(model,prior,book,plans,scratch,lambda step:tick(key+"/"+step))
                    write(out,batch)
                    primary.extend(batch)
                    write(tx,events)
                    secondary,events,order_cost=measure(model,prior,book,list(cases(book,True)),
                                                       scratch,lambda step:tick(key+"/order/"+step))
                    write(order,secondary)
                    write(tx,events)
                    write(policy,[stress(model,book,scratch)])
                    probes=list(language(model,prior,book,scratch))
                    write(lang,probes)
                    language_rows.extend(probes)
                    resources[key]=dict(paired=cost,order=order_cost,uncached=timing(model,book))
                    tick(key+"/controls")
                baseline,seconds=references(rt,book,plans)
                write(history,baseline)
                resources[split]=dict(reference_seconds=seconds,scratch=scratch.report())
                tick(split+"/references")
        save(dest/"resources.json",resources)
        decision=assess(primary,language_rows,role_rows)
        save(dest/"decision.json",decision)
        check=audit(dest,HERE/"panels")
        save(dest/"independent.json",check)
        extra=0
        if decision["pass"]:
            with (dest/"challenge.jsonl").open("x",encoding="utf8",newline="\n") as f:
                for split in ("extraA","extraB"):
                    book=panel(split)
                    scratch=Scratch(rt)
                    for seed in SEEDS:
                        args=rt,readers[seed],selectors[seed]
                        results=challenge(Mutable(*args),Interface(*args,"shared"),book,scratch)
                        write(f,results)
                        extra+=len(results)
        save(dest/"summary.json",dict(primary=decision["pass"],challenge_rows=extra,
             predictions_sha256=sha(dest/"predictions.jsonl.gz")))
    finally:
        save(dest/"runtime_resource.json",rt.resources())
        save(dest/"environment.json",dict(stage_commit=a.published_commit,stage=a.stage,
             python=platform.python_version(),torch=torch.__version__,numpy=__import__("numpy").__version__,
             platform=platform.system(),architecture=platform.machine(),torch_threads=torch.get_num_threads(),
             deterministic=torch.are_deterministic_algorithms_enabled(),v21_checkpoints=refs,
             v22_checkpoints=refs22,v24_checkpoints=refs24,v25_checkpoints=refs25))


if __name__=="__main__":
    main()
