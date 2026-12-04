"""Frozen readout comparison on historical, development, then sealed data."""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import torch
from paths33 import HERE, V30, V21, V22, V24, V25, V26
from ordered25 import Scratch, Interface
from measure25 import SEEDS, emit
from measure32 import roles, run
from plan30 import cases
from controller30 import Controller
from interface30 import Memory
from influence32 import metric, Influence, POLICIES, digest
from development33 import evaluate, calibrate, policies
from intact33 import extract
from verify33 import select, audit, ARMS
import selector25
from contextlib import ExitStack
from run21 import sha, read, save, verify_assets

REPO=HERE.parents[1]
PREFIX=HERE.relative_to(REPO).as_posix()

def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args])

def panel(s,source=HERE):
    path=source/"panels"/(s+".json")
    if sha(path)!=read(path.parent/"sha256.json")[path.name]:
        raise ValueError("Panel hash mismatch")
    book=read(path)
    if book["split"]!=s:raise ValueError("Wrong data split")
    return book

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("seal",),required=True)
    for name in ("model","adapter","surgery-dir","ggml-lib","v21-fit","v22-fit","v24-fit","v25-fit","v30-fit","dest"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--published-commit",required=True)
    a=ap.parse_args()
    if git("rev-parse","HEAD").decode().strip()!=a.published_commit or git("status","--porcelain").strip():
        raise ValueError("Worker revision must be the exact clean, published revision")
    refs=read(V21/"results/freeze.json")["checkpoints"]
    ridge=verify_assets(a.v21_fit,refs)
    refs22=read(V22/"results/freeze.json")["checkpoints"]
    old=verify_assets(a.v22_fit,refs22)
    from reader22 import Reader as Prior, Memory as PriorMemory, state_digest
    for seed,source in old.items():
        previous=PriorMemory.load(ridge[seed])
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
        progress=(dest/"progress.jsonl").open("x", encoding="utf8", newline="\n")
        def tick(key):
            emit(progress,key=key,remaining_seconds=deadline-time.monotonic())
            progress.flush()
        train=panel("train",V30)
        frozen=read(V30/"results/freeze.json")
        checks=frozen["controllers"]
        chosen={}
        for seed in SEEDS:
            path=a.v30_fit/f"controller.{seed}.pt"
            rec=checks[str(seed)]
            if sha(path)!=rec["checkpoint_sha256"]:
                raise ValueError("Wrong controller file")
            restored=Controller()
            restored.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            if restored.digest()!=rec["sha256"]:
                raise ValueError("Gain checkpoint mismatch")
            chosen[seed]=restored.eval().requires_grad_(False)
        roots={s:Memory(rt,readers[s],train["markers"]) for s in SEEDS}
        save(dest/"freeze.json",dict(protocol_commit=a.published_commit,
             panel_hashes=read(HERE/"panels/sha256.json"),
             inherited_sha256=sha(V30/"results/freeze.json"),
             controller_files={s:checks[str(s)]["checkpoint_sha256"] for s in SEEDS},
             bank_payload=len(roots[201].dumps()),cursor_bytes=1))
        tick("frozen")
        resources={}
        with torch.no_grad():
            gram=metric(rt)
            valid=panel("dev",V30)
            references={}
            for book in (train,valid):
                split=book["split"]
                references[split]={}
                for mode in ("literal","canonical"):
                    rows,h=extract(rt,book,tick,canonical=mode=="canonical")
                    save(dest/f"intact.{split}.{mode}.json",rows)
                    references[split][mode]=h
            dev,nets={},{}
            scratch=Scratch(rt)
            for seed in SEEDS:
                fit=calibrate(rt,roots[seed],train,references["train"],gram,scratch)
                nets[seed]=policies(gram,fit)
                dev[seed]=evaluate(rt,roots[seed],chosen[seed],valid,nets[seed],
                                  references["dev"],gram,fit,scratch)
                save(dest/f"development.{seed}.json",dev[seed])
                tick(f"development/{seed}")
            lock=select(dev)
            save(dest/"selection.json",lock)
            del references,scratch,rows,h
            selected={s:nets[s][lock["selected"]] for s in SEEDS}
            save(dest/"metric.json",dict(bytes=gram.numel()*gram.element_size(),sha256=digest(gram)))
            tick("selection/locked")
            with ExitStack() as stack:
                ports={}
                for arm in ARMS:
                    place=dest/arm
                    place.mkdir()
                    ports[arm]=[stack.enter_context(gzip.open(place/"predictions.jsonl.gz","xt",
                                 encoding="utf8",newline="\n",compresslevel=1))]
                    for name in ("transactions","language","rejections","ordered","ordered_tx","roles"):
                        ports[arm].append(stack.enter_context((place/(name+".jsonl")).open(
                            "x",encoding="utf8",newline="\n")))
                def write(f,items):
                    for item in items:
                        emit(f,**item)
                    f.flush()
                for split in ("A","B"):
                    book=panel(split)
                    if book["markers"]!=train["markers"]:
                        raise ValueError("Grammar changed")
                    plans=list(cases(book))
                    scratch=Scratch(rt)
                    for seed in SEEDS:
                        root=roots[seed]
                        prior=Interface(rt,readers[seed],selectors[seed],"shared")
                        reference=None
                        arms=dict(v26=readers[seed],v30=chosen[seed],v32=nets[seed]["v32"],
                                  raw=nets[seed]["raw"],shuffle=nets[seed]["shuffle_"+lock["selected"]],
                                  candidate=selected[seed])
                        for arm in ARMS:
                            net=arms[arm]
                            k=f"{arm}/{split}/{seed}"
                            result=run(rt,root,net,book,plans,scratch,prior,lambda s:tick(k+"/"+s),reference)
                            if arm=="v26":
                                reference=result[:2]
                            for f,data in zip(ports[arm][:-1],result[:-1],strict=True):
                                write(f,data)
                            write(ports[arm][-1],roles(book,plans,seed,root.markers))
                            resources[k]=dict(costs=result[-1],cache=scratch.report())
                            if root.bank.n or chosen[seed].digest()!=checks[str(seed)]["sha256"]:
                                raise RuntimeError("Unexpected stream or controller mutation")
                            tick(k+"/complete")
        save(dest/"costs.json",resources)
        tick("primary/closed")
        decision=audit(dest)
        save(dest/"primary.json",decision)
        status=dict(stage1=decision["stage1"],stage2="blocked",stage3="blocked",release="HOLD")
        if decision["stage1"]:
            from conditional33 import run_natural
            with torch.no_grad():
                status["stage2"]=run_natural(dest,panel,roots,selected,tick)
            if status["stage2"]:
                status["stage3"]="eligible"
        save(dest/"summary.json",status)
        tick("closed")
        progress.close()
    finally:
        save(dest/"runtime_resource.json",rt.resources())
        save(dest/"environment.json",dict(stage_commit=a.published_commit,stage=a.stage,
             python=platform.python_version(),torch=torch.__version__,numpy=__import__("numpy").__version__,
             platform=platform.system(),architecture=platform.machine(),torch_threads=torch.get_num_threads(),
             deterministic=torch.are_deterministic_algorithms_enabled(),v21_checkpoints=refs,
             v22_checkpoints=refs22,v24_checkpoints=refs24,v25_checkpoints=refs25))


if __name__=="__main__":
    main()
