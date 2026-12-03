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
from paths25 import HERE, V21, V22, V24
from ordered25 import Scratch, Interface
from measure25 import ARMS, SEEDS, unique_roles, disabled, trials, language, selection, gates, emit
from secondary25 import references, absent, timing, challenge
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
    ap.add_argument("--stage",choices=("fit","seal"),required=True)
    for name in ("model","adapter","surgery-dir","ggml-lib","v21-fit","v22-fit","v24-fit","dest"):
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
    selectors,receipts,checks={}, {}, {}
    if a.stage=="seal":
        fitdir=a.dest.parent/"fit"
        frozen=json.loads(git("show",a.published_commit+":"+PREFIX+"/results/freeze.json"))
        for k in ("selection","reset"):
            if frozen[k+"_sha256"]!=sha(fitdir/(k+".json")):
                raise ValueError("Published development hash mismatch")
        sel=read(fitdir/"selection.json")
        if not sel["ready_for_seal"] or any(frozen[k]!=sel[k] for k in ("checkpoints","all_checkpoints","selected_arm")):
            raise ValueError("Selection mismatch")
        selected=frozen["selected_arm"]
        for seed in SEEDS:
            rec=frozen["checkpoints"][str(seed)]
            if rec["file"]!=f"selector.{seed}.pt" or sha(fitdir/rec["file"])!=rec["sha256"]:
                raise ValueError("Selector changed")
            selectors[seed]=selector25.load(fitdir/rec["file"])
            if selectors[seed].seed!=seed:
                raise ValueError("Selector seed changed")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    deadline=time.monotonic()+int(os.environ["V19_SOFT_SECONDS"])-12
    from runtime20 import Runtime
    rt=Runtime.load(a,deadline)
    dev=a.stage=="fit"
    dest=a.dest
    try:
        train=panel("train")
        g=train["groups"][0]["variants"][0]
        reset=rt.reset_check(g["facts"]["0"][0]["ids"],g["facts"]["1"][0]["ids"],g["questions"][0]["ids"])
        save(dest/"reset.json",reset)
        if reset["status"]!="PASS":
            raise ValueError("Context reset failed")
        if dev:
            for seed in SEEDS:
                fit_start=time.monotonic()
                selectors[seed],receipts[seed]=selector25.fit(rt,train,seed)
                path=dest/f"selector.{seed}.pt"
                selectors[seed].save(path)
                selectors[seed]=selector25.load(path)
                checks[str(seed)]=dict(file=path.name,sha256=sha(path))
                receipts[seed]["fit_seconds"]=time.monotonic()-fit_start
            save(dest/"fit.json",receipts)
        langs,passed,details,structural,resource,dev_rows={},{},{},{},{},[]
        with ExitStack() as stack:
            def log(name):
                return stack.enter_context((dest/(name+".jsonl")).open("x",encoding="utf8",newline="\n"))
            out=stack.enter_context(gzip.open(dest/"predictions.jsonl.gz","xt",encoding="utf8",newline="\n",compresslevel=1))
            roles,lang,progress,zeros=map(log,("roles","language","progress","disabled"))
            if not dev:
                misses,history=map(log,("absent","references"))
            for split in (("dev",) if dev else ("A","B")):
                book=panel(split)
                scratch=Scratch(rt)
                zero=disabled(rt,book,scratch,dev)
                for q,(tokens,steps) in zero.items():
                    emit(zeros,split=split,query=q,generated=tokens,steps=steps)
                for seed in SEEDS:
                    args=rt,readers[seed],selectors[seed]
                    model=Interface(*args,"shared")
                    structural[f"{split}/{seed}"]=unique_roles(book,model,scratch,roles)
                    roles.flush()
                    modes=[("learned",arm) for arm in ARMS]
                    if dev:
                        modes.extend((mode,arm) for mode in ("oracle","fixed") for arm in ARMS[:2])
                    for mode,family in modes:
                        model=Interface(*args,family,mode)
                        arm=family if mode=="learned" else mode+"_"+family
                        key=f"{split}/{seed}/{arm}"
                        rows,resource[key]=trials(model,arm,book,scratch,zero,out,dev)
                        if mode=="learned":
                            langs[key]=language(model,arm,book,scratch,lang)
                            lang.flush()
                        if dev:
                            dev_rows.extend(rows)
                        else:
                            passed[key],details[key]=gates(rows,langs[key])
                            absent(model,arm,book,scratch,misses)
                        emit(progress,key=key,rows=len(rows),remaining_seconds=deadline-time.monotonic())
                        progress.flush()
                resource[split]=scratch.report()
                if not dev:
                    resource[split]["references"]=references(rt,book,history,Interface(*args,selected).size)
                    emit(progress,key=split+"/references",remaining_seconds=deadline-time.monotonic())
                    progress.flush()
                    resource[split]["uncached"]=timing(Interface(rt,readers[201],selectors[201],selected),book)
        save(dest/"resources.json",resource)
        if dev:
            selected,ranking=selection(dev_rows,langs)
            save(dest/"selection.json",dict(selected_arm=selected,ranking=ranking,ready_for_seal=True,
                 checkpoints=checks,all_checkpoints=checks,structural=structural,language=langs,
                 source_hashes=refs24,decision="freeze_only"))
        else:
            primary=all(passed[f"{s}/{seed}/{selected}"] for s in ("A","B") for seed in SEEDS)
            eligible=primary and all(structural.values())
            extra=0
            if eligible:
                with (dest/"challenge.jsonl").open("x",encoding="utf8",newline="\n") as log_extra:
                    for split in ("extraA","extraB"):
                        book=panel(split)
                        scratch=Scratch(rt)
                        for seed in SEEDS:
                            extra+=challenge(Interface(rt,readers[seed],selectors[seed],selected),book,scratch,log_extra)
            save(dest/"summary.json",dict(selected=selected,primary=primary,passes=passed,details=details,
                 structural=structural,eligible=eligible,challenge_rows=extra,source=refs24,
                 selectors=frozen["checkpoints"],predictions_sha256=sha(dest/"predictions.jsonl.gz")))
    finally:
        save(dest/"runtime_resource.json",rt.resources())
        save(dest/"environment.json",dict(stage_commit=a.published_commit,stage=a.stage,
             python=platform.python_version(),torch=torch.__version__,numpy=__import__("numpy").__version__,
             platform=platform.system(),architecture=platform.machine(),torch_threads=torch.get_num_threads(),
             deterministic=torch.are_deterministic_algorithms_enabled(),v21_checkpoints=refs,
             v22_checkpoints=refs22,v24_checkpoints=refs24))


if __name__=="__main__":
    main()
