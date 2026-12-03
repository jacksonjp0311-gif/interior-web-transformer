"""Resume at the frozen registration boundary without fitting."""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import torch
from paths30 import HERE, V21, V22, V24, V25, V26
from ordered25 import Scratch, Interface
from measure25 import SEEDS, emit
from measure30 import roles, matched, language, rejections
from plan30 import cases
from controller30 import Controller
from interface30 import Memory
from independent30 import audit, stress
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
    ap.add_argument("--stage",choices=("resume",),required=True)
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
        train=panel("train")
        initial=dest.parent/"seal"
        frozen_path=initial/"freeze.json"
        if sha(frozen_path)!=sha(HERE/"results/freeze.json"):
            raise ValueError("Wrong pre-scoring freeze")
        frozen=read(frozen_path)
        if frozen["panel_hashes"]!=read(HERE/"panels/sha256.json"):
            raise ValueError("Input books changed")
        checks=frozen["controllers"]
        chosen={}
        for seed in SEEDS:
            path=initial/"private"/f"controller.{seed}.pt"
            rec=checks[str(seed)]
            if sha(path)!=rec["checkpoint_sha256"]:
                raise ValueError("Wrong private file")
            restored=Controller()
            restored.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            if restored.digest()!=rec["sha256"]:
                raise ValueError("Gain checkpoint mismatch")
            chosen[seed]=restored.eval().requires_grad_(False)
        (dest/"freeze.json").write_bytes(frozen_path.read_bytes())
        tick("frozen")
        roots={s:Memory(rt,readers[s],train["markers"]) for s in SEEDS}
        resources={}
        decisions={}
        for cohort,source in (("historical",V26),("fresh",HERE)):
            place=dest/cohort
            place.mkdir()
            with ExitStack() as stack:
                def port(name):
                    return stack.enter_context((place/(name+".jsonl")).open("x",encoding="utf8",newline="\n"))
                out=stack.enter_context(gzip.open(place/"predictions.jsonl.gz","xt",encoding="utf8",newline="\n",compresslevel=1))
                rolelog,lang,tx=map(port,("roles","language","transactions"))
                if cohort=="fresh":
                    problems=port("rejections")
                def write(f,items):
                    for item in items:
                        emit(f,**item)
                    f.flush()
                for split in ("A","B"):
                    book=panel(split,source)
                    plans=list(cases(book))
                    scratch=Scratch(rt)
                    for seed in SEEDS:
                        k=f"{cohort}/{split}/{seed}"
                        root,net=roots[seed],chosen[seed]
                        prior=Interface(rt,readers[seed],selectors[seed],"shared")
                        write(rolelog,roles(book,plans,seed,root.markers))
                        rows,controls,donors,costs=matched(rt,root,net,prior,book,plans,scratch,
                                                         lambda s:tick(k+"/"+s))
                        write(out,rows)
                        write(tx,controls)
                        write(lang,language(rt,root,net,book,donors,scratch))
                        if cohort=="fresh":
                            write(problems,rejections(rt,root,net,book,donors,scratch))
                        resources[k]=dict(costs=costs,cache=scratch.report())
                        if root.bank.n or net.digest()!=checks[str(seed)]["sha256"]:
                            raise RuntimeError("Unexpected stream or controller mutation")
                        tick(k+"/complete")
            decisions[cohort]=audit(place,source/"panels")
            save(place/"decision.json",decisions[cohort])
            tick(cohort+"/audited")
        save(dest/"costs.json",resources)
        rejection=stress(dest/"fresh",HERE/"panels")
        save(dest/"rejections.json",rejection)
        passed=all(v["pass"] for v in decisions.values()) and rejection["pass"]
        summary=dict(stage1=passed,stage2="blocked",stage3="blocked",release="HOLD",
                     freeze_sha256=sha(dest/"freeze.json"))
        save(dest/"stage1.json",summary)
        if passed:
            from generalize30 import evaluate, decide, schedule
            from independent30 import language_summary
            prose={}
            natural=[]
            with (dest/"natural.jsonl").open("x",encoding="utf8",newline="\n") as log, (dest/"natural_language.jsonl").open("x",encoding="utf8",newline="\n") as langlog:
                for split in ("naturalA","naturalB"):
                    book=panel(split)
                    scratch=Scratch(rt)
                    for seed in SEEDS:
                        new=evaluate(roots[seed],chosen[seed],book,scratch)
                        write(log,new)
                        natural.extend(new)
                        positive={(r["group"],r["a"]):r for r in new if r["task"]=="latest" and
                                  r["delay"]==0 and r["variant"]==0}
                        carriers={}
                        for (j,a0,delay,variant,task),hist,_,_ in schedule(book):
                            if (delay,variant,task)!=(0,0,"latest"):
                                continue
                            m=roots[seed].empty()
                            for x in hist:
                                m.store(x["ids"])
                            carriers[j,a0]=m,positive[j,a0]
                        tests=list(language(rt,roots[seed],chosen[seed],book,carriers,scratch))
                        write(langlog,tests)
                        prose[f"{split}/{seed}"]=language_summary(book,tests,positive)
                        tick(f"{split}/{seed}/complete")
            general=decide(natural)
            general["language"]=prose
            general["pass"] &= all(v["pass"] and v["forced_pass"] for v in prose.values())
            save(dest/"natural.json",general)
            summary["stage2"]=general["pass"]
            if general["pass"]:
                summary["stage3"]="eligible"
        save(dest/"summary.json",summary)
        tick("decision")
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
