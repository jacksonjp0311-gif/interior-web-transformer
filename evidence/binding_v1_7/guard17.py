"""Exclusive sequential supervisor with a cumulative budget and an independent audit reserve."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

HERE=Path(__file__).resolve().parent
LIMIT={"development":1500,"native":1500,"audit":1800}
TOTAL=3600
GIB=1024**3

def directory_bytes(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())

def available_seconds(stage,camp):
    elapsed=sum(json.loads(p.read_bytes())["wall_seconds"] for p in camp.glob("*/resource.json"))
    reserve=950 if stage=="native" else 0
    return min(LIMIT[stage],max(0,TOTAL-elapsed-reserve-2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--campaign",type=Path,required=True);ap.add_argument("--python",type=Path,required=True)
    ap.add_argument("--stage",choices=tuple(LIMIT),required=True);ap.add_argument("options",nargs=argparse.REMAINDER)
    a=ap.parse_args()
    if not a.options or a.options[0]!="--":ap.error("Separate model arguments using --")
    camp=a.campaign.resolve()
    if a.stage=="development":camp.mkdir(exist_ok=False)
    elif not (camp/"development/resource.json").is_file():raise ValueError("Missing closed development worker")
    if a.stage=="audit" and not (camp/"native/resource.json").is_file() and (camp/"development/selection.json").is_file():
        raise ValueError("Native worker must finish before auditing sealed contexts")
    limit=available_seconds(a.stage,camp)
    lock=camp/"running.lock"
    with lock.open("x",encoding="utf8") as f:f.write(a.stage)
    try:
        dest=camp/a.stage
        dest.mkdir(exist_ok=False)
        cap=dict(seconds=limit,aggregate_seconds=TOTAL,logical_cpus=8,bytes=48*GIB,campaign_bytes=GIB)
        this=psutil.Process()
        cores=sorted(this.cpu_affinity())
        used=(cores[::2] if len(cores)>=16 else cores)[:8]
        this.cpu_affinity(used)
        env=os.environ|dict(OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
             OMP_DYNAMIC="FALSE",MKL_DYNAMIC="FALSE",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
        start=time.monotonic();reason="complete";peak=0;cpu={}
        with (dest/"run.log").open("xb") as sink:
            job=subprocess.Popen([str(a.python),"-B","-u",str(HERE/"run17.py"),"--stage",a.stage,
                     "--dest",str(dest),*a.options[1:]],env=env,stdout=sink,stderr=subprocess.STDOUT)
            proc=psutil.Process(job.pid)
            try:
                while job.poll() is None:
                    try:procs=[proc,*proc.children(recursive=True)]
                    except psutil.NoSuchProcess:procs=[]
                    resident=0
                    for p in procs:
                        try:
                            m=p.memory_info();resident+=m.rss
                            peak=max(peak,getattr(m,"peak_wset",0))
                            t=p.cpu_times();cpu[p.pid]=max(cpu.get(p.pid,0),t.user+t.system)
                        except psutil.NoSuchProcess:pass
                    peak=max(peak,resident)
                    if time.monotonic()-start>=limit:reason="time_limit"
                    elif peak>=cap["bytes"]:reason="memory_limit"
                    elif directory_bytes(camp)+65536>=GIB:reason="disk_limit"
                    if reason!="complete":break
                    time.sleep(.25)
            finally:
                if job.poll() is None:
                    try:
                        for child in reversed(proc.children(recursive=True)):child.kill()
                    except psutil.NoSuchProcess:pass
                    job.kill()
                job.wait()
        if reason=="complete" and job.returncode:reason="worker_failed"
        receipt=dict(stage=a.stage,status=reason,exit_code=job.returncode,wall_seconds=round(time.monotonic()-start,3),
            cpu_seconds=round(sum(cpu.values()),3),peak_bytes=peak,logical_cpus=len(used),campaign_bytes=directory_bytes(camp),limits=cap)
        with (dest/"resource.json").open("x",encoding="utf8",newline="\n") as f:json.dump(receipt,f,indent=2);f.write("\n")
        print(json.dumps(receipt),flush=True)
        return int(reason!="complete")
    finally:lock.unlink()
if __name__=="__main__":sys.exit(main())
