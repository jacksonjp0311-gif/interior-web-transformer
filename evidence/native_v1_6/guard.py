"""One bounded local worker per stage, with shared disk accounting and fresh destinations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

HERE=Path(__file__).resolve().parent
def tree_bytes(root):
    total=0
    for path in root.rglob("*"):
        try:
            if path.is_file(): total+=path.stat().st_size
        except FileNotFoundError:
            continue
    return total

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python",type=Path,required=True)
    ap.add_argument("--campaign",type=Path,required=True)
    ap.add_argument("--phase",choices=("development","qualification"),required=True)
    ap.add_argument("worker",nargs=argparse.REMAINDER)
    args=ap.parse_args()
    if not args.worker or args.worker[0]!="--": ap.error("Pass worker arguments after --")
    root=args.campaign.resolve()
    if args.phase=="development": root.mkdir(exist_ok=False)
    if args.phase=="qualification" and not (root/"development"/"resource.json").is_file():
        raise RuntimeError("Missing completed development supervisor record")
    lock=root/"running.lock"
    with lock.open("x") as out: out.write(args.phase)
    try:
        dest=root/args.phase
        dest.mkdir(exist_ok=False)
        flags=dict(OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                   OMP_DYNAMIC="FALSE",MKL_DYNAMIC="FALSE",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                   PYTHONDONTWRITEBYTECODE="1")
        proc=psutil.Process()
        avail=sorted(proc.cpu_affinity())
        cores=(avail[::2] if len(avail)>=16 else avail)[:8]
        proc.cpu_affinity(cores)
        start=time.monotonic(); peak=0; cpu={}; reason="complete"
        with (dest/"run.log").open("xb") as stream:
            worker=subprocess.Popen([str(args.python),"-B","-u",str(HERE/"run.py"),"--phase",args.phase,
                                     "--outdir",str(dest),*args.worker[1:]],stdout=stream,stderr=subprocess.STDOUT,env=os.environ|flags)
            parent=psutil.Process(worker.pid)
            try:
                while worker.poll() is None:
                    try: processes=[parent,*parent.children(recursive=True)]
                    except psutil.NoSuchProcess: processes=[]
                    for p in processes:
                        try:
                            m=p.memory_info()
                            peak=max(peak,m.rss,getattr(m,"peak_wset",0))
                            t=p.cpu_times()
                            cpu[p.pid]=max(cpu.get(p.pid,0),t.user+t.system)
                        except psutil.NoSuchProcess: pass
                    if time.monotonic()-start>=1800: reason="time_limit"
                    elif peak>=48*1024**3: reason="memory_limit"
                    elif tree_bytes(root)+65536>=1024**3: reason="output_limit"
                    if reason!="complete": break
                    time.sleep(.25)
            finally:
                if worker.poll() is None:
                    try:
                        for child in reversed(parent.children(recursive=True)): child.kill()
                    except psutil.NoSuchProcess: pass
                    worker.kill()
                worker.wait()
        if worker.returncode and reason=="complete": reason="worker_failed"
        data=dict(phase=args.phase,status=reason,exit_code=worker.returncode,wall_seconds=round(time.monotonic()-start,3),
                  sampled_cpu_seconds=round(sum(cpu.values()),3),peak_process_bytes=peak,stage_bytes=tree_bytes(dest),
                  campaign_bytes=tree_bytes(root),logical_cpus=len(cores),
                  limits=dict(seconds_per_stage=1800,process_bytes=48*1024**3,campaign_bytes=1024**3))
        (dest/"resource.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
        print(json.dumps(data),flush=True)
        return int(reason!="complete")
    finally:
        lock.unlink()
if __name__=="__main__": sys.exit(main())
