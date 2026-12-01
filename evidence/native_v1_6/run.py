"""Run exactly one declared stage. Development receives no final manifest or target scores."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import time
import traceback
import torch
import panels

HERE=Path(__file__).resolve().parent
def load_prior():
    spec=importlib.util.spec_from_file_location("v15_read_study",HERE.parent/"read_v1_5"/"run.py")
    inherited=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inherited)
    return inherited

def dump(path,obj):
    with path.open("xb") as out:
        out.write(panels.encoded(obj))

def event(stage, **fields):
    print(json.dumps(dict(stage=stage,**fields),allow_nan=False),flush=True)

@torch.inference_mode()
def run(args):
    prior=load_prior()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    pins=json.loads((HERE/"manifest_sha256.json").read_bytes())
    start=time.perf_counter()
    base,web,ridge=prior.v1.load_frozen(args)
    del ridge
    before=prior.frozen_receipt(web)
    if before["grad_enabled"] or before["training_modules"] or before["trainable_parameter_tensors"]:
        raise ValueError("Frozen eval invariant failed")
    event("verified_assets",phase=args.phase,seconds=time.perf_counter()-start)
    statuses={}
    def task(name,fn,*values):
        tick=time.perf_counter()
        try:
            fn(*values)
            statuses[name]="complete"
        except Exception as exc:
            statuses[name]=type(exc).__name__
            traceback.print_exc()
        finally:
            web.reset_state()
            event("phase_task",name=name,status=statuses[name],seconds=time.perf_counter()-tick)
    if args.phase=="development":
        import phase_a
        import train_read
        import retention
        data=panels.load(HERE/"development.json",pins["development.json"])
        task("geometry",phase_a.run,base,web,args.outdir)
        task("read_development",train_read.train_select,base,web,data["train"],data["dev"],data["language_train"],args.outdir)
        task("retention_isolation",retention.run_development,base,web,data["retention_dev"],args.outdir)
    else:
        import adapter
        import qualify
        if not args.selection or not args.selection_sha256 or sha256(args.selection.read_bytes()).hexdigest()!=args.selection_sha256:
            raise ValueError("Candidate receipt must match the prequalification commitment")
        selected=adapter.load_selected(args.selection)
        event("selected_interface_loaded",selection_sha256=args.selection_sha256)
        data=panels.load(HERE/"holdout.json",pins["holdout.json"])
        rows=data["replications"]["A"]+data["replications"]["B"]
        task("closed_loop_qualification",qualify.run,base,web,selected,rows,data["language_test"],args.outdir)
    after=prior.frozen_receipt(web)
    if before!=after:
        statuses["frozen_invariant"]="failed"
    dump(args.outdir/"execution.json",dict(phase=args.phase,statuses=statuses,before=before,after=after,
         manifest_sha256=pins["development.json" if args.phase=="development" else "holdout.json"],
         selected_receipt_sha256=args.selection_sha256,elapsed_seconds=time.perf_counter()-start))
    if any(s!="complete" for s in statuses.values()): raise RuntimeError("Incomplete registered stage")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["development","qualification"],required=True)
    for key in ("surgery-dir","model","ggml-lib","adapter","decoder","outdir"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--selection-sha256")
    run(parser.parse_args())
