"""Separate frozen development and sealed workers. One new persistent object per lane is the packet bank."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
import torch

HERE=Path(__file__).resolve().parent
V16=HERE.parent/"native_v1_6"
sys.path.append(str(V16))

def inherited():
    spec=importlib.util.spec_from_file_location("historical_read_controls",HERE.parent/"read_v1_5"/"run.py")
    prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
    return prior

def language():
    return json.loads((HERE.parent/"qualification_v1_2"/"panels.json").read_bytes())["language"]

@torch.inference_mode()
def run(args):
    import panels17
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    prior=inherited();stage=args.stage;dest=args.dest;start=time.monotonic()
    base,web,_=prior.v1.load_frozen(args)
    before=prior.frozen_receipt(web)
    if before["grad_enabled"] or before["training_modules"] or before["trainable_parameter_tensors"]:raise ValueError("Frozen invariant")
    print(json.dumps(dict(stage="model_load_verified",seconds=time.monotonic()-start)),flush=True)
    volume=dict(forwards=0,prompt_token_positions=0,sequences=0)
    def count(_module,pos,kwargs):
        ids=kwargs.get("input_ids")
        if ids is None and pos:ids=pos[0]
        if torch.is_tensor(ids):
            volume["forwards"]+=1;volume["prompt_token_positions"]+=ids.numel();volume["sequences"]+=len(ids)
    counter=base.register_forward_pre_hook(count,with_kwargs=True)
    measured=time.monotonic()
    statuses={}
    def task(name,fn,*parameters):
        tick=time.monotonic()
        try:
            value=fn(*parameters);statuses[name]="complete";return value
        except Exception as e:
            statuses[name]=type(e).__name__;traceback.print_exc()
        finally:
            web.reset_state()
            print(json.dumps(dict(stage=name,status=statuses[name],seconds=time.monotonic()-tick)),flush=True)
    if stage=="development":
        import bridge17
        task("curriculum",bridge17.train_select,base,web,panels17.load("train"),panels17.load("dev"),language()[:4],dest)
    elif stage=="audit":
        import audit17
        task("frozen_binding_audit",audit17.run,base,web,panels17.load("train"),[panels17.load(x) for x in ("A","B")],dest)
    else:
        import bridge17,native17,edits17
        if not args.selection or not args.selection_sha256 or sha256(args.selection.read_bytes()).hexdigest()!=args.selection_sha256:
            raise ValueError("Mismatch with prequalification selection commitment")
        configs=bridge17.load_all(args.selection,web);rec=json.loads(args.selection.read_bytes())
        print(json.dumps(dict(stage="frozen_selection_loaded",sha256=args.selection_sha256)),flush=True)
        task("licensed_native",native17.run,base,web,[panels17.load(x) for x in ("A","B")],configs,rec,language()[8:16],dest)
        task("matched_writer_edits",edits17.run,web,configs,rec["selected"],panels17.load("dev"),dest)
    counter.remove()
    volume["task_seconds"]=time.monotonic()-measured
    volume["prompt_positions_per_task_second"]=volume["prompt_token_positions"]/max(volume["task_seconds"],1e-9)
    after=prior.frozen_receipt(web)
    complete=bool(statuses) and all(v=="complete" for v in statuses.values()) and before==after
    receipt=dict(stage=stage,complete=complete,seconds=time.monotonic()-start,tasks=statuses,
                 frozen_before=before,frozen_after=after,selection_sha256=args.selection_sha256,work=volume)
    with (dest/"execution.json").open("x",encoding="utf8",newline="\n") as out:json.dump(receipt,out,indent=2);out.write("\n")
    if not complete:raise RuntimeError("Worker records incomplete tasks")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=("development","native","audit"),required=True)
    for name in ("surgery-dir","adapter","decoder","ggml-lib","model","dest"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--selection",type=Path);ap.add_argument("--selection-sha256")
    run(ap.parse_args())
