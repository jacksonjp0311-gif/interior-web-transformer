"""Gate-dependent exploratory tasks and separate, one-stream uncached timing."""
import json
import sys
from pathlib import Path
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"associative-v2"))
from deploy20 import _run_one
from memory20 import Memory as Previous
from memory21 import Memory, StreamMemory

def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write("\n")

@torch.no_grad()
def extension(runtime,models,books,dest):
    results=[]
    with (dest/"extended_predictions.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for split,book in books.items():
            for seed,model in models.items():
                for g in book["groups"][:8]:
                    for task,spec in g["extension"].items():
                        states=[StreamMemory(runtime,model) for _ in range(2)]
                        for a,st in enumerate(states): st.store(spec["facts"][str(a)])
                        for a in (0,1):
                            for label,st in (("correct",states[a]),("swapped",states[1-a]),("zero",StreamMemory(runtime,model))):
                                q=list(spec["query"]); prediction=[]
                                # Free-running greedy continuation. No target token is supplied to the next step.
                                for _ in range(2 if task=="two_token" else 1):
                                    token=int(st.recall(q).argmax())
                                    prediction.append(token);q.append(token)
                                target=spec["targets"][a]
                                row={"split":split,"seed":seed,"group":g["group"],"assignment":a,"task":task,
                                     "bank":label,"generated":prediction,"target":target,"exact":prediction==target}
                                f.write(json.dumps(row)+"\n");f.flush()
                                results.append(row)
    return {"status":"complete","trials":len(results),"hits":{
        f"{split}/{seed}/{task}/{bank}":sum(r["exact"] for r in results if (r["split"],r["seed"],r["task"],r["bank"])==(split,seed,task,bank))
        for split in books for seed in models for task in ("position","two_token") for bank in ("correct","swapped","zero")}}

@torch.no_grad()
def live_times(runtime,model,old,books,dest,deadline):
    init=Previous(old.width,old.kind,old.seed,key_dim=old.key_dim,rank=old.rank).eval()
    methods={"selected":model,"v20_trained":old,"v20_initialized":init,"intact":None,"replay":None}
    rows=[]
    try:
        for split,book in books.items():
            g=book["groups"][0]
            for n in (1,2):
                order=[q for q in g["order"] if q<n]
                k=order[0];history=[g["facts"]["0"][q] for q in order]
                for label in (list(methods) if n==1 else list(reversed(methods))):
                    if time.monotonic()>=deadline: raise TimeoutError
                    obj=methods[label]
                    scores,timing=_run_one(runtime,obj if obj is not None else model,
                        "associative" if obj is not None else label,history,g["questions"][k],model.bytes_per_stream)
                    rows.append({"split":split,"seed":model.seed,"facts":n,"group":0,"assignment":0,"query":k,
                                 "method":label,"unrestricted_winner":int(scores.argmax()),"target":g["values"][k],**timing})
    except TimeoutError:
        return {"status":"time_limit","rows":rows}
    return {"status":"complete","rows":rows}

def run_secondary(runtime,books,checkpoints,old_checkpoints,dest,summary,deadline):
    models={s:Memory.load(p) for s,p in checkpoints.items()}
    decision=summary.get("status",summary.get("decision"))
    if decision in ("FULL","PASS"):
        try:
            extra=extension(runtime,models,books,dest)
        except TimeoutError:
            extra={"status":"time_limit","reason":"registered_stage_budget"}
    else:
        extra={"status":"blocked","reason":"primary_gates_failed_or_unmeasured","primary_status":decision,"trials":0}
    write(dest/"extension.json",extra)
    write(dest/"live_costs.json",live_times(runtime,models[201],Previous.load(old_checkpoints[201]),books,dest,deadline))
