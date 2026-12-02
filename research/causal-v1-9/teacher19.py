"""Bounded native-head geometry, teacher competence and conditional causal interventions."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "observability-v1-8"
LAYERS = (7, 14, 21, 28, 34, 40)
sys.path.insert(0, str(LEGACY))


def write(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(obj, fp, indent=2, allow_nan=False)
        fp.write("\n")


def raw(path, obj):
    with path.open("a", encoding="utf8", newline="\n") as fp:
        fp.write(json.dumps(obj, allow_nan=False) + "\n")


def score(logits, y, foil, candidates):
    ids = torch.as_tensor(candidates, dtype=torch.long)
    cols = logits[ids].tolist()
    idx = int(torch.argmax(logits))
    return {"y": y, "foil": foil, "winner": idx, "winner32":candidates[cols.index(max(cols))],
            "candidates": candidates, "scores": cols, "log_partition":float(torch.logsumexp(logits,0)),
            "margin": float(logits[y]-logits[foil]), "unrestricted_hit":idx==y}


def group_summary(rows, book):
    expected = {g["group"] for g in book["groups"]}
    tasks = {}
    import numpy as np
    for task, size in (("single",2), ("crossed",4)):
        selected = [row for row in rows if row["task"] == task]
        grouped = defaultdict(list)
        for row in selected: grouped[row["group"]].append(row)
        assert set(grouped)==expected and all(len(v)==size for v in grouped.values())
        groups = sorted(grouped)
        values = np.array([sum(row["winner"]==row["y"] for row in grouped[g])/size for g in groups])
        indices = np.random.default_rng(190901).integers(len(groups), size=(10000,len(groups)))
        # With fixed semantics, mean true-over-foil is the four-cell crossed interaction.
        margins = np.array([sum(row["margin"] for row in grouped[g])/size for g in groups])
        entry = {"groups":len(groups), "n": len(selected), "hits":sum(r["winner"]==r["y"] for r in selected),
                 "restricted_hits":sum(r["winner32"]==r["y"] for r in selected),
                 "accuracy":float(values.mean()), "ci95":np.quantile(values[indices].mean(1),[.025,.975]).tolist(),
                 "pass":bool(values.mean()>=.8)}
        if task=="crossed":
            entry["D"] = float(margins.mean())
            entry["D_ci95"] = np.quantile(margins[indices].mean(1),[.025,.975]).tolist()
            entry["by_fact_position"] = {}
            for j in (0,1):
                subset = [row for row in selected if row["fact_position"]==j]
                entry["by_fact_position"][str(j)] = {"hits":sum(r["winner"]==r["y"] for r in subset),
                    "foil_winners":sum(r["winner"]==r["foil"] for r in subset),"n":len(subset)}
            entry["by_family"] = {f: {"hits":sum(row["winner"]==row["y"] for row in selected if row["family"]==f),
                                      "n":sum(row["family"]==f for row in selected)} for f in sorted({r["family"] for r in selected})}
        tasks[task]=entry
    return {"tasks":tasks, "status":"PASS" if all(t["pass"] for t in tasks.values()) else "HOLD"}


class Engine:
    def __init__(self, base, web, deadline):
        self.base, self.web, self.deadline = base, web, deadline
        self.count = Counter()

    def charge(self, key, ids):
        if time.monotonic() >= self.deadline: raise TimeoutError("Registered worker time reserve")
        self.count[key+"_forwards"] += 1
        self.count[key+"_token_positions"] += ids.numel()
        self.count[key+"_lanes"] += ids.size(0)

    @torch.inference_mode()
    def call(self, ids, patch=None, capture=False):
        return self._evaluate(ids, patch or {}, capture, False, None)[:2]

    @torch.inference_mode()
    def packet(self, ids, bank=None):
        return self._evaluate(ids, {}, False, True, bank)

    def _evaluate(self, ids, patch, capture, packet, bank):
        from qwen_gguf import rms
        states = {}
        allowed = {f"L{i}.post_mlp" for i in LAYERS}
        assert set(patch)<=allowed and ids.dtype==torch.long and ids.ndim==2
        self.charge("packet" if packet else "native",ids)
        def hook(index):
            def apply(module, args, hidden):
                tag=f"L{index}.post_mlp"
                if tag in patch:
                    spec = patch[tag]
                    hidden = hidden.clone()
                    hidden[:,spec["positions"],:] = spec["values"].to(hidden)
                if capture: states[index]=hidden.detach().clone()
                if index==40:
                    last=hidden[:, -1:]
                    states["z"]=rms(last,self.base.output_norm,self.base.config.eps)[:,0].detach().clone()
                    return last
                return hidden
            return apply
        with ExitStack() as stack:
            for layer in LAYERS:
                if capture or layer==40 or f"L{layer}.post_mlp" in patch:
                    h=self.base.model.layers[layer-1].register_forward_hook(hook(layer))
                    stack.callback(h.remove)
            if packet:
                prior = self.web.packet_state
                try:
                    self.web.packet_state=bank
                    logits=self.web(ids)[:,0]
                    committed=self.web.packet_state.detach().clone()
                finally: self.web.packet_state=prior
            else:
                logits=self.base(ids).logits[:,0]
                committed=None
        assert torch.isfinite(logits).all()
        return logits,states,committed


def make_cases(book):
    for g in book["groups"]:
        for a in (0,1):
            for task, indices in (("single",(0,)),("crossed",(0,1))):
                for q in indices:
                    yield {"group":g["group"], "family":g["family"], "assignment":a, "q":q, "task":task,
                           "fact_position":0 if task=="single" else g["order"].index(q), "y":g["values"][a^q],
                           "foil":g["values"][1^(a^q)], "candidates":g["candidates"],
                           "ids":g["storage"][str(a)][task]+g["questions"][q]}


def competence(engine,book,dest):
    by_length = defaultdict(list)
    for case in make_cases(book): by_length[len(case["ids"])].append(case)
    rows=[]
    for length,items in sorted(by_length.items()):
        width=min(8,max(1,192//length))
        for i in range(0,len(items),width):
            batch=items[i:i+width]
            logits,_=engine.call(torch.tensor([row["ids"] for row in batch]))
            for c,z in zip(batch,logits,strict=True):
                row={k:v for k,v in c.items() if k!="ids"} | score(z,c["y"],c["foil"],c["candidates"])
                raw(dest/"teacher_predictions_intact.jsonl",row)
                rows.append(row)
    result=group_summary(rows,book)
    write(dest/"competence.json",result)
    return result


def geometry(engine,book,dest):
    from oracle19 import GGUFHead,qualify_batch
    z={k:[] for k in ("reset","intact","packet")}
    logs={k:[] for k in z}
    targets,foils,refs=[],[],[]
    for g in book["groups"][:2]:
        q=g["questions"][0]
        for a in (0,1):
            h=g["storage"][str(a)]["single"]
            y,foil=g["values"][a],g["values"][1-a]
            targets.append(y);foils.append(foil);refs.append([g["group"],a])
            for name,ids in (("reset",q),("intact",h+q)):
                logits,st=engine.call(torch.tensor([ids]))
                z[name].append(st["z"][0]);logs[name].append(logits[0])
                raw(dest/"oracle_observations.jsonl",dict(group=g["group"],assignment=a,arm=name,
                    **score(logits[0],y,foil,g["candidates"])))
            _,_,bank=engine.packet(torch.tensor([h]))
            logits,st,_=engine.packet(torch.tensor([q]),bank)
            z["packet"].append(st["z"][0]);logs["packet"].append(logits[0])
            raw(dest/"oracle_observations.jsonl",dict(group=g["group"],assignment=a,arm="packet",
                **score(logits[0],y,foil,g["candidates"])))
    if time.monotonic()>=engine.deadline:raise TimeoutError("Oracle time reserve")
    head=GGUFHead(engine.base)
    receipts=qualify_batch(head,torch.stack(z["reset"]),targets,intact_z=torch.stack(z["intact"]),
        packet_z=torch.stack(z["packet"]),foils=foils,observed_logits={k:torch.stack(v) for k,v in logs.items()},
        allow=lambda:time.monotonic()<engine.deadline)
    for ref,item in zip(refs,receipts,strict=True):
        item["group"],item["assignment"]=ref
    write(dest/"oracle.json",receipts)
    return all(item["status"]=="CERTIFIED" for item in receipts)


def main():
    import campaign
    parser=argparse.ArgumentParser()
    for key in ("surgery-dir","model","ggml-lib","adapter","panels","dest"): parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--stage",choices=["diagnostic"],required=True)
    args=parser.parse_args()
    started=time.monotonic()
    deadline=started+float(os.environ["V19_SOFT_SECONDS"])
    source=args.panels/"dev.json"
    hashes=json.loads((args.panels/"sha256.json").read_bytes())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==hashes["dev.json"]
    book=json.loads(source.read_bytes())
    assert book["split"]=="dev" and len(book["groups"])==12
    base,web=campaign.load_runtime(args)
    torch.set_num_threads(8)
    assert not any(p.requires_grad for p in web.parameters())
    engine=Engine(base,web,deadline)
    try:
        print("Starting four fixed post-normalization oracle cases",flush=True)
        if not geometry(engine,book,args.dest):
            decision={"status":"HOLD","first":"oracle_certificate","bridge":"BLOCKED","seal":"BLOCKED"}
        else:
            print("Head certificates complete. Starting ordinary intact competence.",flush=True)
            teacher=competence(engine,book,args.dest)
            if teacher["status"]!="PASS":
                decision={"status":"HOLD","first":"intact_teacher_competence",
                    "failed":[k for k,v in teacher["tasks"].items() if not v["pass"]],
                    "interventions":"BLOCKED","bridge":"BLOCKED","seal":"BLOCKED"}
            else:
                print("Teacher competence passed. Starting splice interventions.",flush=True)
                from patches19 import run_sweep
                result=run_sweep(engine,book,args.dest)
                decision={"status":"INTERFACE_QUALIFIED" if result["status"]=="PASS" else "HOLD",
                          "first":None if result["status"]=="PASS" else "causal_interface",
                          "selected":result.get("selected")}
    except TimeoutError as e:
        decision={"status":"BLOCKED","first":"registered_time_budget"}
    finally:
        write(args.dest/"work.json",dict(counts=dict(engine.count),model_sha256=campaign.MODEL_SHA256,
             adapter_sha256=campaign.ADAPTER_SHA, trainable_base_parameters=sum(p.numel() for p in web.parameters() if p.requires_grad),
             seconds=time.monotonic()-started,dev_sha256=hashes["dev.json"]))
    write(args.dest/"decision.json",decision)
    print(json.dumps(decision),flush=True)


if __name__=="__main__":main()
