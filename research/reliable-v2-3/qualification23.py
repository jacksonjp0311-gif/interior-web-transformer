"""One frozen native comparison on two new panels, with the v2.1 measurement definitions."""
import gzip
import json
import time
from pathlib import Path

import torch
import paths23
import qualification21 as score
from memory21 import Memory
from reader22 import Reader as PreviousReader, state_digest
from reader23 import Reader
from run21 import read
from paths23 import V21
from secondary21 import extension
from deploy20 import _run_one

ROLES = ("selected", "inherited", "v22", "matched")
CONDITIONS = [(panel, n, delay, kind)
              for delay in (0,2,8,32) for panel in ("A","B")
              for kind in (("immediate",) if delay == 0 else ("unrelated","competing"))
              for n in (1,2)]

class VerifiedCache(score.FeatureCache):
    """Repeat every first fill independently with identical native batch composition."""
    def __init__(self, runtime):
        super().__init__(runtime)
        self.repeat = score.FeatureCache(runtime)
        self.batches = 0
    def __call__(self, sequences, *, storage=False):
        value = super().__call__(sequences, storage=storage)
        check = self.repeat(sequences, storage=storage)
        if any(not torch.equal(getattr(value,k),getattr(check,k)) for k in ("key","value","context")):
            raise ValueError("Native feature cache parity failed")
        self.batches += 1
        return value

def systems(selected, opposite, original):
    models, provenance = {}, {}
    refs = read(V21/"results/freeze.json")["checkpoints"]
    for seed in score.SEEDS:
        old = PreviousReader.load(original[seed])
        trained, matched = (Reader.load(items[seed], old) for items in (selected, opposite))
        if trained.directions != matched.directions or any(m.seed != seed or m.bytes_per_stream != 523280 for m in (trained, matched, old)):
            raise ValueError("Unmatched readers or invalid carried state")
        init = Reader.from_v22(old, trained.directions)
        models.update({f"selected.{seed}": trained, f"inherited.{seed}": init, f"v22.{seed}": old, f"matched.{seed}": matched})
        provenance[str(seed)] = {"directions": trained.directions, "selected_sha256": score.digest(selected[seed]),
                                 "matched_sha256": score.digest(opposite[seed]), "v22_sha256": score.digest(original[seed]),
                                 "v21_sha256": refs[str(seed)]["sha256"]}
    return {name:m.eval().requires_grad_(False) for name,m in models.items()}, provenance

def contrasts(cells):
    result = {}
    for s in score.SEEDS:
        selected = cells[f"selected.{s}"]
        result[str(s)] = {}
        for role in ROLES[1:]:
            other = cells[f"{role}.{s}"]
            if selected["groups"] != other["groups"]:
                raise ValueError("Unpaired comparison")
            result[str(s)][role] = {
                name:score.paired([x-y for x,y in zip(selected[metric],other[metric],strict=True)])
                for name,metric in (("full","group_full"),("nll","group_nll"),("full_margin","group_margin"))}
    return result

@torch.no_grad()
def live(runtime, models, books, deadline):
    rows=[]
    methods=("selected","matched","v22","intact","replay")
    for panel,book in books.items():
        group=book["groups"][0]
        for n in (1,2):
            order=[q for q in group["order"] if q<n]
            stmts=[group["facts"]["0"][i] for i in order]
            query=order[0]
            for method in methods if n==1 else reversed(methods):
                score.check_time(deadline)
                obj=models.get(f"{method}.201",models["selected.201"])
                logits,timing=_run_one(runtime,obj,"associative" if method in methods[:3] else method,
                                       stmts,group["questions"][query],523280)
                rows.append({"split":panel,"seed":201,"facts":n,"group":0,"assignment":0,"query":query,
                             "target":group["values"][query],"method":method,"winner":int(logits.argmax()),**timing})
    return rows

@torch.no_grad()
def qualify(rt,books,selected,opposite,old,dest,deadline,reset):
    models,provenance=systems(selected,opposite,old)
    caches={s:VerifiedCache(rt) for s in books}
    result={"status":"INCOMPLETE","provenance":provenance,"reset_receipt":reset,
            "panels":{s:{"cells":{},"references":{},"training_contrasts":{}} for s in books}}
    started=time.monotonic()
    cells=dest/"cells"
    cells.mkdir()
    raw=dest/"qualification.jsonl.gz"
    try:
        with gzip.open(raw,"xt",encoding="utf8",newline="\n",compresslevel=1) as stream:
            def emit(row):
                if row["type"]=="trial" and not row["zero_matches_disabled_residual"]:
                    raise ValueError("Zero-bank native residual parity failed")
                stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            for s,n,d,noise in CONDITIONS:
                k=score.cell_id(n,d,noise)
                v=score.evaluate(rt,models,books[s],emit,facts=n,delay=d,interference=noise,cache=caches[s],
                                 deadline=deadline-40,tag="sealed")
                p=result["panels"][s]
                p["cells"][k]=v
                p["training_contrasts"][k]=contrasts(v)
                score.save(cells/f"{s}_{n}_{d}_{noise}.json",v)
                stream.flush()
            for s in books:
                lang=score.language(rt,models,books[s],emit,cache=caches[s],deadline=deadline-40,tag="sealed")
                result["panels"][s]["language"]=lang
                score.save(cells/f"{s}_language.json",lang)
            for s,n,d,noise in CONDITIONS:
                k=score.cell_id(n,d,noise)
                v=score.reference(rt,books[s],n,d,noise,emit,523280,deadline-40)
                result["panels"][s]["references"][k]=v
                score.save(cells/f"{s}_ref_{n}_{d}_{noise}.json",v)
            for p in result["panels"].values():
                p["gates"]={str(seed):score.evaluate_gates(p,seed) for seed in score.SEEDS}
            result["status"]="FULL" if all(g["pass"] for p in result["panels"].values() for g in p["gates"].values()) else "HOLD"
    except TimeoutError:
        result["reason"]="resource ceiling"
    result.update(raw_sha256=score.digest(raw),wall_seconds=time.monotonic()-started,runtime_resources=rt.resources(),
                  cache_parity_batches={s:c.batches for s,c in caches.items()})
    score.save(dest/"summary.json",result)
    extra={"status":"blocked","trials":0,"primary_status":result["status"]}
    if result["status"]=="FULL":
        try:
            score.check_time(deadline)
            extra=extension(rt,{s:models[f"selected.{s}"] for s in score.SEEDS},books,dest)
        except TimeoutError:
            extra={"status":"time_limit"}
    score.save(dest/"extension.json",extra)
    try:
        timings={"status":"complete","rows":live(rt,models,books,deadline)}
    except TimeoutError:
        timings={"status":"time_limit"}
    score.save(dest/"live_costs.json",timings)
