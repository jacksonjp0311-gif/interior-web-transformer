"""Matched training of shared native read controllers on train and development streams only."""
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

from reader23 import DIRECTIONS, Reader, Reader22, V22, state_digest
from fit22 import (MONITOR, VALIDATION, SEEDS, WEIGHTS, VerifiedTrainingCache, VerifiedCache,
                   assess, check_books, emit, frozen_views, hashfile, language, make_batch,
                   native_scores, objective, paired, scenario, stable, warm_cache, write_json)
from oracle22 import build_group
from qualification21 import FeatureCache

CHECKS = (0, 160, 320, 480, 640)
MIN_UPDATES = 320
FIT_LIMIT = 14400
ORACLE_LIMIT = 3600
FINAL_RESERVE = 2400
ARMS = tuple(f"w{k}_{kind}" for k in DIRECTIONS for kind in ("plain", "region"))


def region_penalty(raw, region):
    """Worst normalized cut violation at the controller's actually capped coefficient.

    Archived coefficients only certify existence. Every prediction in the same registered
    outer approximation to the full feasible set receives zero extra margin loss.
    """
    def tensor(name):
        return torch.as_tensor(region[name], device=raw.device, dtype=raw.dtype)
    length = (tensor("displacement_factor") @ raw).norm()
    c = raw * (region["radius"] / length.clamp_min(1e-20)).clamp(max=1.)
    denom = (tensor("residual_factor") @ torch.cat((c.new_ones(1), c))).norm().clamp_min(1e-12)
    margins = (tensor("intercepts") + tensor("slopes") @ c) / denom
    weakest = margins.min()
    trust = 1. + tensor("trust") @ c
    violation = F.relu(region["kappa"] - weakest) + F.relu(region["trust_min"] - trust)
    return violation, c, weakest, trust


@torch.no_grad()
def prepare_regions(rt, train, models, targets, deadline):
    cache = FeatureCache(rt)
    records = {(s,k): [] for s in SEEDS for k in DIRECTIONS}
    checks = []
    groups = {g["group"]: g for g in train["groups"]}
    if any(s not in SEEDS or k not in DIRECTIONS or gid not in groups or
           a not in (0,1) or q not in (0,1) for s,gid,a,q,k in targets):
        raise ValueError("Teacher row outside training book or registered design")
    for s,gid in sorted({(s,g) for s,g,a,q,k in targets}):
        if time.monotonic() >= deadline:
            raise TimeoutError("Fixed region preparation exceeded the training budget")
        g = groups[gid]
        m = models[f"w32_plain.{s}"]
        h,r,z0,B,_,_ = build_group(rt, m, g, cache)
        keys = cache(g["questions"][:2]).key.repeat(2,1)
        for a in (0,1):
            for q in (0,1):
                i = 2*a+q
                y = g["facts"][str(a)][q][-1]
                for k in DIRECTIONS:
                    region = targets.get((s,gid,a,q,k))
                    if region is None:
                        continue
                    if (region.get("split","train") != "train" or region.get("target",y) != y or
                        region["kappa"] != 1. or region["box"] != 8 or region["radius"] != 4 or
                        region["trust_min"] != .05 or y in region["rival_ids"] or not region["rival_ids"]):
                        raise ValueError("Incompatible training feasible region")
                    c = torch.tensor(region["coeff"], dtype=h.dtype)
                    penalty,effective,margin,trust = region_penalty(c,region)
                    z = h[i] + B[i,:,:k] @ c
                    native,rival,_ = native_scores(rt.head(z[None]),torch.tensor([y]))
                    dose = float((z-h[i]).norm()/h[i].norm())
                    accepted = bool(torch.isfinite(penalty) and penalty<=.001 and native.item()>=.999
                                    and c.abs().max()<=8.00001 and dose<=4.00001
                                    and torch.allclose(effective,c,rtol=1e-5,atol=1e-5))
                    checks.append(dict(seed=s,group=gid,assignment=a,query=q,width=k,target=y,accepted=accepted,
                                       witness_native_margin=float(native),cut_margin=float(margin),
                                       trust=float(trust),relative_dose=dose,rival=int(rival)))
                    if accepted:
                        records[s,k].append(((gid,a,q),r[i],keys[i],h[i],region))
    return records,checks


def auxiliary(model, rows, step):
    if not rows:
        return None, []
    n = min(4,len(rows))
    chosen = [rows[((step-1)*n+i)%len(rows)] for i in range(n)]
    r,key,h = (torch.stack([row[j] for row in chosen]) for j in (1,2,3))
    coefficients = model.predict_coefficients(r,key,h)
    losses, audit = [], []
    for raw,(identifier,_,_,_,region) in zip(coefficients,chosen,strict=True):
        term,c,margin,trust = region_penalty(raw,region)
        losses.append(term)
        audit.append(dict(case=list(identifier),coeff=c.detach().tolist(),
                          weakest_cut_margin=float(margin.detach()),trust=float(trust.detach())))
    return torch.stack(losses).mean(), audit


def train_pair(rt, models, optimizers, b, views, teachers, seed, step, width):
    """Pool the two matched heads. Both arms perform the same auxiliary differentiable work."""
    names = [f"w{width}_{kind}.{seed}" for kind in ("plain","region")]
    rows, flat, residuals, supervision, sizes = [], [], [], [], []
    for name in names:
        model = models[name]
        model.train()
        model.frozen.eval()
        optimizers[name].zero_grad(set_to_none=True)
        own = model.query_from_read(*views["own"])
        lang = model.query_from_read(*views["lang"])
        with torch.no_grad():
            _,key,h,_ = views["own"]
            if not torch.equal(model.query_from_read(torch.zeros_like(h),key,h,h),h):
                raise ValueError("Zero bank changed the reset residual")
            immediate = model.query_from_read(*views["immediate"]) if views["immediate"] is not None else None
        zs = [own,lang] + ([immediate] if immediate is not None else [])
        flat.extend(zs)
        residuals.append(zs)
        sizes.append(sum(map(len,zs)))
        supervision.append(auxiliary(model,teachers,step))
    outputs = rt.head(torch.cat(flat)).float().split(sizes)
    losses = []
    for idx,name in enumerate(names):
        loss,terms,obs = objective(b,residuals[idx],outputs[idx],views,"C",None)
        aux,cases = supervision[idx]
        if aux is not None:
            active = idx * aux
            loss = loss + WEIGHTS["distillation"]*active
            terms["distillation"] = float(active.detach())
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite matched training loss")
        losses.append(loss)
        rows.append(dict(model=name,seed=seed,step=step,facts=b["count"],delay=b["delay"],
                         interference=b["noise"],observations=obs,terms=terms,loss=float(loss.detach()),
                         auxiliary=cases,state_bytes=models[name].bytes_per_stream))
    torch.stack(losses).sum().backward()
    for name,row in zip(names,rows,strict=True):
        model = models[name]
        if any(p.grad is not None for p in model.frozen.parameters()):
            raise ValueError("Gradient reached the historical frozen substrate")
        trainable = [p for p in model.parameters() if p.requires_grad]
        row["grad_before_clip"] = float(torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True))
        optimizers[name].step()
    return rows


def rank_candidates(cells, languages, counts):
    ranking = []
    for arm in ARMS:
        width,kind = arm.split("_")
        eligible = kind == "plain" or all(counts[f"{s}.{width[1:]}"]>0 for s in SEEDS)
        language_ok = all(languages[f"{arm}.{s}"]["pass"] for s in SEEDS)
        scores,joint,nll = [],[],[]
        passed = True
        for s in SEEDS:
            name = f"{arm}.{s}"
            for n,delay,noise in VALIDATION:
                cell = cells[scenario(n,delay,noise)][name]
                p = cell["own_full"]["mean"]
                scores.append(p)
                nll.append(cell["own_nll"]["mean"])
                passed &= p >= (.65 if delay else .80)
                passed &= all(cell["gains"][k+"_full"]["ci95"][0]>0 for k in ("swapped","zero"))
                if n == 2:
                    joint.append(cell["joint"]["mean"])
                    passed &= joint[-1]>=.8 and cell["D"]["ci95"][0]>0
                if delay:
                    base = cells[scenario(n,0,"immediate")][name]
                    if base["groups"] != cell["groups"]:
                        raise ValueError("Unpaired development retention")
                    change = paired([x-.8*y for x,y in zip(cell["group_full"],base["group_full"],strict=True)])
                    passed &= change["ci95"][0]>=-1e-12
        ranking.append(dict(arm=arm,eligible=eligible,language_pass=language_ok,dev_performance_pass=bool(passed),
                            minimum_joint=min(joint),minimum_cell_accuracy=min(scores),
                            mean_cell_accuracy=sum(scores)/len(scores),mean_cell_nll=sum(nll)/len(nll)))
    return sorted(ranking,key=lambda r:(not r["eligible"],not r["language_pass"],not r["dev_performance_pass"],
                                        -r["minimum_joint"],-r["minimum_cell_accuracy"],-r["mean_cell_accuracy"],
                                        r["mean_cell_nll"],ARMS.index(r["arm"])))


def fit(runtime, train, dev, old_checkpoints, dest, deadline):
    """Return sealed qualification paths only after a full common training tier and development selection."""
    from oracle23 import run_oracles
    check_books(train,dev)
    if len(train["groups"])!=40 or len(dev["groups"])!=24:
        raise ValueError("Expected 40 training, 12 monitoring and 12 separate selection groups")
    dest = Path(dest)
    start = time.monotonic()
    deadline = min(deadline,start+FIT_LIMIT)
    reserve = deadline-FINAL_RESERVE
    source,models,optimizers,digests,hashes = {},{},{},{},{}
    pins = json.loads((V22/"results/freeze.json").read_bytes())["checkpoints"]
    for s in SEEDS:
        path = Path(old_checkpoints[s])
        hashes[str(s)] = hashfile(path)
        if hashes[str(s)] != pins[str(s)]["sha256"]:
            raise ValueError("v2.2 source hash mismatch")
        old = Reader22.load(path).eval().requires_grad_(False)
        if old.arm!="D" or old.seed!=s or old.bytes_per_stream!=523280:
            raise ValueError("Unexpected historical writer or reader")
        source[f"D.{s}"] = old
        digests[str(s)] = state_digest(old.frozen)
        for k in DIRECTIONS:
            for kind in ("plain","region"):
                name = f"w{k}_{kind}.{s}"
                model = Reader.from_v22(old,k)
                if state_digest(model.frozen)!=digests[str(s)]:
                    raise ValueError("Warm start changed frozen tensors")
                models[name] = model
                optimizers[name] = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                                     lr=.0015,weight_decay=.0001)
    monitor = {**dev,"groups":dev["groups"][:12]}
    select = {**dev,"groups":dev["groups"][12:]}
    cache = VerifiedTrainingCache(runtime)
    development = VerifiedCache(runtime)
    attempted = dict.fromkeys(models,0)
    status = dict(status="BLOCKED",ready_for_seal=False,checkpoints={},opposite_checkpoints={},
                  source_checkpoints_sha256=hashes)
    history,saved = [],{}
    common,stop = 0,None
    with ExitStack() as stack:
        def gz(name):
            return stack.enter_context(gzip.open(dest/name,"xt",encoding="utf8",newline="\n",compresslevel=1))
        trainlog = gz("training.jsonl.gz")
        devlog = gz("development.jsonl.gz")
        milestones = stack.enter_context((dest/"milestones.jsonl").open("x",encoding="utf8",newline="\n"))
        def dump(row):
            if row["type"]=="trial" and not row["zero_matches_disabled_residual"]:
                raise ValueError("Incorrect zero-bank development residual")
            emit(devlog,row)
        try:
            targets = run_oracles(runtime,source,train,dev,dest,min(reserve,time.monotonic()+ORACLE_LIMIT))
            warm_cache(cache,train,reserve)
            teachers,checks = prepare_regions(runtime,train,models,targets,reserve)
            counts = {f"{s}.{k}":len(data) for (s,k),data in teachers.items()}
            write_json(dest/"optimizer_protocol.json",dict(weights=WEIGHTS,teacher_counts=counts,
                       cached_teacher_checks=checks,parameters={n:m.parameter_counts() for n,m in models.items()},
                       milestones=CHECKS,monitor_groups=[g["group"] for g in monitor["groups"]],
                       selection_groups=[g["group"] for g in select["groups"]],frozen_source_digests=digests,
                       train_cache_checked=cache.checked,teacher_limit_seconds=ORACLE_LIMIT,
                       final_reserve_seconds=FINAL_RESERVE))
            for step in range(CHECKS[-1]+1):
                if time.monotonic()>=reserve:
                    stop="validation_reserve"
                    break
                if step:
                    for s in SEEDS:
                        b = make_batch(cache,train,s,step)
                        views = frozen_views(source[f"D.{s}"],b)
                        for k in DIRECTIONS:
                            if time.monotonic()>=reserve:
                                stop="validation_reserve"
                                break
                            t = time.monotonic()
                            rows = train_pair(runtime,models,optimizers,b,views,teachers[s,k],s,step,k)
                            for row in rows:
                                attempted[row["model"]]=step
                            emit(trainlog,dict(step=step,seed=s,width=k,shared_seconds=time.monotonic()-t,models=rows))
                        if stop:
                            break
                    trainlog.flush()
                    if stop:
                        break
                if step not in CHECKS:
                    continue
                if step:
                    saved = {}
                    for name,model in models.items():
                        path=dest/f"{name}.step{step}.pt"
                        model.save(path)
                        saved[name]=dict(file=path.name,sha256=hashfile(path))
                    common=step
                emit(milestones,dict(step=step,checkpoint=saved,seconds=time.monotonic()-start))
                milestones.flush()
                monitored = {**models,**source} if not step else models
                try:
                    cells=assess(runtime,monitored,monitor,development,dump,f"monitor-step{step}",MONITOR,reserve)
                except TimeoutError:
                    stop="validation_reserve"
                    break
                active={key:{n:cell[n] for n in models} for key,cell in cells.items()}
                history.append(active)
                emit(milestones,dict(step=step,monitor=active))
                milestones.flush()
                devlog.flush()
                if step>=MIN_UPDATES and stable(history):
                    stop="two_stable_intervals"
                    break
                if step==CHECKS[-1]:
                    stop="640_step_ceiling"
            if common < MIN_UPDATES:
                raise TimeoutError("Matched minimum of 320 updates not reached. Qualification remains unopened.")
            if any(t!=common for t in attempted.values()):
                models={n:Reader.load(dest/c["file"],source[f"D.{n.split('.')[-1]}"]) for n,c in saved.items()}
            tag=f"selection-step{common}"
            validation=assess(runtime,models,select,development,dump,tag,VALIDATION,deadline)
            lang=language(runtime,models,select,dump,cache=development,deadline=deadline,tag=tag)
            ranking=rank_candidates(validation,lang,counts)
            write_json(dest/"validation.json",dict(step=common,models=validation,language=lang,ranking=ranking))
            best=ranking[0]
            arm=best["arm"]
            width,kind=arm.split("_")
            opposite=width+("_plain" if kind=="region" else "_region")
            for n,m in models.items():
                if state_digest(m.frozen)!=digests[str(m.seed)]:
                    raise ValueError("Historical frozen substrate changed")
            for key,chosen,label in (("checkpoints",arm,"winner"),("opposite_checkpoints",opposite,"opposite")):
                for s in SEEDS:
                    rec=saved[f"{chosen}.{s}"]
                    path=dest/f"{label}.{s}.pt"
                    os.link(dest/rec["file"],path)
                    if hashfile(path)!=rec["sha256"]:
                        raise ValueError("Frozen checkpoint hash mismatch")
                    status[key][str(s)]=dict(file=path.name,sha256=rec["sha256"])
            write_json(dest/"integrity.json",dict(source_hashes=hashes,
                       source_digests_after={n:state_digest(m.frozen) for n,m in models.items()},
                       train_cache_checked=cache.checked,development_cache_calls_verified=development.batches))
            status.update(status="SELECTED",ready_for_seal=True,selected_arm=arm,opposite_arm=opposite,
                          selected_reader=arm,selected_writer="ridge62",selected_readout=arm,
                          writer="ridge62",readout=arm,selected_width=int(width[1:]),selected_distill=kind=="region",
                          teacher_counts=counts,seeds=list(SEEDS),validation_groups=[g["group"] for g in select["groups"]],
                          development_gates_met=best["dev_performance_pass"] and best["language_pass"])
        except TimeoutError as e:
            status["reason"]=str(e)
    status.update(common_step=common,attempted_updates=attempted,stopping_rule=stop,
                  minimum_training_met=common>=MIN_UPDATES,monitor_checkpoints_completed=len(history),
                  seconds=time.monotonic()-start)
    write_json(dest/"selection.json",status)
    return status
