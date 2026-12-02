"""Frozen-writer native expression training. The fitter accepts only train and dev books."""
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V21 = HERE.parent / "interference-v2-1"
if str(V21) not in sys.path:
    sys.path.append(str(V21))
from fit21 import (MONITOR, VALIDATION, TrainingCache, assess, check_books, emit, hashfile,
                   make_batch, native_scores, order, scenario, warm_cache, write_json)
from memory20 import features, write_features
from memory21 import Memory
from qualification21 import language, paired
from qualification22 import VerifiedCache
from reader22 import Reader, state_digest

ARMS = ("A", "B", "C", "D")
SEEDS = (201, 202)
CHECKS = (0, 96, 192, 288, 384)
FINAL_RESERVE = 2400
ORACLE_LIMIT = 2400
WEIGHTS = {"ce": 1., "individual": .8, "joint": 1., "donor": .4, "teacher": .15,
           "language": .5, "retention": .2, "intervention": .01, "distillation": .5}


class VerifiedTrainingCache(TrainingCache):
    """Check every new cache insertion against a second identical frozen batch."""
    def __init__(self, runtime):
        super().__init__(runtime)
        self.checked = {"write": 0, "query": 0, "teacher": 0}

    def prefetch(self, chunks, writing=False):
        directory = self.write_by_chunk if writing else self.features_by_chunk
        missing = list(dict.fromkeys(tuple(x) for x in chunks if tuple(x) not in directory))
        if not missing:
            return
        super().prefetch(missing, writing)
        with torch.no_grad():
            direct = (write_features if writing else features)(self.runtime, missing)
        for col, actual in enumerate((direct.key, direct.value, direct.context)):
            cached = torch.stack([directory[key][col] for key in missing])
            if not torch.equal(actual, cached):
                raise ValueError("Frozen encoder cache replay differs from direct computation")
        self.checked["write" if writing else "query"] += len(missing)

    def teacher(self, sequences):
        sequences = list(sequences)
        missing = list(dict.fromkeys(tuple(x) for x in sequences if tuple(x) not in self.intact_logp))
        result = super().teacher(sequences)
        if missing:
            with torch.no_grad():
                checked = self.runtime.native(missing).float().log_softmax(-1)
            if not torch.equal(checked, torch.stack([self.intact_logp[x] for x in missing])):
                raise ValueError("Intact native teacher cache replay differs")
            self.checked["teacher"] += len(missing)
        return result


def weakest_hinge(margin, facts):
    if facts == 1:
        return margin.new_zeros(())
    if facts != 2 or margin.numel() % 2:
        raise ValueError("Expected consecutive pairs of queries from the same assignment")
    return F.relu(1-margin.reshape(-1, 2).amin(dim=1)).mean()


def relative_energy(displacement, h):
    return displacement.square().sum(-1) / h.square().sum(-1).clamp_min(1e-8)


def target_rows(seed, train, targets, cache, reference):
    """Materialize temporary per-train-example oracle inputs, outside the deployed memory."""
    groups = {g["group"]: g for g in train["groups"][:8]}
    records, checks = [], []
    for (source_seed, group, assignment, query), delta in sorted(targets.items()):
        if source_seed != seed:
            continue
        if group not in groups or assignment not in (0,1) or query not in (0,1):
            raise ValueError("Oracle label outside registered train prefix")
        g = groups[group]
        with torch.no_grad():
            state = reference.initial(1)
            for i in order(g, 2):
                f = cache.get([g["facts"][str(assignment)][i]], writing=True)
                state = reference.write(state, f.key, f.value, f.context)
            f = cache.get([g["questions"][query]])
            r, z0 = reference.frozen_read(state, f.key, f.context)
            delta = delta.detach().to(dtype=torch.float32, device="cpu").reshape(1, -1)
            if delta.shape != f.context.shape or not torch.isfinite(delta).all():
                raise ValueError("Invalid oracle displacement")
            y = int(g["facts"][str(assignment)][query][-1])
            z = cache.runtime.head(f.context + delta)
            margin, rival, _ = native_scores(z, torch.tensor([y]))
            accepted = bool(margin.item() > 0 and delta.norm() <= 4*f.context.norm()+1e-5)
            checks.append({"group":group,"assignment":assignment,"query":query,"target":y,
                           "cached_margin":float(margin.item()),"rival":int(rival.item()),"accepted":accepted})
            if not accepted:
                continue
        records.append(((group, assignment, query), r, f.key, f.context, z0, delta))
    return records, checks


def supervision_batch(records, step):
    if not records:
        return None
    count = min(4, len(records))
    rows = [records[((step-1)*count+i) % len(records)] for i in range(count)]
    return ([r[0] for r in rows], *(torch.cat([r[i] for r in rows]) for i in range(1,6)))


@torch.no_grad()
def frozen_views(reference, b):
    """Both ordinary and frozen-bank paths forward the same fact and query features."""
    state = reference.initial(len(b["cases"])//b["count"])
    for i, f in enumerate(b["facts"] + b["distractors"]):
        state = reference.write(state, f.key, f.value, f.context)
        if i+1 == b["count"]:
            immediate = state
    lanes = torch.arange(len(b["cases"]))//b["count"]
    def view(s, f):
        r, z0 = reference.frozen_read(s, f.key, f.context)
        if not torch.equal(z0, reference.frozen.query(s, f.key, f.context)):
            raise ValueError("Shared frozen read differs from historical direct read")
        return r.detach(), f.key, f.context, z0.detach()
    return {"own": view(state[lanes], b["query"]), "lang": view(state[::2], b["language"]),
            "immediate": view(immediate[lanes], b["query"]) if b["delay"] else None}


def objective(b, residuals, logits, views, arm, supervision):
    n = len(b["cases"])
    lang_n = len(b["language_target"])
    own, lang = logits[:n], logits[n:n+lang_n]
    idx = torch.arange(n)
    y, f, donors = b["target"], b["foil"], b["donor"]
    margin, rival, rank = native_scores(own, y)
    pair = own[idx,y] - own[idx,f]
    other = own[donors]
    swapped_pair = other[idx,y] - other[idx,f]
    logp = own.log_softmax(-1)
    loglang = lang.log_softmax(-1)
    ix = torch.arange(lang_n)
    ly = b["language_target"]
    kl = F.kl_div(loglang, b["language_teacher"], log_target=True, reduction="batchmean")
    zero = own.new_zeros(())
    terms = {"ce": -logp[idx,y].mean(), "individual": F.relu(1-margin).mean(),
             "joint": weakest_hinge(margin, b["count"]), "donor": F.relu(1-pair+swapped_pair).mean(),
             "teacher": F.kl_div(logp, b["teacher"], log_target=True, reduction="batchmean"),
             "language": kl + F.relu(b["language_teacher"][ix,ly]-loglang[ix,ly]).mean(),
             "retention": zero, "intervention": relative_energy(residuals[0]-views["own"][2], views["own"][2]).mean(),
             "distillation": zero}
    if b["delay"]:
        immediate = logits[n+lang_n:].detach()
        terms["retention"] = F.relu(immediate[idx,y]-immediate[idx,f]-pair).mean()
    if supervision is not None and arm == "D":
        ids, predicted, target, h = supervision
        terms["distillation"] = relative_energy(predicted-target, h).mean()
    loss = sum(WEIGHTS[k]*terms[k] for k in WEIGHTS)
    with torch.no_grad():
        rows = [{"group": g["group"], "assignment": a, "query": q, "target": int(y[i]),
                 "foil": int(f[i]), "donor_index": int(donors[i]), "target_logit": float(own[i,y[i]]),
                 "foil_logit": float(own[i,f[i]]), "donor_target_logit": float(other[i,y[i]]),
                 "donor_foil_logit": float(other[i,f[i]]), "rival": int(rival[i]),
                 "rival_logit": float(own[i,rival[i]]), "rank": int(rank[i]), "winner": int(own[i].argmax()),
                 "full_margin": float(margin[i]), "native_ce": float(-logp[i,y[i]]),
                 "log_partition": float(torch.logsumexp(own[i],0))}
                for i,(g,a,q) in enumerate(b["cases"])]
    return loss, {k:float(t.detach()) for k,t in terms.items()}, rows


def train_step(runtime, models, optimizers, b, views, teachers, seed, step):
    start = time.monotonic()
    aux = supervision_batch(teachers, step)
    batches, sizes, flat = [], [], []
    for arm in ARMS[1:]:
        name = f"{arm}.{seed}"
        model = models[name]
        model.train()
        model.frozen.eval()
        optimizers[name].zero_grad(set_to_none=True)
        own = model.query_from_read(*views["own"])
        lang = model.query_from_read(*views["lang"])
        with torch.no_grad():
            h = views["own"][2]
            zero = model.query_from_read(torch.zeros_like(h), views["own"][1], h, h)
            if not torch.equal(zero,h):
                raise ValueError("Zero bank changed the reset residual")
            immediate = model.query_from_read(*views["immediate"]) if views["immediate"] is not None else None
        residuals = [own,lang] + ([immediate] if immediate is not None else [])
        distill = None
        if aux is not None:
            ids,r,key,h,z0,target = aux
            with torch.set_grad_enabled(arm == "D"):
                predicted = model.query_from_read(r,key,h,z0)-h
            distill = ids,predicted,target,h
        batches.append((name, arm, residuals, distill))
        sizes.append(sum(len(z) for z in residuals))
        flat.extend(residuals)
    native = runtime.head(torch.cat(flat)).float().split(sizes)
    losses, rows = [], []
    for z,(name,arm,residuals,distill) in zip(native,batches,strict=True):
        loss, terms, observations = objective(b,residuals,z,views,arm,distill)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite fit objective")
        losses.append(loss)
        rows.append({"model":name,"step":step,"seed":seed,"facts":b["count"],"delay":b["delay"],
                     "interference":b["noise"],"loss":float(loss.detach()),"terms":terms,
                     "state_bytes":models[name].bytes_per_stream,
                     "distillation_cases":[list(x) for x in distill[0]] if distill is not None and arm=="D" else [],
                     "observations":observations})
    torch.stack(losses).sum().backward()
    for row in rows:
        model = models[row["model"]]
        trainable = [p for p in model.parameters() if p.requires_grad]
        if any(p.grad is not None for p in model.frozen.parameters()):
            raise ValueError("Gradient reached inherited writer or readout")
        row["grad_before_clip"] = float(torch.nn.utils.clip_grad_norm_(trainable,1,error_if_nonfinite=True))
        optimizers[row["model"]].step()
    return {"step":step,"seed":seed,"shared_seconds":time.monotonic()-start,"models":rows}


def stable(history):
    if len(history)<3:
        return False
    for left,right in zip(history[-3:-1],history[-2:]):
        for key,models in left.items():
            for name,c in models.items():
                d=right[key][name]
                for metric,limit in (("own_full",.04),("own_nll",.025),("joint",.04)):
                    if c.get(metric) is not None and abs(c[metric]["mean"]-d[metric]["mean"]) > limit:
                        return False
    return True


def select(cells, languages, teacher_counts):
    rankings = []
    for arm in ARMS:
        scores, joint, nll = [], [], []
        language_ok = all(languages[f"{arm}.{s}"]["pass"] for s in SEEDS)
        eligible = arm!="D" or all(teacher_counts[str(s)]>0 for s in SEEDS)
        passes = True
        for seed in SEEDS:
            for n,delay,noise in VALIDATION:
                name=f"{arm}.{seed}"
                c=cells[scenario(n,delay,noise)][name]
                p=c["own_full"]["mean"]
                scores.append(p); nll.append(c["own_nll"]["mean"])
                passes &= p >= (.65 if delay else .80)
                passes &= all(c["gains"][k+"_full"]["ci95"][0]>0 for k in ("swapped","zero"))
                if n==2:
                    both=c["joint"]["mean"]; joint.append(both)
                    passes &= both>=.80 and c["D"]["ci95"][0]>0
                if delay:
                    base=cells[scenario(n,0,"immediate")][name]
                    if base["groups"]!=c["groups"]:
                        raise ValueError("Development delayed pairing changed")
                    change=paired([x-.8*y for x,y in zip(c["group_full"],base["group_full"],strict=True)])
                    passes &= change["ci95"][0]>=-1e-12
        rankings.append(dict(arm=arm,eligible=eligible,language_pass=language_ok,dev_performance_pass=bool(passes),
                             minimum_joint=min(joint),minimum_cell_accuracy=min(scores),
                             mean_cell_accuracy=sum(scores)/len(scores),mean_cell_nll=sum(nll)/len(nll)))
    return sorted(rankings,key=lambda r:(not r["eligible"],not r["language_pass"],not r["dev_performance_pass"],
                                         -r["minimum_joint"],-r["minimum_cell_accuracy"],-r["mean_cell_accuracy"],
                                         r["mean_cell_nll"],ARMS.index(r["arm"])))


def fit(runtime, train, dev, old_checkpoints, dest, deadline):
    """Fit on synthetic train streams and publish matched common-tier selection receipts."""
    from oracle22 import run_oracles

    check_books(train,dev)
    if len(dev["groups"])<12:
        raise ValueError("Need four independent monitor groups and eight selection groups")
    dest=Path(dest)
    start=time.monotonic()
    deadline=min(deadline,start+12600)
    reserve=deadline-FINAL_RESERVE
    pins=json.loads((V21/"results/freeze.json").read_bytes())["checkpoints"]
    models, optimizers, source_hashes, frozen_digests = {}, {}, {}, {}
    for seed in SEEDS:
        src=Path(old_checkpoints[seed])
        if hashfile(src)!=pins[str(seed)]["sha256"]:
            raise ValueError("v2.1 source checkpoint hash mismatch")
        source=Memory.load(src).eval().requires_grad_(False)
        if source.writer!="ridge62" or source.readout!="corrected" or source.seed!=seed:
            raise ValueError("Wrong v2.1 reader or writer")
        source_hashes[str(seed)]=hashfile(src)
        frozen_digests[str(seed)]=state_digest(source)
        for arm in ARMS:
            name=f"{arm}.{seed}"
            m=Reader.from_v21(source,arm)
            if state_digest(m.frozen)!=frozen_digests[str(seed)]:
                raise ValueError("Transferred backbone differs")
            models[name]=m
            if arm!="A":
                optimizers[name]=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),
                                                  lr=.0015,weight_decay=.0001)
    monitor_book={**dev,"groups":dev["groups"][:4]}
    selection_book={**dev,"groups":dev["groups"][4:]}
    cache=VerifiedTrainingCache(runtime)
    development=VerifiedCache(runtime)
    attempted={n:0 for n in optimizers}
    status={"status":"BLOCKED","ready_for_seal":False,"checkpoints":{},"source_checkpoints_sha256":source_hashes}
    history=[]; common=0; saved={}; stop=None
    with ExitStack() as stack:
        def gz(name):
            return stack.enter_context(gzip.open(dest/name,"xt",encoding="utf8",newline="\n",compresslevel=1))
        trainlog=gz("training.jsonl.gz"); devlog=gz("development.jsonl.gz")
        milestones=stack.enter_context((dest/"milestones.jsonl").open("x",encoding="utf8",newline="\n"))
        def dump(row): emit(devlog,row)
        try:
            targets=run_oracles(runtime,models,train,dev,dest,min(reserve,time.monotonic()+ORACLE_LIMIT))
            warm_cache(cache,train,reserve)
            teacher_inputs={s:target_rows(s,train,targets,cache,models[f"A.{s}"]) for s in SEEDS}
            teachers={s:items[0] for s,items in teacher_inputs.items()}
            counts={str(s):len(teachers[s]) for s in SEEDS}
            write_json(dest/"optimizer_protocol.json",{"parameters":{k:v.parameter_counts() for k,v in models.items()},
                       "cached_teacher_checks":{str(s):items[1] for s,items in teacher_inputs.items()},
                       "weights":WEIGHTS,"teacher_counts":counts,"milestones":CHECKS,"frozen_source_digests":frozen_digests,
                       "train_cache_checked":cache.checked,"teacher_limit_seconds":ORACLE_LIMIT,
                       "final_reserve_seconds":FINAL_RESERVE})
            for step in range(CHECKS[-1]+1):
                if time.monotonic()>=reserve:
                    stop="validation_reserve";break
                if step:
                    for s in SEEDS:
                        b=make_batch(cache,train,s,step)
                        views=frozen_views(models[f"A.{s}"],b)
                        emit(trainlog,train_step(runtime,models,optimizers,b,views,teachers[s],s,step))
                        for a in ARMS[1:]:
                            attempted[f"{a}.{s}"]=step
                    trainlog.flush()
                if step not in CHECKS:
                    continue
                if step:
                    checkpoints={}
                    for name,m in models.items():
                        path=dest/f"{name}.step{step}.pt"
                        m.save(path)
                        checkpoints[name]={"file":path.name,"sha256":hashfile(path)}
                    common=step; saved=checkpoints
                emit(milestones,{"step":step,"checkpoint":saved,"seconds":time.monotonic()-start})
                milestones.flush()
                try:
                    h=assess(runtime,models,monitor_book,development,dump,f"monitor-step{step}",MONITOR,reserve)
                except TimeoutError:
                    stop="validation_reserve";break
                history.append(h);emit(milestones,{"step":step,"monitor":h});milestones.flush();devlog.flush()
                if step>=192 and stable(history):
                    stop="two_stable_intervals";break
                if step==384:
                    stop="384_step_ceiling"
            if not common:
                raise TimeoutError("No completed matched nonzero milestone")
            if max(attempted.values())!=common or min(attempted.values())!=common:
                models={n:Reader.load(dest/r["file"]) for n,r in saved.items()}
            validation=assess(runtime,models,selection_book,development,dump,f"selection-step{common}",VALIDATION,deadline)
            lp=language(runtime,models,selection_book,dump,cache=development,deadline=deadline,tag=f"selection-step{common}")
            ranking=select(validation,lp,counts)
            write_json(dest/"validation.json",{"step":common,"models":validation,"language":lp,"ranking":ranking})
            best=ranking[0]; arm=best["arm"]
            if not best["eligible"]:
                raise ValueError("Selected a reader with no valid train supervision")
            for n,m in models.items():
                if state_digest(m.frozen)!=frozen_digests[str(m.seed)]:
                    raise ValueError("A frozen v2.1 tensor changed")
            winners={}
            for s in SEEDS:
                rec=saved[f"{arm}.{s}"]
                path=dest/f"winner.{s}.pt";os.link(dest/rec["file"],path)
                if hashfile(path)!=rec["sha256"]:
                    raise ValueError("Selected checkpoint differs from matched tier")
                winners[str(s)]={"file":path.name,"sha256":rec["sha256"]}
            write_json(dest/"integrity.json",{"source_hashes":source_hashes,"source_digests_after":{
                       n:state_digest(m.frozen) for n,m in models.items()},"train_cache_checked":cache.checked,
                       "development_cache_calls_verified":development.batches,
                       "zero_bank_residual_equality_checked_each_update":True,
                       "frozen_read_equal_historical_each_factual_and_language_training_batch":True})
            status.update(status="SELECTED" if common>=192 else "BUDGET_CHARACTERIZATION",ready_for_seal=True,
                          selected_arm=arm,selected_reader=arm,writer="ridge62",readout=arm,selected_writer="ridge62",
                          selected_readout=arm,seeds=list(SEEDS),checkpoints=winners,teacher_counts=counts,
                          development_gates_met=bool(common>=192 and best["dev_performance_pass"] and best["language_pass"]),
                          validation_groups=[g["group"] for g in selection_book["groups"]])
        except TimeoutError as e:
            status["reason"]=str(e)
    status.update(common_step=common,attempted_updates=attempted,stopping_rule=stop,
                  minimum_training_met=common>=192,monitor_checkpoints_completed=len(history),seconds=time.monotonic()-start)
    write_json(dest/"selection.json",status)
    return status
