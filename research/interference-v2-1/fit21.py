"""Matched native training on the v2.1 training book and selection on development only."""
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V20 = HERE.parent / "associative-v2"
if str(V20) not in sys.path:
    sys.path.append(str(V20))
from fit20 import TrainingCache, order
from memory20 import Memory as LegacyMemory
from memory21 import Memory


WRITERS = ("additive64", "additive62", "selective62", "ridge62")
READOUTS = ("original", "corrected")
SEEDS = (201, 202)
CHECKS = (0, 32, 64, 80, 96, 112)
FINAL_RESERVE = 1800
WEIGHTS = {"ce":1., "full_hinge":.8, "donor":.4, "teacher":.15, "language":.5,
           "binding":.25, "key_overlap":.05, "collateral":.10, "retention":.2}
MARGIN = 1.
TASKS = tuple((facts, delay, noise) for delay in (0, 2, 8, 32)
              for noise in (("immediate",) if delay == 0 else ("unrelated", "competing"))
              for facts in (1, 2))


def hashfile(path):
    with Path(path).open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def write_json(path, obj):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def emit(stream, row):
    stream.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")


def labels():
    return [(w, r, s, f"{w}.{r}.{s}") for w in WRITERS for r in READOUTS for s in SEEDS]


def check_books(train, dev):
    if (train["split"], dev["split"]) != ("train", "dev"):
        raise ValueError("Only the training and development books may enter the fitter")
    fields = lambda book: {v for g in book["groups"] for v in g["values"]}
    if fields(train) & fields(dev):
        raise ValueError("Training and validation identities overlap")
    for book in (train,dev):
        ids = [g["group"] for g in book["groups"]]
        if len(ids)!=len(set(ids)) or len(ids)<8 or len(book["language"])!=32:
            raise ValueError("Invalid independent groups or ordinary language suite")


def group_batch(groups, seed, step):
    pair = []
    for position in range(2*(step-1), 2*step):
        epoch,index = divmod(position, len(groups))
        idx = list(range(len(groups)))
        random.Random(210041+seed+epoch).shuffle(idx)
        pair.append(groups[idx[index]])
    return pair


def teacher_sequences(groups):
    for g in groups:
        for n in (1,2):
            for a in (0,1):
                history = [t for k in order(g,n) for t in g["facts"][str(a)][k]]
                for q in range(n):
                    yield history+g["questions"][q]


def warm_cache(cache, train, deadline):
    facts, questions = [], []
    for g in train["groups"]:
        facts.extend(c for p in g["facts"].values() for c in p[:2])
        facts.extend(g["unrelated"][:32]+g["competing"][:32])
        questions.extend(g["questions"][:2])
    questions.extend(r["ids"][:-1] for r in train["language"])
    for seqs,method in ((facts,lambda batch:cache.prefetch(batch,writing=True)),
                        (questions,cache.prefetch), (teacher_sequences(train["groups"]),cache.teacher)):
        unique=sorted(set(tuple(s) for s in seqs), key=lambda s:(len(s),s))
        for i in range(0,len(unique),24):
            if time.monotonic()>=deadline:
                raise TimeoutError("Registered development budget during fixed-feature preparation")
            method(unique[i:i+24])
    lang_ids=[tuple(row["ids"][:-1]) for row in train["language"]]
    with torch.no_grad():
        baseline=cache.runtime.head(cache.get(lang_ids).context).float().log_softmax(-1)
    cache.language_logp={ids:z.detach().clone() for ids,z in zip(lang_ids,baseline,strict=True)}


def make_batch(cache, book, seed, step):
    groups=group_batch(book["groups"],seed,step)
    count, delay, noise = TASKS[(step-1)%len(TASKS)]
    lanes=[(g,a) for g in groups for a in (0,1)]
    chunks_by_write=[[g["facts"][str(a)][order(g,count)[j]] for g,a in lanes] for j in range(count)]
    facts=[cache.get(chunks,writing=True) for chunks in chunks_by_write]
    distractors=[cache.get([g[noise][j] for g,a in lanes],writing=True) for j in range(delay)]
    cases=[(g,a,q) for g,a in lanes for q in range(count)]
    queries=[g["questions"][q] for g,a,q in cases]
    target=torch.tensor([g["values"][a^q] for g,a,q in cases])
    foil=torch.tensor([g["values"][1^a^q] for g,a,q in cases])
    donor=torch.tensor([(i//count^1)*count+i%count for i in range(len(cases))])
    # Identity of the recipient input is a necessary condition for sharing the
    # actual opposite-state native forward, including its gradient.
    if any(queries[i]!=queries[j] or target[i]!=foil[j] for i,j in enumerate(donor.tolist())):
        raise ValueError("Donor query and assignment are mismatched")
    teachers=[sum((chunks_by_write[j][i] for j in range(count)),[])+g["questions"][q]
              for i,(g,a) in enumerate(lanes) for q in range(count)]
    lang=[book["language"][(2*step+i+seed)%len(book["language"])] for i in range(len(groups))]
    lang_ids=[r["ids"][:-1] for r in lang]
    lfeat=cache.get(lang_ids)
    # Native language baseline uses exactly the same current residual for all arms.
    language_teacher=torch.stack([cache.language_logp[tuple(ids)] for ids in lang_ids])
    return dict(count=count,delay=delay,noise=noise,facts=facts,distractors=distractors,cases=cases,
                query=cache.get(queries),target=target,foil=foil,donor=donor,teacher=cache.teacher(teachers),
                language=lfeat,language_target=torch.tensor([r["ids"][-1] for r in lang]),
                language_teacher=language_teacher)


def native_scores(logits,target):
    """Global rank uses native argmax tie order, including ties at the target logit."""
    idx=torch.arange(len(target),device=logits.device)
    target_score=logits[idx,target]
    keep=logits.detach().clone()
    keep[idx,target]=-torch.inf
    rival=keep.argmax(dim=1)
    margin=target_score-logits[idx,rival]
    with torch.no_grad():
        vocab=torch.arange(logits.shape[1],device=logits.device)
        rank=1+(logits>target_score[:,None]).sum(dim=1)+((logits==target_score[:,None]) & (vocab[None,:]<target[:,None])).sum(dim=1)
    return margin,rival,rank


def prepare(model,b):
    state=model.initial(len(b["cases"])//b["count"])
    addresses=[];coherence=[];drift=[];overlap=[];rates=[];local_rates=[];caps=[]
    later_scales=[]; deposit_coefficients=[]
    for j,feat in enumerate(b["facts"]+b["distractors"]):
        nxt,aux=model.write_traced(state,feat.key,feat.value,feat.context)
        # The traces are detached for reporting. Recompute the differentiable
        # address for the original facts so the key separation penalty trains W_k.
        k=model.address(feat.key) if j<b["count"] else aux["key"]
        alpha=aux["alpha"]
        later_scales=[scale*alpha.detach() for scale in later_scales]
        deposit_coefficients=[scale*alpha.detach() for scale in deposit_coefficients]
        if j<b["count"]:
            for old in addresses:
                coherence.append((k*old).sum(1).square().mean())
            addresses.append(k)
            later_scales.append(torch.ones_like(alpha))
            deposit_coefficients.append(aux["beta"].detach()*alpha.detach())
        else:
            for old in addresses:
                overlap.append((k.detach()*old.detach()).sum(1).abs().mean())
        if j:
            # For fact 2, protect fact 1; for interference, protect all original facts.
            prior=addresses[:-1] if j<b["count"] else addresses
            for old in prior:
                difference=(model.matrix(nxt)-model.matrix(state))@old.unsqueeze(-1)
                drift.append(difference.square().mean())
        rates.append(aux["beta"].detach().mean())
        local_rates.append(aux["local_scale"].detach().mean())
        caps.append((alpha.detach()<1).float().mean())
        state=nxt
        if j+1==b["count"]:
            immediate=state
    n=len(b["cases"])
    lane=torch.arange(n)//b["count"]
    query=b["query"]
    own=model.query(state[lane],query.key,query.context)
    initial=None
    if b["delay"]:
        with torch.no_grad():
            initial=model.query(immediate[lane],query.key,query.context)
    lang=b["language"]
    lang_z=model.query(state[::2],lang.key,lang.context)
    zero=own.new_zeros(())
    avg=lambda x: torch.stack(x).mean() if x else zero
    return {"own":own,"immediate":initial,"lang":lang_z,
            "key_overlap":avg(coherence),"collateral":avg(drift),
            "mechanism":{"mean_later_global_scale_product_by_presentation":[float(x.mean()) for x in later_scales] if model.writer.startswith("additive") else None,
                         "mean_additive_deposit_coefficient_by_presentation":[float(x.mean()) for x in deposit_coefficients] if model.writer.startswith("additive") else None,
                         "mean_abs_distractor_to_fact_key_overlap":float(avg(overlap)) if overlap else None,
                         "mean_write_confidence":float(avg(rates)),"global_cap_fraction":float(avg(caps)),
                         "mean_local_scale":float(avg(local_rates)),"state_bytes":model.bytes_per_stream}}


def objective(b,p,z):
    n=len(b["cases"]); own=z[:n]; lang=z[n:n+len(b["language_target"])]
    idx=torch.arange(n); y,f=b["target"],b["foil"]; donor=b["donor"]
    logp=own.log_softmax(-1)
    full,rival,ranks=native_scores(own,y)
    donor_logits=own[donor]
    pair=own[idx,y]-own[idx,f]
    donor_pair=donor_logits[idx,y]-donor_logits[idx,f]
    zero=own.new_zeros(())
    loglang=lang.log_softmax(-1); lidx=torch.arange(len(lang)); ly=b["language_target"]
    language_kl=F.kl_div(loglang,b["language_teacher"],log_target=True,reduction="batchmean")
    terms={"ce":-logp[idx,y].mean(), "full_hinge":F.relu(MARGIN-full).mean(),
           "teacher":F.kl_div(logp,b["teacher"],log_target=True,reduction="batchmean"),
           "donor":F.relu(MARGIN-pair+donor_pair).mean(), "language":language_kl+F.relu(b["language_teacher"][lidx,ly]-loglang[lidx,ly]).mean(),
           "key_overlap":p["key_overlap"],"collateral":p["collateral"],"binding":zero,"retention":zero}
    if b["count"]==2:
        terms["binding"]=F.relu(MARGIN-pair.reshape(-1,2,2).mean((1,2))).mean()
    if p["immediate"] is not None:
        first=z[n+len(lang):].detach()
        original=first[idx,y]-first[idx,f]
        terms["retention"]=F.relu(original-pair).mean()
    loss=sum(WEIGHTS[k]*term for k,term in terms.items())
    with torch.no_grad():
        # Archive the *same* per-observation log-softmax used in CE training.
        # Separate scalar logsumexp is supplied for diagnosis of float32 reductions.
        evidence=[]
        for i,(g,a,q) in enumerate(b["cases"]):
            j=int(donor[i])
            evidence.append({"group":g["group"],"assignment":a,"query":q,"target":int(y[i]),"foil":int(f[i]),
                             "donor_index":j,"target_logit":float(own[i,y[i]]),"foil_logit":float(own[i,f[i]]),
                             "donor_target_logit":float(own[j,y[i]]),"donor_foil_logit":float(own[j,f[i]]),
                             "rival":int(rival[i]),"rival_logit":float(own[i,rival[i]]),"full_margin":float(full[i]),
                             "rank":int(ranks[i]),"winner":int(own[i].argmax()),"native_ce":float(-logp[i,y[i]]),
                             "log_partition":float(torch.logsumexp(own[i],dim=0))})
    return loss,{k:float(x.detach()) for k,x in terms.items()},evidence


def train_pair(runtime, entries, b, step):
    """Share one exact native-head matmul per two arms; gradients stay model-local."""
    start=time.monotonic()
    prep=[]; lengths=[]; inp=[]
    for _,model,optimizer in entries:
        model.train();optimizer.zero_grad(set_to_none=True)
        p=prepare(model,b); prep.append(p)
        blocks=[p["own"],p["lang"]]+([p["immediate"]] if p["immediate"] is not None else [])
        inp.extend(blocks);lengths.append(sum(len(x) for x in blocks))
    logits=runtime.head(torch.cat(inp)).float().split(lengths)
    losses=[]; records=[]
    for (name,model,opt),p,z in zip(entries,prep,logits,strict=True):
        loss,parts,trials=objective(b,p,z)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite native training objective")
        losses.append(loss)
        records.append({"model":name,"seed":model.seed,"step":step,"facts":b["count"],"delay":b["delay"],
                        "interference":b["noise"],"loss":float(loss.detach()),"terms":parts,
                        "mechanism":p["mechanism"],"observations":trials})
    torch.stack(losses).sum().backward()
    for (_,model,opt),row in zip(entries,records,strict=True):
        row["grad_before_clip"]=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True))
        opt.step()
    return {"step":step,"joint_seconds":time.monotonic()-start,"models":records}


MONITOR=((1,0,"immediate"),(2,0,"immediate"),(2,8,"competing"))
VALIDATION=MONITOR+((2,8,"unrelated"),(2,32,"unrelated"),(2,32,"competing"))


def scenario(n,delay,noise):
    return f"{n}/{delay}/{noise}"


def assess(runtime,models,book,cache,dump,tag,scope,deadline):
    from qualification21 import evaluate
    return {scenario(n,d,i):evaluate(runtime,models,book,dump,facts=n,delay=d,interference=i,
                                     cache=cache,deadline=deadline,tag=tag)
            for n,d,i in scope}


def converged(history):
    """All arms and seeds must stabilize across two successive monitor transitions."""
    if len(history)<3:
        return False
    for old,new in zip(history[-3:-1],history[-2:]):
        for condition,models in old.items():
            for name,stats in models.items():
                other=new[condition][name]
                if abs(stats["own_full"]["mean"]-other["own_full"]["mean"])>.04:
                    return False
                if abs(stats["own_nll"]["mean"]-other["own_nll"]["mean"])>.025:
                    return False
    return True


def select(cells,lang):
    """One shared configuration, jointly assessed over both trained seeds."""
    from qualification21 import paired
    rows=[]
    for idx,(writer,readout) in enumerate((w,r) for w in WRITERS for r in READOUTS):
        names=[f"{writer}.{readout}.{seed}" for seed in SEEDS]
        language=all(lang[n]["pass"] for n in names)
        eligible=True
        for name in names:
            for n,delay,noise in VALIDATION:
                c=cells[scenario(n,delay,noise)][name]
                minimum=.80 if not delay else .65
                eligible &= c["own_full"]["mean"]>=minimum and all(c["gains"][k+"_full"]["ci95"][0]>0 for k in ("swapped","zero"))
                if n==2:
                    eligible &= c["D"]["ci95"][0]>0 and c["joint"]["mean"]>=.80
                if delay:
                    immediate=cells[scenario(n,0,"immediate")][name]
                    if c["groups"]!=immediate["groups"]:raise ValueError("Mismatched delayed groups")
                    change=paired([x-.8*y for x,y in zip(c["group_full"],immediate["group_full"],strict=True)])
                    eligible &= change["ci95"][0]>=-1e-12
        accuracy=[cells[key][name]["own_full"]["mean"] for key in cells for name in names]
        nll=[cells[key][name]["own_nll"]["mean"] for key in cells for name in names]
        rows.append({"writer":writer,"readout":readout,"language_pass":bool(language),
                     "dev_performance_pass":bool(eligible),"minimum_cell_accuracy":min(accuracy),
                     "mean_cell_accuracy":sum(accuracy)/len(accuracy),"mean_cell_nll":sum(nll)/len(nll),
                     "order":idx})
    rows.sort(key=lambda r:(not r["language_pass"],not r["dev_performance_pass"],-r["minimum_cell_accuracy"],
                            -r["mean_cell_accuracy"],r["mean_cell_nll"],r["order"]))
    return rows


def factorial(cells):
    from qualification21 import paired
    pairs=[]
    for w in WRITERS:
        pairs.append((w+".corrected",w+".original","corrected minus original readout"))
    for r in READOUTS:
        for w in ("selective62","ridge62","additive64"):
            pairs.append((w+"."+r,"additive62."+r,w+" minus additive62"))
    rows=[]
    for key,models in cells.items():
        for l,r,description in pairs:
            for s in SEEDS:
                a=models[f"{l}.{s}"];b=models[f"{r}.{s}"]
                if a["groups"]!=b["groups"]:
                    raise ValueError("Factorial comparison is not context matched")
                row={"condition":key,"seed":s,"left":l,"right":r,"contrast":description}
                for metric in ("group_full","group_nll","group_margin"):
                    row[metric]=paired([x-y for x,y in zip(a[metric],b[metric],strict=True)])
                rows.append(row)
    return rows


def fit(runtime,train,dev,old_checkpoints,dest,deadline):
    """Do not open or accept qualification books. Only a fully matched tier may select."""
    from qualification21 import FeatureCache, language
    check_books(train,dev)
    dest=Path(dest); dest.mkdir(exist_ok=True,parents=True)
    stage_begin=time.monotonic()
    deadline=min(deadline,stage_begin+9000)
    reserve=deadline-FINAL_RESERVE
    pins=json.loads((V20/"results/freeze.json").read_bytes())["checkpoints"]
    legacy={}; initial={}; models={}; optimizers={}; hashes={}
    for s in SEEDS:
        f=Path(old_checkpoints[s])
        hashes[str(s)]=hashfile(f)
        if hashes[str(s)]!=pins[str(s)]["sha256"]:
            raise ValueError("Historical checkpoint hash disagreement")
        src=LegacyMemory.load(f)
        if src.kind!="additive-gated" or src.seed!=s:
            raise ValueError("Unexpected historical checkpoint identity")
        legacy[s]=src.eval().requires_grad_(False)
        initial[s]=LegacyMemory(src.width,"additive-gated",s).eval().requires_grad_(False)
    for w,r,s,name in labels():
        model=Memory.from_v20(legacy[s],w,r)
        model.requires_grad_(True)
        models[name]=model
        optimizers[name]=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    monitor_book={**dev,"groups":dev["groups"][:4]}
    valid_book={**dev,"groups":dev["groups"][4:]}
    memo=TrainingCache(runtime);dev_cache=FeatureCache(runtime)
    status={"status":"BLOCKED","ready_for_seal":False,"checkpoints":{},"source_checkpoints_sha256":hashes}
    monitor_history=[]; last_common=0;last_checkpoint=None;stop_reason=None
    mut_steps={name:0 for name in models}
    with ExitStack() as streams:
        def gz(name):
            return streams.enter_context(gzip.open(dest/name,"xt",encoding="utf8",newline="\n",compresslevel=1))
        training=gz("training.jsonl.gz")
        devlog=gz("development.jsonl.gz")
        log=streams.enter_context((dest/"milestones.jsonl").open("x",encoding="utf8",newline="\n"))
        def dump(row):
            emit(devlog,row)
        try:
            warm_cache(memo,train,reserve)
            for step in range(CHECKS[-1]+1):
                if step:
                    if time.monotonic()>=reserve:
                        stop_reason="validation_reserve";break
                    for seed in SEEDS:
                        batch=make_batch(memo,train,seed,step)
                        entries=[(k,models[k],optimizers[k]) for k in models if models[k].seed==seed]
                        for j in range(0,len(entries),2):
                            if time.monotonic()>=reserve:
                                stop_reason="validation_reserve";break
                            pair=entries[j:j+2]
                            emit(training,train_pair(runtime,pair,batch,step))
                            for name,model,opt in pair:
                                mut_steps[name]=step
                        if stop_reason:break
                    if stop_reason:break
                    training.flush()
                if step not in CHECKS:
                    continue
                paths={}
                if step:
                    for name,m in models.items():
                        path=dest/f"{name}.step{step}.pt"
                        m.save(path)
                        paths[name]={"file":path.name,"sha256":hashfile(path)}
                    last_common=step;last_checkpoint=paths
                emit(log,{"step":step,"checkpoint":paths,"wall_since_start":time.monotonic()-stage_begin})
                log.flush()
                try:
                    observation=assess(runtime,models,monitor_book,dev_cache,dump,f"monitor-step{step}",MONITOR,reserve)
                except TimeoutError:
                    stop_reason="validation_reserve";break
                monitor_history.append(observation)
                emit(log,{"step":step,"monitor":observation});log.flush();devlog.flush()
                if step>=80 and converged(monitor_history):
                    stop_reason="all_arms_stable_two_intervals";break
                if step==CHECKS[-1]:
                    stop_reason="112_step_ceiling"
            if not last_checkpoint:
                raise TimeoutError("No complete nonzero matched checkpoint before reserve")
            if min(mut_steps.values())!=last_common or max(mut_steps.values())!=last_common:
                models={name:Memory.load(dest/record["file"]) for name,record in last_checkpoint.items()}
            for m in models.values():m.eval()
            status.update(common_step=last_common,attempted_updates=mut_steps,stopping_rule=stop_reason,
                          monitor_checkpoints_completed=len(monitor_history),
                          minimum_training_met=last_common>=80)
            outcome=assess(runtime,models,valid_book,dev_cache,dump,f"selection-step{last_common}",VALIDATION,deadline)
            ordinary=language(runtime,models,valid_book,dump,cache=dev_cache,deadline=deadline,
                              tag=f"selection-step{last_common}")
            ranking=select(outcome,ordinary)
            factors=factorial(outcome)
            write_json(dest/"validation.json",{"step":last_common,"models":outcome,"language":ordinary,"ranking":ranking})
            write_json(dest/"factorial.json",factors)
            best=ranking[0];w,r=best["writer"],best["readout"]
            # Freeze architecture and both hashes before any comparator result is examined.
            # Comparator results are mandatory development diagnostics but never rerank candidates.
            chosen={}
            for s in SEEDS:
                source=last_checkpoint[f"{w}.{r}.{s}"]
                path=dest/f"winner.{s}.pt"
                os.link(dest/source["file"],path)
                chosen[str(s)]={"file":path.name,"sha256":hashfile(path)}
                if chosen[str(s)]["sha256"]!=source["sha256"]:
                    raise ValueError("Selected copy differs from common checkpoint")
            write_json(dest/"validation_choice.json",{"writer":w,"readout":r,"step":last_common,"checkpoints":chosen})
            comparators={}
            for s in SEEDS:
                sources=[("v20-init",initial[s],"additive64","original"),
                         ("v20-trained",legacy[s],"additive64","original"),
                         ("selected-fresh",initial[s],w,r),("selected-warm",legacy[s],w,r)]
                for name,src,writer,read in sources:
                    comparators[f"{name}.{s}"]=Memory.from_v20(src,writer,read).eval().requires_grad_(False)
            baseline=assess(runtime,comparators,valid_book,dev_cache,dump,"matched-comparators",VALIDATION,deadline)
            write_json(dest/"comparators.json",baseline)
            status.update(status="SELECTED" if last_common>=80 else "BUDGET_CHARACTERIZATION",
                          ready_for_seal=True, selected_writer=w,selected_readout=r,writer=w,readout=r,
                          seeds=list(SEEDS),checkpoints=chosen,development_gates_met=bool(
                              best["language_pass"] and best["dev_performance_pass"] and last_common>=80),
                          validation_groups=[g["group"] for g in valid_book["groups"]])
        except TimeoutError as exc:
            status.update(reason=str(exc),common_step=last_common,attempted_updates=mut_steps)
    status["seconds"]=time.monotonic()-stage_begin
    write_json(dest/"selection.json",status)
    return status
