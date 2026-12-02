"""Preregistered associative memory scoring on matched synthetic streams; all vocabulary decisions are native."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from memory20 import Features, Memory, features


SEEDS = (201, 202)
BANKS = ("correct", "swapped", "zero", "none")
DELAYS = (2, 8, 32)
BOOTSTRAP_SEED = 200901


def require(test, why):
    if not test:
        raise ValueError(why)


def paired(values):
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and len(x) > 0 and np.isfinite(x).all(), "Invalid independent group vector")
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(x), size=(10000, len(x)))
    return {"mean":float(x.mean()), "ci95":np.quantile(x[draws].mean(axis=1), [.025,.975]).tolist()}


def write_json(path, data):
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


class FeatureCache:
    """Only share stateless encodings of the identical current chunk within one offline comparison."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.encodings = {}
        self.store_encodings = {}

    def __call__(self, ids, *, storage=False):
        from memory20 import write_features
        buffer = self.store_encodings if storage else self.encodings
        encoder = write_features if storage else features
        keys = [tuple(int(i) for i in seq) for seq in ids]
        missing = list(dict.fromkeys(k for k in keys if k not in buffer))
        for start in range(0,len(missing),32):
            batch = missing[start:start+32]
            encoded = encoder(self.runtime, batch)
            for i,k in enumerate(batch):
                buffer[k] = (encoded.key[i].clone(), encoded.value[i].clone(), encoded.context[i].clone())
        return Features(*(torch.stack([buffer[k][i] for k in keys]) for i in range(3)))


def history(group, assignment, facts, delay, interference):
    order = [k for k in group["order"] if k < facts]
    require(sorted(order) == list(range(facts)), "Invalid fact presentation order")
    written = [group["facts"][str(assignment)][k] for k in order]
    if delay:
        require(interference in ("unrelated","competing") and len(group[interference]) >= delay, "Invalid delay")
        written.extend(group[interference][:delay])
    else:
        require(interference == "immediate","Zero-delay condition")
    return written


def truth(group, assignment, key):
    values = group["values"]
    identity = (assignment ^ key) if key in (0,1) else key
    foil = identity ^ 1
    return int(values[identity]), int(values[foil])


def summary_score(z, candidate, target):
    z = z.flatten().detach()
    scores = z[candidate]
    require(len(candidate)==32 and len(set(candidate))==32 and target in candidate,"Candidate alphabet")
    return {"candidate_logits":scores.tolist(), "winner":int(z.argmax()),
            "restricted_winner":int(candidate[int(scores.argmax())]), "log_partition":float(torch.logsumexp(z,0))}


def geom(runtime, correct, alternative, y, foil):
    normalized = runtime.normalized(correct) - runtime.normalized(alternative)
    pre = correct - alternative
    w = runtime.head_weight[y].double()-runtime.head_weight[foil].double()
    d = normalized.double()
    return {"pre_sqnorm":float(torch.sum(pre.double().square())),
            "post_sqnorm":float(torch.sum(d.square())), "head_sqnorm":float(torch.sum(w.square())),
            "head_dot":float(torch.dot(d,w))}


def native_receipt(meta, z, states, runtime, bank_bytes):
    g,a,q = meta
    y,foil = truth(g,a,q)
    scores = {k:summary_score(z[k],g["candidates"],y) for k in BANKS}
    return {"group":g["group"], "assignment":a,"query":q,"target":y,"foil":foil,"v0":g["values"][0],"v1":g["values"][1],
            "candidates":g["candidates"],"scores":scores,"state_bytes":bank_bytes,
            "geometry":{k:geom(runtime,states["correct"],states[k],y,foil) for k in ("swapped","zero","none")}}


def run_lanes(runtime, model, groupcases, histories, cache):
    n = len(histories)
    state = model.initial(n)
    bank_bytes = state[0].numel()*state.element_size()
    for step in range(len(histories[0])):
        encoded = cache([h[step] for h in histories], storage=True)
        state = model.write(state,encoded.key,encoded.value,encoded.context)
    lookup = { (g["group"],a):i for i,(g,a) in enumerate(groupcases)}
    return state, lookup, bank_bytes


def score_model(runtime, model, groups, facts, histories, cache):
    pairs = [(g,a) for g in groups for a in (0,1)]
    state, lookup, bank_bytes = run_lanes(runtime,model,pairs,histories,cache)
    lanes = [(g,a,q) for g,a in pairs for q in range(facts)]
    for i in range(0,len(lanes),8):
        part = lanes[i:i+8]
        query = cache([g["questions"][q] for g,a,q in part])
        own = state[[lookup[g["group"],a] for g,a,q in part]]
        donor = state[[lookup[g["group"],1-a] for g,a,q in part]]
        z = {"correct":model.query(own,query.key,query.context),
             "swapped":model.query(donor,query.key,query.context),
             "zero":model.query(model.initial(len(part)),query.key,query.context),
             "none":query.context}
        # Native forward for every bank intervention. Aliases only share immutable query encodings.
        logits = {k: runtime.head(v) for k,v in z.items()}
        for j,meta in enumerate(part):
            yield native_receipt(meta,{k:v[j] for k,v in logits.items()}, {k:v[j] for k,v in z.items()},runtime,bank_bytes)


def reference_rows(runtime,groups,facts,delay,interference,state_bytes,scope,emit,historical):
    lanes = [(g,a,q) for g in groups for a in (0,1) for q in range(facts)]
    hist = [history(g,a,facts,delay,interference) for g,a,q in lanes]
    donor = [history(g,1-a,facts,delay,interference) for g,a,q in lanes]
    queries = [g["questions"][q] for g,a,q in lanes]
    started = time.perf_counter()
    refs = runtime.history_controls(hist,queries,state_bytes)
    require(set(refs)=={"intact","replay"},"Missing intact or equal-byte comparator")
    elapsed = time.perf_counter()-started
    emit({**scope,"type":"timing","model":"intact+equal_byte_replay","seconds":elapsed,"decisions":len(lanes),
          "groups":len(groups),"state_bytes":state_bytes,"scope":"both ordinary forward comparators"})
    if historical:
        started = time.perf_counter()
        require(runtime.resources()["historical_state_bytes"]==state_bytes, "Historical and associative persistent byte counts differ")
        old = runtime.historical(hist,donor,queries)
        require(set(old)=={"correct","swapped","zero"},"Missing historical counterfactual")
        refs.update({"historical_"+k:v for k,v in old.items()})
        emit({**scope,"type":"timing","model":"historical","seconds":time.perf_counter()-started,
              "decisions":len(lanes),"groups":len(groups),"state_bytes":runtime.resources()["historical_state_bytes"],
              "scope":"legacy storage and three native bank interventions"})
    out = []
    for i,(g,a,q) in enumerate(lanes):
        y,f = truth(g,a,q)
        row = {**scope,"type":"reference","group":g["group"],"assignment":a,"query":q,"target":y,"foil":f,
               "v0":g["values"][0],"v1":g["values"][1],"candidates":g["candidates"],
               "scores":{k:summary_score(z[i],g["candidates"],y) for k,z in refs.items()}}
        emit(row)
        out.append(row)
    return out


def summaries(rows):
    agg = defaultdict(lambda: defaultdict(list))
    d_lookup = defaultdict(dict)
    for row in rows:
        idx = {token:i for i,token in enumerate(row["candidates"])}
        y,f = row["target"],row["foil"]
        for k,s in row["scores"].items():
            g = agg[row["group"]]
            z = s["candidate_logits"]
            g[k+"_full"].append(int(s["winner"]==y))
            g[k+"_restricted"].append(int(s["restricted_winner"]==y))
            g[k+"_margin"].append(z[idx[y]]-z[idx[f]])
            g[k+"_nll"].append(s["log_partition"]-z[idx[y]])
            if row["query"] < 2:
                gap = z[idx[row["v0"]]]-z[idx[row["v1"]]]
                d_lookup[row["group"],k][row["assignment"],row["query"]] = gap
    keys = sorted(agg)
    arms = tuple(rows[0]["scores"])
    def groupvals(measure):
        return np.asarray([np.mean(agg[g][measure]) for g in keys])
    report = {"groups":keys,"trials":len(rows),"arms":{}}
    for k in arms:
        report["arms"][k]={metric:paired(groupvals(k+"_"+metric)) for metric in ("full","restricted","margin","nll")}
    if "correct" not in arms:
        return report
    gains = {}
    for ctrl in ("swapped","zero","none"):
        for metric in ("full","restricted","margin"):
            gains[f"{ctrl}_{metric}"] = paired(groupvals("correct_"+metric)-groupvals(ctrl+"_"+metric))
    full,restricted = groupvals("correct_full"),groupvals("correct_restricted")
    D = None
    if rows[0]["facts"]>=2:
        per_group = []
        for g in keys:
            m = d_lookup[g,"correct"]
            per_group.append((m[0,0]-m[1,0]-m[0,1]+m[1,1])/4)
        D = paired(per_group)
    initial = (full.mean() >= .25 and restricted.mean() >= .50 and all(gains[c+"_"+v]["ci95"][0] > 0
               for c in ("swapped","zero") for v in ("restricted","full")))
    specific = all(gains[c+"_margin"]["ci95"][0]>0 for c in ("swapped","zero"))
    distances = {}
    for arm in ("swapped","zero","none"):
        by = defaultdict(list)
        dots = defaultdict(list)
        cos = []
        for row in rows:
            w=row["geometry"][arm]
            by[row["group"]].append(np.sqrt(w["post_sqnorm"]))
            dots[row["group"]].append(w["head_dot"])
            denom=np.sqrt(w["post_sqnorm"]*w["head_sqnorm"])
            if denom>0:
                cos.append(w["head_dot"]/denom)
        distances[arm]={"mean_norm":paired([np.mean(by[g]) for g in keys]),"head_dot":paired([np.mean(dots[g]) for g in keys]),
                        "cosine_defined_trials":len(cos),"mean_defined_cosine":float(np.mean(cos)) if cos else None}
    report.update(mean_own_nll=float(groupvals("correct_nll").mean()), own_full=paired(full),
                  own_restricted=paired(restricted),group_full=full.tolist(), group_restricted=restricted.tolist(),
                  own_minus_swapped_margin=gains["swapped_margin"],own_minus_zero_margin=gains["zero_margin"],
                  gains=gains,matched_geometry=distances,D=D,initial_pass=bool(initial),
                  full_pass=bool(initial and full.mean()>=.80 and specific and (D is None or D["ci95"][0]>0)))
    return report


@torch.no_grad()
def evaluate(runtime, models, book, emit, *, fact_count=1, group_limit=None, delay=0, interference="immediate",
             include_references=False, cache=None, tag="frozen", historical=None, deadline=None):
    require(models and fact_count in (1,2,4) and delay in (0,2,8,32), "Unregistered evaluation cell")
    groups = book["groups"][:group_limit]
    require(groups and len({g["group"] for g in groups})==len(groups),"Duplicate or absent context")
    scope = {"split":book["split"],"tag":tag,"facts":fact_count,"delay":delay,"interference":interference}
    feature_cache = cache if cache is not None else FeatureCache(runtime)
    hist = [history(g,a,fact_count,delay,interference) for g in groups for a in (0,1)]
    cells = {}
    timings = []
    for label,model in models.items():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Qualification time limit")
        model.eval()
        rows = []
        # Each observation is scored once. Measure the four reference groups separately.
        parts = [(groups[:4],hist[:8]),(groups[4:],hist[8:])] if len(groups)>4 else [(groups,hist)]
        for part,part_hist in parts:
            if not part:
                continue
            cold = part[0] is groups[0] and book["split"] in ("A","B") and delay==0
            local_cache = FeatureCache(runtime) if cold else feature_cache
            start = time.perf_counter()
            measurements=list(score_model(runtime,model,part,fact_count,part_hist,local_cache))
            elapsed=time.perf_counter()-start
            for row in measurements:
                record = {**scope,"type":"trial","model":label,**row}
                emit(record)
                rows.append(record)
            timing = {**scope,"type":"timing","model":label,"seconds":elapsed,"groups":len(part),
                      "group_ids":[g["group"] for g in part],"decisions":len(measurements),"state_bytes":rows[0]["state_bytes"],
                      "scope":("cold current-chunk feature cache" if cold else "shared same-chunk evaluation cache")
                              + "; stores, four native query controls, geometry and score extraction"}
            emit(timing)
            timings.append(timing)
        cells[label] = summaries(rows)
    ref = None
    if include_references:
        ref_rows = reference_rows(runtime,groups[:4],fact_count,delay,interference,timings[0]["state_bytes"],scope,emit,
                                  historical=not delay if historical is None else historical)
        ref=summaries(ref_rows)
    return {"cells":cells, "references":ref, "timings":timings}


@torch.no_grad()
def language_test(runtime, models, book, prompts, emit, cache, tag="frozen"):
    require(len(prompts)==8,"Need eight registered ordinary prompts")
    ids=[p.get("ids",p.get("tokens")) for p in prompts]
    require(all(len(x)>=2 for x in ids),"Missing next-token position")
    active=cache([x[:-1] for x in ids])
    target=[x[-1] for x in ids]
    base=runtime.head(active.context)
    baseline=[float(torch.logsumexp(z,0)-z[y]) for z,y in zip(base,target)]
    groups=book["groups"]
    histories=[history(groups[i%len(groups)],0,2,0,"immediate") for i in range(len(ids))]
    report={}
    for label,model in models.items():
        pairs=[(groups[i%len(groups)],0) for i in range(len(ids))]
        carried,_,_=run_lanes(runtime,model,pairs,histories,cache)
        outcomes={}
        for name,state in (("zero",model.initial(len(ids))),("carried",carried)):
            logits=runtime.head(model.query(state,active.key,active.context))
            excess=[]
            for i,(z,y,b) in enumerate(zip(logits,target,baseline,strict=True)):
                nll=float(torch.logsumexp(z,0)-z[y])
                emit({"type":"language","split":book["split"],"tag":tag,"model":label,"bank":name,
                      "item":i,"target":int(y),"winner":int(z.argmax()),"base_winner":int(base[i].argmax()),
                      "log_partition":float(torch.logsumexp(z,0)),"target_logit":float(z[y]),
                      "base_log_partition":float(torch.logsumexp(base[i],0)),"base_target_logit":float(base[i,y])})
                excess.append(nll-b)
            stat=paired(excess)
            outcomes[name]={**stat,"pass":bool(stat["ci95"][1]<=.25)}
        outcomes["pass"]=all(outcomes[k]["pass"] for k in ("zero","carried"))
        report[label]=outcomes
    return report


def retention(current,previous):
    first={g:i for i,g in enumerate(previous["groups"])}
    out={}
    for scope in ("full","restricted"):
        d=current["group_"+scope]
        immediate=[previous["group_"+scope][first[g]] for g in current["groups"]]
        measure=paired(np.asarray(d)-.8*np.asarray(immediate))
        measure["pass"]=bool(np.mean(immediate)>0 and measure["ci95"][0]>=-1e-12)
        out[scope]=measure
    return out


def decision(report):
    labels=[str(seed) for seed in SEEDS]
    if not report.get("reset_validated",False):
        return "BLOCKED"
    panels=report["panels"]
    if not all(s in panels and "1" in panels[s].get("immediate",{}) for s in ("A","B")):
        return "BLOCKED"
    initial=all(panels[s]["immediate"]["1"]["cells"][name]["initial_pass"] for s in ("A","B") for name in labels)
    if not initial:
        return "HOLD"
    if not report.get("complete",False):
        return "PARTIAL"
    for s in ("A","B"):
        p=panels[s]
        if (any(str(n) not in p["immediate"] for n in (1,2,4)) or "language" not in p or
                set(p.get("references",{})) != {"1","2","4","8/unrelated","8/competing"}):
            return "PARTIAL"
        if not all(p["immediate"][str(n)]["cells"][name]["full_pass"] for n in (1,2) for name in labels):
            return "PARTIAL"
        if not all(p["language"][name]["pass"] for name in labels):
            return "PARTIAL"
        for d in DELAYS:
            for noise in ("unrelated","competing"):
                e=p.get("delays",{}).get(f"{d}/{noise}",{})
                if e.get("scope")!="qualification" or not all(e.get("retention",{}).get(name,{}).get(v,{}).get("pass")
                                                              for name in labels for v in ("full","restricted")):
                    return "PARTIAL"
                if not all(e["cells"][name]["initial_pass"] and e["cells"][name]["D"]["ci95"][0]>0 for name in labels):
                    return "PARTIAL"
    return "FULL"


def run_qualification(runtime, checkpoints, panels, language, dest, *, reset_receipt, development_eligible, deadline=None):
    """Caller verifies and publishes selection/hashes before supplying panel loader and checkpoint paths.

    Model-relative timings include all state/read ablations and numerical receipts. Resource stats from the
    supervisor cover model load, peak RAM and the aggregate CPU/wall allowance.
    """
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    require(set(checkpoints)==set(SEEDS),"Both trained seeds required")
    require(isinstance(development_eligible,bool),"Missing frozen development eligibility")
    require(reset_receipt["status"]=="PASS" and reset_receipt["reference_frames_valid"] and
            reset_receipt["between_histories_max_logit_difference"]<=reset_receipt["tolerance"] and
            len(reset_receipt["history_comparisons"])==2,"Genuine reset validation is required")
    models={str(seed):Memory.load(Path(checkpoints[seed])) for seed in SEEDS}
    require(all(model.seed==int(label) for label,model in models.items()),"Wrong fit seed")
    frozen={label:hashlib.sha256(Path(checkpoints[int(label)]).read_bytes()).hexdigest() for label in models}
    report={"status":"BLOCKED","checkpoints":frozen,"panels":{},"registered_seeds":list(SEEDS),"development_eligible":development_eligible,
            "reset_validated":True,"reset_receipt":reset_receipt}
    books={}
    caches={}
    def fresh():
        if deadline is not None and time.monotonic()>=deadline:
            raise TimeoutError("Qualification stage reached deadline")
    out=dest/"qualification.jsonl"
    with out.open("x",encoding="utf8",newline="\n") as sink:
        def emit(row):
            sink.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            sink.flush()
        try:
            for s in ("A","B"):
                fresh()
                book=panels(s) if callable(panels) else panels[s]
                require(book["split"]==s and len(book["groups"])==16,"Incorrect sealed panel")
                books[s]=book
                caches[s]=FeatureCache(runtime)
                report["panels"][s]={"immediate":{},"delays":{},"references":{}}
            # Prioritize both independent one-fact replications before dependent endpoints.
            for n in (1,2,4):
                for s,book in books.items():
                    fresh()
                    p=report["panels"][s]
                    name=str(n)
                    result=evaluate(runtime,models,book,emit,fact_count=n,group_limit=4 if n==4 else None,
                                    cache=caches[s],deadline=deadline)
                    p["immediate"][name]=result
                    write_json(dest/f"{s}_immediate_{n}.json",result)
            expand=all(p["immediate"]["1"]["cells"][k]["initial_pass"] for p in report["panels"].values() for k in models)
            for s,book in books.items():
                fresh()
                prompts=language[s] if isinstance(language,dict) else language
                p=report["panels"][s]
                p["language"]=language_test(runtime,models,book,prompts,emit,caches[s])
                write_json(dest/f"{s}_language.json",p["language"])
            for d in DELAYS:
                for noise in ("unrelated","competing"):
                    for s,book in books.items():
                        fresh()
                        p=report["panels"][s]
                        key=f"{d}/{noise}"
                        e=evaluate(runtime,models,book,emit,fact_count=2,group_limit=None if expand else 4,
                                   delay=d,interference=noise,cache=caches[s],deadline=deadline)
                        e["scope"]="qualification" if expand else "four_group_characterization"
                        e["retention"]={k:retention(cell,p["immediate"]["2"]["cells"][k]) for k,cell in e["cells"].items()}
                        p["delays"][key]=e
                        write_json(dest/f"{s}_delay_{d}_{noise}.json",e)
            # The reference paths cost full Qwen forwards. Use the fixed first four groups per panel.
            for s,book in books.items():
                p=report["panels"][s]
                for n in (1,2,4):
                    fresh()
                    scope={"split":s,"tag":"frozen","facts":n,"delay":0,"interference":"immediate"}
                    state=next(iter(models.values())).initial(1)
                    bytes_per_stream=state.numel()*state.element_size()
                    refs=reference_rows(runtime,book["groups"][:4],n,0,"immediate",bytes_per_stream,scope,emit,historical=n<=2)
                    p["references"][str(n)]=summaries(refs)
                for noise in ("unrelated","competing"):
                    fresh()
                    scope={"split":s,"tag":"frozen","facts":2,"delay":8,"interference":noise}
                    refs=reference_rows(runtime,book["groups"][:1],2,8,noise,bytes_per_stream,scope,emit,historical=False)
                    p["references"]["8/"+noise]=summaries(refs)
                write_json(dest/f"{s}_references.json",p["references"])
            report["complete"]=True
        except TimeoutError:
            report["complete"]=False
            report["stopped"]="registered_time_budget"
    report["status"]=decision(report)
    report["resources_at_end"]=runtime.resources()
    report["predictions_sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
    write_json(dest/"summary.json",report)
    return report
