"""Native scoring and paired qualification. The frozen LM only sees the present query."""
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

V20 = Path(__file__).resolve().parent.parent / "associative-v2"
if str(V20) not in sys.path:
    sys.path.insert(0, str(V20))
from memory20 import Memory as OldMemory
from qualify20 import FeatureCache as CurrentChunks, history, truth

SEEDS = (201, 202)
BANKS = ("correct", "swapped", "zero", "none")
ROLES = ("selected", "warm", "selected_init", "v20", "v20_init")
DELAYS = (0, 2, 8, 32)
BS_SEED = 210901


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_time(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Qualification time ceiling reached")


def save(path, obj):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


@lru_cache(maxsize=12)
def bootstrap_weights(n):
    draws = np.random.default_rng(BS_SEED).integers(n, size=(10000, n))
    return np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1) / n


def paired(values):
    x = np.asarray(values, dtype=np.float64)
    require(x.ndim == 1 and x.size and np.isfinite(x).all(), "Invalid group vector")
    boot = (bootstrap_weights(len(x)) * x).sum(axis=1)
    return {"mean":float(x.mean()), "ci95":np.quantile(boot, [.025, .975]).tolist()}


class FeatureCache(CurrentChunks):
    """Offline current-chunk encodings and derived disabled-head receipts, scoped to one split."""
    def __init__(self, runtime):
        super().__init__(runtime)
        self.disabled = {}


def native_score(z, candidates, target):
    """Archive exact full-vocabulary decisions with a deterministic lowest-ID tie break."""
    require(z.ndim == 1 and 0 <= target < len(z), "Invalid native output")
    require(len(candidates) == len(set(candidates)) == 32 and target in candidates, "Invalid candidates")
    require(bool(torch.isfinite(z).all()), "Nonfinite native logits")
    y = z[target]
    # First index among equal logits for winner, foil, and rank.
    first = int(z.argmax())
    if first != target:
        rival = first
    else:
        excluded = z.clone()
        excluded[target] = -float("inf")
        rival = int(excluded.argmax())
    rank = 1 + int((z > y).sum()) + int((z[:target] == y).sum())
    subset = z[candidates]
    return {"winner":first, "rank":rank, "rival":rival, "rival_logit":float(z[rival]),
            "full_margin":float(y)-float(z[rival]), "target_logit":float(y),
            "restricted_winner":int(candidates[int(subset.argmax())]),
            "candidate_logits":subset.tolist(), "log_partition":float(torch.logsumexp(z, 0)),
            "vocab_size":len(z)}


def field(score, name, row):
    if name == "full":
        return int(score["winner"] == row["target"])
    if name == "restricted":
        return int(score["restricted_winner"] == row["target"])
    if name == "nll":
        return score["log_partition"] - score["target_logit"]
    if name == "cue_margin":
        return score["target_logit"] - score["candidate_logits"][row["candidates"].index(row["foil"])]
    return score[name]


def summarize(rows):
    require(bool(rows), "Empty cell")
    groups = sorted({r["group"] for r in rows})
    vals = defaultdict(lambda: defaultdict(list))
    contrasts = defaultdict(dict)
    for r in rows:
        g = r["group"]
        for bank, score in r["scores"].items():
            for metric in ("full", "restricted", "nll", "rank", "full_margin", "cue_margin"):
                vals[bank, metric][g].append(field(score, metric, r))
        correct = r["scores"]["correct"]
        ix = r["candidates"].index
        gap = correct["candidate_logits"][ix(r["v0"])] - correct["candidate_logits"][ix(r["v1"])]
        aq = r["assignment"], r["query"]
        require(aq not in contrasts[g], "Duplicate response")
        contrasts[g][aq] = (gap, int(correct["winner"] == r["target"]))
    def avg(key):
        return np.array([np.mean(vals[key][g]) for g in groups])
    banks = {bank:{m:paired(avg((bank,m))) for m in ("full","restricted","nll","rank","full_margin","cue_margin")}
             for bank in BANKS}
    gains = {b+"_"+m:paired(avg(("correct",m))-avg((b,m))) for b in BANKS[1:]
             for m in ("full","restricted","full_margin","cue_margin")}
    D = joint = four = reciprocal = None
    if rows[0]["facts"] == 2:
        drows = [contrasts[g] for g in groups]
        D = paired([(v[0,0][0]-v[1,0][0]-v[0,1][0]+v[1,1][0])/4 for v in drows])
        joint = paired([np.mean([v[a,0][1]*v[a,1][1] for a in (0,1)]) for v in drows])
        four = paired([np.prod([p[1] for p in v.values()]) for v in drows])
        reciprocal = paired([np.mean([v[0,q][1]*v[1,q][1] for q in (0,1)]) for v in drows])
    own = banks["correct"]
    stage = {}
    for metric in ("rank","full_margin","nll"):
        observations = [field(r["scores"]["correct"], metric, r) for r in rows]
        stage[metric] = np.quantile(observations, [0,.1,.25,.5,.75,.9,1]).tolist()
    return {"groups":groups, "trials":len(rows), "own_full":own["full"], "own_restricted":own["restricted"],
            "own_nll":own["nll"], "own_full_margin":own["full_margin"], "banks":banks, "gains":gains,
            "group_full":avg(("correct","full")).tolist(), "group_nll":avg(("correct","nll")).tolist(),
            "group_margin":avg(("correct","full_margin")).tolist(), "D":D, "joint":joint, "all_four":four,
            "both_assignments_same_key":reciprocal, "quantiles_0_10_25_50_75_90_100":stage}


def trace_histories(model, groups, facts, delay, interference, cache):
    pairs = [(g,a) for g in groups for a in (0,1)]
    histories = [history(g,a,facts,delay,interference) for g,a in pairs]
    state = model.initial(len(pairs))
    steps = []
    for tokens in zip(*histories, strict=True):
        feat = cache(tokens, storage=True)
        previous = state
        state, trace = model.write_traced(state, feat.key, feat.value, feat.context)
        trace = dict(trace)
        trace["anchor"] = feat.value
        if model.writer == "ridge62":
            p = previous[:,model.width:]
            k = trace["key"]
            trace["denominator"] = 1 + trace["beta"].reshape(-1) * torch.einsum("bi,bij,bj->b",k,p,k)
        steps.append(trace)
    require(torch.isfinite(state).all().item(), "Nonfinite memory")
    diag = None
    if model.writer == "ridge62":
        p = state[:,model.width:].double()
        eigen = torch.linalg.eigvalsh((p+p.transpose(1,2))*.5)
        diag = (eigen[:,0], eigen[:,-1], (p-p.transpose(1,2)).abs().amax(dim=(1,2)))
    return state, steps, diag


def diagnostic(model, state, steps, diag, i, fact_pos, u):
    keys = torch.stack([x["key"][i] for x in steps])
    alphas = torch.stack([x["alpha"].reshape(-1)[i] for x in steps]).double()
    later = keys[fact_pos+1:]
    raw = state[i,:model.width] @ u
    anchor = steps[fact_pos]["anchor"][i]
    result = {"cap_product_applicable":model.writer.startswith("additive"),
              "fact_step":fact_pos, "alphas":alphas.tolist(),
              "later_log_cap_product":float(alphas[fact_pos+1:].log().sum()),
              "cap_product":float(alphas[fact_pos+1:].prod()),
              "betas":[float(x["beta"].reshape(-1)[i]) for x in steps],
              "local_scales":[float(x["local_scale"].reshape(-1)[i]) for x in steps],
              "later_abs_overlap_target_key":(later @ keys[fact_pos]).abs().tolist(),
              "abs_overlap_query":(keys @ u).abs().tolist(), "read_norm":float(raw.norm()),
              "read_anchor_cosine":float(torch.nn.functional.cosine_similarity(raw,anchor,dim=0)),
              "state_norm":float(state[i,:model.width].norm())}
    if diag is not None:
        result["ridge"] = {"min_eigenvalue":float(diag[0][i]),"max_eigenvalue":float(diag[1][i]),
                           "max_asymmetry":float(diag[2][i]),
                           "denominators":[float(x["denominator"][i]) for x in steps]}
    return result


def score_model(runtime, model, book, groups, facts, delay, interference, cache, deadline):
    # Two distinct recipient banks are really forwarded. The counterpart's identical query lets
    # its native logits also be scored for the swapped intervention at the fixed recipient target.
    for start in range(0,len(groups),8):
        check_time(deadline)
        part = groups[start:start+8]
        state, steps, diag = trace_histories(model,part,facts,delay,interference,cache)
        size = state[0].numel()*state.element_size()
        require(size == model.bytes_per_stream and size <= 524288, "Unaccounted persistent state")
        for q in range(facts):
            tokens = [g["questions"][q] for g in part]
            feature = cache(tokens)
            encoded_key = feature.key.repeat_interleave(2, dim=0)
            reset = feature.context.repeat_interleave(2, dim=0)
            z = model.query(state, encoded_key, reset)
            z0 = model.query(model.initial(len(part)), feature.key, feature.context)
            zeros_equal = torch.equal(z0, feature.context)
            disabled_rows = []
            for j,g in enumerate(part):
                cache_key = (tuple(tokens[j]), tuple(g["candidates"]), tuple(g["values"][:2]))
                disabled_rows.append(cache_key)
            missing = [j for j,k in enumerate(disabled_rows) if k not in cache.disabled]
            if missing:
                base = runtime.head(feature.context[missing])
                for b,j in enumerate(missing):
                    g = part[j]
                    cache.disabled[disabled_rows[j]] = {
                        y:native_score(base[b],g["candidates"],y) for y in g["values"][:2]}
            logits = runtime.head(z)
            zero_logits = None if zeros_equal else runtime.head(z0)
            addrs = model.address(feature.key,read=True)
            for j,g in enumerate(part):
                order = [k for k in g["order"] if k < facts]
                for a in (0,1):
                    y,foil = truth(g,a,q)
                    none = cache.disabled[disabled_rows[j]][y]
                    scores = {"correct":native_score(logits[2*j+a],g["candidates"],y),
                              "swapped":native_score(logits[2*j+1-a],g["candidates"],y),
                              "zero":none if zeros_equal else native_score(zero_logits[j],g["candidates"],y),
                              "none":none}
                    yield {"group":g["group"], "assignment":a, "query":q, "target":y, "foil":foil,
                           "v0":g["values"][0], "v1":g["values"][1], "candidates":g["candidates"],
                           "state_bytes":size, "zero_matches_disabled_residual":zeros_equal, "scores":scores,
                           "writer":model.writer, "readout":model.readout,
                           "storage":diagnostic(model,state,steps,diag,2*j+a,order.index(q),addrs[j])}


@torch.no_grad()
def evaluate(runtime, models, book, emit, *, facts=1, delay=0, interference="immediate", cache=None,
             group_limit=None, deadline=None, tag="dev"):
    require(facts in (1,2) and delay in DELAYS and (interference=="immediate")==(delay==0),
            "Unregistered evaluation")
    cache = cache if cache is not None else FeatureCache(runtime)
    groups = book["groups"][:group_limit]
    require(groups and len({x["group"] for x in groups}) == len(groups), "Missing or duplicate groups")
    cells = {}
    for name, model in models.items():
        t = time.monotonic()
        model.eval()
        rows = []
        for row in score_model(runtime,model,book,groups,facts,delay,interference,cache,deadline):
            record = {"type":"trial","tag":tag,"model":name,"split":book["split"],"facts":facts,
                      "delay":delay,"interference":interference,**row}
            emit(record)
            rows.append(record)
        cells[name] = summarize(rows)
        emit({"type":"timing","tag":tag,"model":name,"split":book["split"],"facts":facts,"delay":delay,
              "interference":interference,"seconds":time.monotonic()-t,"trials":len(rows),
              "state_bytes":rows[0]["state_bytes"],"scope":"shared identical current-chunk encodings"})
    return cells


@torch.no_grad()
def language(runtime, models, book, emit, *, cache=None, deadline=None, tag="dev"):
    prompts = book["language"]
    require(len(prompts) == 32, "Expected 32 registered language prompts")
    cache = cache if cache is not None else FeatureCache(runtime)
    ids = [p["ids"] for p in prompts]
    active = cache([x[:-1] for x in ids])
    base = runtime.head(active.context)
    target = [x[-1] for x in ids]
    groups = book["groups"]
    histories = [history(groups[i%len(groups)],0,2,0,"immediate") for i in range(len(prompts))]
    result = {}
    for name,model in models.items():
        check_time(deadline)
        state = model.initial(len(ids))
        for chunks in zip(*histories,strict=True):
            feat = cache(chunks,storage=True)
            state = model.write(state,feat.key,feat.value,feat.context)
        outcomes = {}
        for bank,S in (("zero",model.initial(len(ids))),("carried",state)):
            residual = model.query(S,active.key,active.context)
            z = base if torch.equal(residual,active.context) else runtime.head(residual)
            loss = []
            for i,y in enumerate(target):
                base_logit, logit = float(base[i,y]), float(z[i,y])
                base_Z, Z = float(base[i].logsumexp(0)), float(z[i].logsumexp(0))
                loss.append((Z-logit)-(base_Z-base_logit))
                emit({"type":"language","tag":tag,"split":book["split"],"model":name,"bank":bank,"item":i,
                      "target":y,"winner":int(z[i].argmax()),"base_winner":int(base[i].argmax()),
                      "target_logit":logit,"log_partition":Z,"base_target_logit":base_logit,
                      "base_log_partition":base_Z})
            outcomes[bank] = paired(loss)
        outcomes["pass"] = all(outcomes[k]["ci95"][1] <= .25 for k in ("zero","carried"))
        result[name] = outcomes
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def models_from_paths(checkpoints, old_checkpoints):
    from memory21 import Memory
    models, receipts = {}, {}
    for seed in SEEDS:
        def take(mapping):
            return Path(mapping[seed] if seed in mapping else mapping[str(seed)])
        new, old = take(checkpoints), take(old_checkpoints)
        fitted, previous = Memory.load(new), OldMemory.load(old)
        require(fitted.seed == previous.seed == seed and previous.kind == "additive-gated", "Checkpoint pairing")
        require(fitted.width == previous.width == 2048 and previous.key_dim == 64, "Native architecture")
        init = OldMemory(previous.width, previous.kind, seed, previous.key_dim, previous.rank)
        repaired = fitted.writer, fitted.readout
        models.update({f"selected.{seed}":fitted, f"warm.{seed}":Memory.from_v20(previous,*repaired),
                       f"selected_init.{seed}":Memory.from_v20(init,*repaired),
                       f"v20.{seed}":Memory.from_v20(previous,"additive64","original"),
                       f"v20_init.{seed}":Memory.from_v20(init,"additive64","original")})
        receipts[str(seed)] = {"selected_sha256":digest(new),"v20_sha256":digest(old),
                               "writer":fitted.writer,"readout":fitted.readout}
    return models, receipts


def model_fingerprint(model):
    h = hashlib.sha256()
    h.update(str((model.writer,model.readout,model.width,model.rank,model.key_dim)).encode())
    for key,v in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def reference(runtime, book, facts, delay, interference, emit, state_bytes, deadline):
    groups = book["groups"][:1 if delay else 4]
    rows = []
    for g in groups:
        check_time(deadline)
        lanes = [(a,q) for a in (0,1) for q in range(facts)]
        histories = [history(g,a,facts,delay,interference) for a,q in lanes]
        queries = [g["questions"][q] for a,q in lanes]
        # Use the exact candidate's retained-state allowance. Both arms operate on ordinary history.
        start = time.monotonic()
        logits = runtime.history_controls(histories,queries,state_bytes)
        require(set(logits) == {"intact","replay"}, "Missing ordinary comparators")
        emit({"type":"reference_timing","split":book["split"],"group":g["group"],"facts":facts,
              "delay":delay,"interference":interference,"state_bytes":state_bytes,
              "seconds":time.monotonic()-start,"trials":len(lanes)})
        for i,(a,q) in enumerate(lanes):
            y,foil = truth(g,a,q)
            r = {"type":"reference","split":book["split"],"facts":facts,"delay":delay,"interference":interference,
                 "group":g["group"],"assignment":a,"query":q,"target":y,"foil":foil,"candidates":g["candidates"],
                 "state_bytes":state_bytes,"scores":{k:native_score(v[i],g["candidates"],y) for k,v in logits.items()}}
            emit(r)
            rows.append(r)
    return {k:{"hits":sum(r["scores"][k]["winner"]==r["target"] for r in rows),"n":len(rows)} for k in logits}


def cell_id(facts, delay, interference):
    return f"{facts}/{delay}/{interference}"


def evaluate_gates(panel, seed):
    name = "selected."+str(seed)
    by_cell = {}
    for ident, models in panel["cells"].items():
        facts,delay,noise = ident.split("/")
        cell = models[name]
        base = panel["cells"][cell_id(int(facts),0,"immediate")][name]
        require(base["groups"] == cell["groups"], "Retention must preserve paired groups")
        retention = paired(np.asarray(cell["group_full"])-.8*np.asarray(base["group_full"])) if int(delay) else None
        binding = int(facts)==1 or (cell["joint"]["mean"] >= .80 and cell["D"]["ci95"][0]>0)
        gains = all(cell["gains"][bank+"_full"]["ci95"][0]>0 for bank in ("swapped","zero"))
        accuracy = cell["own_full"]["mean"] >= (.65 if int(delay) else .80)
        retains = retention is None or retention["ci95"][0] >= -1e-12
        by_cell[ident] = {"paired_retention":retention,"accuracy_pass":accuracy,"binding_pass":binding,
                          "bank_specific_pass":gains,"retention_pass":retains,
                          "pass":bool(accuracy and binding and gains and retains)}
    language_pass = panel["language"][name]["pass"]
    return {"cells":by_cell,"language_pass":language_pass,
            "pass":bool(len(by_cell)==14 and all(x["pass"] for x in by_cell.values()) and language_pass)}


def training_contrasts(models):
    result = {}
    for seed in SEEDS:
        own = models[f"selected.{seed}"]
        result[str(seed)] = {}
        for role in ROLES[1:]:
            other = models[f"{role}.{seed}"]
            require(own["groups"] == other["groups"], "Comparator pairing")
            result[str(seed)][role] = {metric:paired(np.asarray(own[key])-np.asarray(other[key]))
                                       for metric,key in (("full","group_full"),("nll","group_nll"),("full_margin","group_margin"))}
    return result


@torch.no_grad()
def qualify(runtime, panels, checkpoints, old_checkpoints, dest, deadline):
    """One-shot fixed qualification. Published checkpoints and lock/deadline are verified by caller."""
    require(panels["reset_receipt"]["status"]=="PASS", "True-reset controls must pass")
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    models, provenance = models_from_paths(checkpoints,old_checkpoints)
    buckets, canonical = {}, {}
    for label,model in models.items():
        fingerprint = model_fingerprint(model)
        canonical[label] = buckets.setdefault(fingerprint,label)
    chosen = {k:v.eval() for k,v in models.items() if canonical[k]==k}
    result = {"schema":1,"status":"INCOMPLETE","reset_receipt":panels["reset_receipt"],
              "provenance":provenance,"identical_models":canonical,"panels":{}}
    start = time.monotonic()
    out_cells = out/"cells"
    out_cells.mkdir(exist_ok=False)
    path = out/"qualification.jsonl.gz"
    limit = min(start+9000,deadline) - 25
    caches = {s:FeatureCache(runtime) for s in ("A","B")}
    for s in caches:
        book = panels[s]
        require(book["split"]==s and len(book["groups"])==24 and len(book["language"])==32, "Incorrect sealed panel size")
        result["panels"][s] = {"cells":{},"references":{},"training_contrasts":{}}
    conditions = [(s,n,d,noise) for d in DELAYS for s in ("A","B")
                  for noise in (("immediate",) if d==0 else ("unrelated","competing")) for n in (1,2)]
    budget_bytes = models["selected.201"].bytes_per_stream
    require(budget_bytes == models["selected.202"].bytes_per_stream, "Shared candidate required")
    with gzip.open(path,"xt",compresslevel=1,encoding="utf8",newline="\n") as stream:
        def emit(r):
            stream.write(json.dumps(r, allow_nan=False, separators=(",",":"))+"\n")
        def emit_aliased(r):
            emit(r)
            if r["type"] in ("trial","language"):
                for label,primary in canonical.items():
                    if label!=primary and primary==r["model"]:
                        emit({**r,"model":label,"identical_model_source":primary})
        def expanded(by_label):
            return {label:by_label[primary] for label,primary in canonical.items()}
        try:
            # Both panels' primary responses precede delays. Full-history replay is last.
            for s,n,d,noise in conditions:
                ident = cell_id(n,d,noise)
                panel = result["panels"][s]
                cells = evaluate(runtime,chosen,panels[s],emit_aliased,facts=n,delay=d,interference=noise,
                                 cache=caches[s],deadline=limit,tag="sealed")
                panel["cells"][ident] = expanded(cells)
                panel["training_contrasts"][ident] = training_contrasts(panel["cells"][ident])
                stream.flush()
                save(out_cells/f"{s}_{n}_{d}_{noise}.json",panel["cells"][ident])
            for s in caches:
                panel = result["panels"][s]
                panel["language"] = expanded(language(runtime,chosen,panels[s],emit_aliased,cache=caches[s],
                                                       deadline=limit,tag="sealed"))
                stream.flush()
                save(out_cells/f"{s}_language.json",panel["language"])
            for s,n,d,noise in conditions:
                ident = cell_id(n,d,noise)
                observation = reference(runtime,panels[s],n,d,noise,emit,budget_bytes,limit)
                result["panels"][s]["references"][ident] = observation
                stream.flush()
                save(out_cells/f"{s}_ref_{n}_{d}_{noise}.json",observation)
            for p in result["panels"].values():
                p["gates"] = {str(seed):evaluate_gates(p,seed) for seed in SEEDS}
            result["status"] = "FULL" if all(p["gates"][str(seed)]["pass"] for p in result["panels"].values()
                                             for seed in SEEDS) else "HOLD"
        except TimeoutError:
            result["status"] = "INCOMPLETE"
            result["reason"] = "Qualification time ceiling reached. See completed cells and individual observations."
    result["wall_seconds"] = time.monotonic()-start
    result["runtime_resources"] = runtime.resources()
    result["raw_sha256"] = digest(path)
    save(out/"summary.json", result)
    return result
