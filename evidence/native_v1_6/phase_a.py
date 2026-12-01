"""Frozen v1.5 reproduction and reference-aligned geometry. No access to later study panels."""
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "read_v1_5"
MANIFEST = "f8e92095c0515404155a17c76b23920571686f60051297e3c9ed806a954582f2"
STAGES = ("first", "pre", "post", "mix", "projected")
DOMAINS = ("familiar", "unseen")
ARMS = ("own", "swapped", "zero")
RANK_TOL = 1e-8
INVERSE_TOL = 1e-3
TIME_LIMIT = 400


def module(name):
    spec = importlib.util.spec_from_file_location("phase_a_v15_" + name, PRIOR / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_archive():
    data = (PRIOR / "archive_sha256.json").read_bytes()
    check(hashlib.sha256(data).hexdigest() == MANIFEST, "Unexpected v1.5 manifest")
    for name, digest in json.loads(data).items():
        check(Path(name).name == name and hashlib.sha256((PRIOR / name).read_bytes()).hexdigest() == digest,
              "v1.5 artifact hash mismatch: " + name)
    panel = json.loads((PRIOR / "panels.json").read_bytes())
    old = [json.loads(s) for s in (PRIOR / "writer_predictions.jsonl").read_bytes().splitlines()]
    index = {r["trial_id"]: r for r in old}
    check(len(index) == len(old) == 128 and len(panel["keyed"]) == 128, "Unexpected archive size")
    for r in panel["keyed"]:
        check(all(index[r["trial_id"]][k] == v for k, v in r.items()), "v1.5 panel mismatch")
    return panel, index


def historical_counts(old):
    counts = {}
    for rep in ("A", "B"):
        for domain in DOMAINS:
            group = [r for r in old.values() if (r["replicate"], r["domain"]) == (rep, domain)]
            check(len(group) == len({r["cue_id"] for r in group}) == 32, "Incomplete v1.5 stratum")
            out = {}
            for name in (*STAGES, "native", "intact"):
                for arm in (("own",) if name == "intact" else ARMS):
                    two = top = full = 0.
                    for r in group:
                        s = (r["intact"] if name == "intact" else r["native"]["ordinary_raw"][arm]
                             if name == "native" else r["stages"][name][arm])
                        m = (1 if r["lane"] == 0 else -1) * (s["a"] - s["b"])
                        two += (m > 0) + .5 * (m == 0)
                        top += int(s["c"] == r["cue_id"])
                        full += int(s.get("v") == r["cue_id"])
                    out[name + "/" + arm] = {"two_hits": two, "top32_hits": int(top),
                                              "full_hits": int(full) if name in ("native","intact") else None}
            counts[rep + "/" + domain] = out
    return counts


def factor(weight):
    w = weight.detach().double()
    check(w.ndim == 2 and torch.isfinite(w).all(), "Invalid output map")
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    check(s[0] > 0, "Zero output map")
    keep = s >= s[0] * INVERSE_TOL
    sq = s.square()
    probs = sq[sq > 0] / sq.sum()
    report = dict(shape=list(w.shape), singular_values=s.tolist(),
                  numerical_rank=int((s > s[0] * RANK_TOL).sum()), inverse_rank=int(keep.sum()),
                  rank_relative_cutoff=RANK_TOL, inverse_relative_cutoff=INVERSE_TOL,
                  energy_effective_rank=float((-(probs * probs.log()).sum()).exp()),
                  full_condition_2=float(s[0] / s[-1]) if s[-1] > 0 else None)
    return (u, s, vh, keep), report


def undo(z, center_y, center_x, factors):
    u, s, vh, keep = factors
    return center_x + ((z.double() - center_y) @ u[:, keep] / s[keep]) @ vh[keep]


def scatter(a, b):
    # Remove each prototype context's centroid to isolate class-correlated variation.
    a, b = a.double(), b.double()
    a, b = a - a.mean(0), b - b.mean(0)
    between, within = (a+b)/2, (a-b)/2
    gb, gw = between @ between.T, within @ within.T
    nb, nw = gb.diag().mean().item(), gw.diag().mean().item()
    receipt = dict(between_gram=gb.tolist(), within_gram=gw.tolist(),
                   between_trace=nb, within_trace=nw, between_over_within=nb/nw if nw>0 else None)
    return between, receipt


def geometry(refs, weight, factors):
    w = weight.detach().double()
    u, s, vh, keep = factors
    stage_scatter, means = {}, {}
    for name in STAGES:
        means[name], stage_scatter[name] = scatter(refs[0][name], refs[1][name])
    x, y = means["mix"], means["projected"]
    _, sx, basis = torch.linalg.svd(x, full_matrices=False)
    q = basis[sx > sx[0]*RANK_TOL].T
    check(q.shape[1]>0, "No enrolled cue variation")
    mapped = w @ q
    _, sm, _ = torch.linalg.svd(mapped, full_matrices=False)
    _, sy, by = torch.linalg.svd(y, full_matrices=False)
    qy = by[sy > sy[0]*RANK_TOL].T
    nlead = min(32, len(s))
    x_to_global = (vh[:nlead] @ q).square().sum() / q.shape[1]
    y_to_global = (u[:,:nlead].T @ qy).square().sum() / qy.shape[1]
    recoverable = (vh[keep] @ q).square().sum() / q.shape[1]
    # Cosine to the observed class-specific output shift; diagnostic of the linear hook.
    predicted = x @ w.T
    pair_cos = F.cosine_similarity(predicted,y,dim=1)
    return dict(reference_scatter=stage_scatter,
                reference_class_mean_singulars=sx.tolist(), output_class_mean_singulars=sy.tolist(),
                cue_basis_rank=q.shape[1], output_basis_rank=qy.shape[1],
                restricted_singular_values=sm.tolist(),
                restricted_gram=(mapped.T @ mapped).tolist(), global_leading_count=nlead,
                fraction_input_basis_in_leading_right=float(x_to_global),
                fraction_output_basis_in_leading_left=float(y_to_global),
                fraction_input_basis_retained_by_inverse=float(recoverable),
                class_mean_output_cosines=pair_cos.tolist(),
                class_mean_output_relative_error=float((y-predicted).norm() / y.norm())
                if y.norm() > 0 else None)


def score(x, reader):
    center, templates, scale = reader
    return (F.normalize(x.double()-center, dim=-1) @ templates.T) / scale


def metrics(scores, true, foil):
    n = len(true)
    ids = np.arange(n)
    margins = scores[ids,true] - scores[ids,foil]
    return np.stack((margins, (margins>0) + .5*(margins==0), scores.argmax(1)==true), axis=1)


def paired(matrix, draws):
    per_context = matrix.reshape(16,2,-1).mean(axis=1)
    ci = np.percentile(per_context[draws].mean(axis=1), (2.5,97.5), axis=0)
    return {k:dict(mean=float(m),ci95=q.tolist())
            for k,m,q in zip(("margin","two","top32"),per_context.mean(0),ci.T,strict=True)}


def replay_rows(rows):
    report = {}
    draws = np.random.default_rng(160501).integers(16, size=(20000,16))
    rng = np.random.default_rng(160503)
    perms = [rng.permutation(32) for _ in range(256)]
    for domain in DOMAINS:
        group = sorted((r for r in rows if r["domain"]==domain),key=lambda r:(r["context_id"],r["lane"]))
        check(len(group)==32 and len({r["context_id"] for r in group})==16, "Incomplete geometry contexts")
        base = min(r["cue_id"] for r in group)
        true = np.array([r["cue_id"]-base for r in group])
        check(sorted(true.tolist())==list(range(32)), "Incomplete enrolled geometry alphabet")
        foil = true[np.arange(32)^1]
        check(all(r["donor_trial_id"]==group[i^1]["trial_id"] for i,r in enumerate(group)), "Mismatched twins")
        groups = {}
        values = {}
        for name in group[0]["scores"]:
            for arm in ARMS:
                scores = np.array([r["scores"][name][arm] for r in group])
                check(scores.shape==(32,32) and np.isfinite(scores).all(), "Invalid archived candidate scores")
                actual = metrics(scores,true,foil)
                groups[name+"/"+arm] = paired(actual,draws)
                values[name,arm] = actual
                shuffled = metrics(np.roll(scores,1,axis=1),true,foil)
                groups[name+"/"+arm+"/cyclic"] = paired(shuffled,draws)
                groups[name+"/"+arm+"/own_labels_minus_cyclic"] = paired(actual-shuffled,draws)
                null = np.array([metrics(scores[:,p],true,foil).mean(0) for p in perms])
                groups[name+"/"+arm+"/label_permutation_null"] = dict(
                    mean=null.mean(0).tolist(),central95=np.percentile(null,(2.5,97.5),axis=0).T.tolist(),
                    ge_counts=(null>=actual.mean(0)).sum(0).tolist(),draws=len(perms))
            for other in ("swapped","zero"):
                groups[name+"/own-"+other] = paired(values[name,"own"]-values[name,other],draws)
        for a,b in (("mix","projected"),("inverse","projected"),("mix","inverse")):
            groups[a+"-"+b+"/own"] = paired(values[a,"own"]-values[b,"own"],draws)
        report[domain] = groups
    return report


def enroll(previous, channel, web, references, zero, weight, factors, elapsed):
    readers, records = {}, {}
    for domain in DOMAINS:
        selected = [r for r in references if r["replicate"]=="A" and r["domain"]==domain]
        ids = sorted({r["ref_id"] for r in selected})
        check(len(ids)==3 and len(selected)==96, "Expected three complete reference contexts")
        contexts = []
        for j,rid in enumerate(ids):
            elapsed()
            rows = sorted((r for r in selected if r["ref_id"]==rid),key=lambda r:r["cue_id"])
            start = previous.CUES["A",domain]
            check([r["cue_id"] for r in rows]==list(range(start,start+32)) and
                  all(r["role"]==("prototype" if j<2 else "calibration") for r in rows), "Reference assignment")
            hs,banks,_ = previous.old.history(web,torch.tensor([r["history"] for r in rows]))
            ref = channel.features(channel.capture_first(web,banks,zero["h"]))
            contexts.append({k:(hs["first"] if k=="first" else ref[k]) for k in STAGES})
            print(json.dumps(dict(stage="phase_a_reference_context",domain=domain,ref_id=rid)),flush=True)
        receipts = {}
        for k in STAGES:
            readers[domain,k], receipts[k] = previous.v11.reference_reader(*(c[k] for c in contexts))
        records[domain] = dict(ref_ids=ids, geometry=geometry(contexts,weight,factors), readers=receipts)
    return readers,records


def fresh_scores(rows, obs, zobs, first, choices, readers, factors):
    data = {k:{a:[None]*len(rows) for a in ARMS} for k in (*STAGES,"inverse")}
    inverse_err = [None]*len(rows)
    for (_,domain), idx in choices.groups.items():
        before, after = readers[domain,"mix"], readers[domain,"projected"]
        ix = torch.tensor(idx)
        source = {name:(first[ix] if name=="first" else obs[name][ix]) for name in STAGES}
        zero = {name:(torch.zeros_like(first[:1]) if name=="first" else zobs[name]) for name in STAGES}
        source["inverse"] = undo(source["projected"],after[0],before[0],factors)
        zero["inverse"] = undo(zero["projected"],after[0],before[0],factors)
        dif = (source["mix"].double()-before[0]).norm(dim=1)
        errors = (source["inverse"]-source["mix"].double()).norm(dim=1)
        for i,err,norm in zip(idx,errors.tolist(),dif.tolist(),strict=True):
            inverse_err[i] = dict(error_norm=err,centered_mix_norm=norm)
        for k in source:
            reader = before if k=="inverse" else readers[domain,k]
            own = score(source[k],reader).tolist()
            zs = score(zero[k],reader)[0].tolist()
            for j,i in enumerate(idx):
                check(idx[j^1]==(i^1), "Incomplete reciprocal domain")
                data[k]["own"][i],data[k]["swapped"][i],data[k]["zero"][i]=own[j],own[j^1],zs
    return [{k:{a:data[k][a][i] for a in ARMS} for k in data} for i in range(len(rows))],inverse_err


def compare(old, row):
    target = old[row["trial_id"]]
    labels = {}
    values = {}
    for k in STAGES:
        largest = 0.
        for arm in ARMS:
            a,b = row["scores"][k][arm],target["stages"][k][arm]["scores"]
            largest=max(largest,float(np.max(np.abs(np.subtract(a,b)))))
            labels[k+"/"+arm] = bool(np.argmax(a)==np.argmax(b))
        values[k]=largest
    for k in ("native","intact"):
        largest = 0.
        for arm in (ARMS if k=="native" else ("own",)):
            a = row[k][arm] if k=="native" else row[k]
            b = target["delays"]["frozen2"]["native"][arm] if k=="native" else target["intact"]
            largest=max(largest,float(np.max(np.abs(np.subtract(a["scores"],b["scores"])))))
            labels[k+"/"+arm] = a["c"]==b["c"] and a["v"]==b["v"]
        values[k]=largest
    scalar_error = max(abs(v-target["geometry"][arm][key])
                       for arm in ("donor","zero") for key,v in row["decomposition"][arm].items())
    return dict(all_winners_equal=all(labels.values()), winner_agreements=labels,
                max_abs_scores=values, max_abs_decomposition_scalar=scalar_error)


@torch.inference_mode()
def run(base, web, output_dir):
    """Execute only geometry rows from the immutable predecessor. Return a JSON-compatible receipt."""
    dest = Path(output_dir)
    check(dest.is_dir() and not any((dest/n).exists() for n in ("phase_a.json","geometry_predictions.jsonl")),
          "Fresh geometry output files required")
    start = perf_counter()
    def budget():
        if perf_counter()-start >= TIME_LIMIT:
            raise TimeoutError("Geometry phase time limit")
    panel,old = load_archive()
    previous,channel=module("run"),module("channel")
    weight=web.splices[0].read["output"].weight
    check(weight.shape==(2048,2048) and not weight.requires_grad
          and web.splices[0].read["output"].bias is None, "Unexpected frozen projection")
    original_state,original_metrics=web.packet_state,web.last_metrics
    try:
        factors,global_geometry=factor(weight)
        zero=channel.capture(web,torch.zeros_like(web.initial_packets)[None])
        zfeat=channel.features(zero)
        readers,reference=enroll(previous,channel,web,panel["references"],zero,weight,factors,budget)
        sealed=[r for r in panel["keyed"] if r["replicate"]=="A"]
        fresh=[]
        with (dest/"geometry_predictions.jsonl").open("x",encoding="utf-8",newline="\n") as sink:
            for j in range(0,len(sealed),32):
                budget()
                batch=sealed[j:j+32]
                choices=previous.Choices(batch)
                hist=torch.tensor([r["history"] for r in batch])
                hs,banks,_=previous.old.history(web,hist)
                cap=channel.capture(web,banks)
                obs=channel.features(cap)
                scores,err=fresh_scores(batch,obs,zfeat,hs["first"],choices,readers,factors)
                native=previous.ordinary_native(cap["logits"],zero["logits"],choices)
                q=torch.tensor([r["query"] for r in batch])
                intact=previous.head_records(previous.v1.raw_last(base,torch.cat((hist,q),dim=1)),choices)
                dec={}
                for arm,other in (("donor",previous.expanded(cap,indices=choices.twin)),("zero",zero)):
                    _,dec[arm]=channel.decompose(web,cap,other)
                block=[]
                for i,r in enumerate(batch):
                    row={k:r[k] for k in ("trial_id","replicate","context_id","domain","lane","cue_id","donor_trial_id")}
                    row.update(scores=scores[i],inverse_error=err[i],native=native[i],intact=intact[i],
                               decomposition={arm:rr[i] for arm,rr in dec.items()})
                    row["v15_comparison"]=compare(old,row)
                    block.append(row)
                previous.v12.flush_rows(sink,block)
                fresh.extend(block)
                print(json.dumps(dict(stage="phase_a_geometry_batch",rows=len(fresh),elapsed=perf_counter()-start)),flush=True)
        budget()
        discrepancies={k:max(r["v15_comparison"]["max_abs_scores"][k] for r in fresh)
                       for k in (*STAGES,"native","intact")}
        largest_geo=max(r["v15_comparison"]["max_abs_decomposition_scalar"] for r in fresh)
        matches=sum(r["v15_comparison"]["all_winners_equal"] for r in fresh)
        summary=dict(manifest_sha256=MANIFEST,history_archive=historical_counts(old),reference=reference,
                     global_geometry=global_geometry,observations=replay_rows(fresh),
                     replay=dict(fresh_lanes=len(fresh),all_winners_equal_lanes=matches,
                                 max_abs_scores=discrepancies,max_abs_geometry_scalar=largest_geo,
                                 passes_tolerance=matches==len(fresh) and max(discrepancies.values())<=1e-3 and largest_geo<=1e-6),
                     phase_limit_s=TIME_LIMIT,elapsed_s=perf_counter()-start)
        budget()
        previous.v12.dump_exclusive(dest/"phase_a.json",summary)
        return summary
    finally:
        web.packet_state,web.last_metrics=original_state,original_metrics


def verify(folder):
    """Recompute rank, restricted spectrum, scatter, historical comparison and all score summaries."""
    _,old=load_archive()
    rows=[json.loads(line) for line in (folder/"geometry_predictions.jsonl").read_bytes().splitlines()]
    doc=json.loads((folder/"phase_a.json").read_bytes())
    check(len(rows)==64 and {r["trial_id"] for r in rows}=={k for k,r in old.items() if r["replicate"]=="A"},
          "Geometry trial coverage")
    for r in rows:
        check(all(old[r["trial_id"]][k]==r[k] for k in ("replicate","context_id","domain","lane","cue_id","donor_trial_id")),
              "Geometry labels differ from historical manifest")
        check(compare(old,r)==r["v15_comparison"], "Fresh-to-archive comparison")
    check(historical_counts(old)==doc["history_archive"],"Historical stage recount")
    check(replay_rows(rows)==doc["observations"],"Paired geometry estimates or nulls")
    global_geo=doc["global_geometry"]
    s=np.array(global_geo["singular_values"])
    check(len(s)==min(global_geo["shape"]) and np.all(np.isfinite(s)) and np.all(s>=0) and
          np.all(s[:-1]>=s[1:]),"Global spectrum")
    check(global_geo["numerical_rank"]==int((s>s[0]*RANK_TOL).sum()) and
          global_geo["inverse_rank"]==int((s>=s[0]*INVERSE_TOL).sum()),"Global rank")
    for domain in DOMAINS:
        info=doc["reference"][domain]["geometry"]
        gram=np.array(info["restricted_gram"])
        sv=np.array(info["restricted_singular_values"])
        check(gram.shape==(len(sv),len(sv)) and np.allclose(np.linalg.eigvalsh(gram)[::-1],sv**2,
              rtol=1e-8,atol=1e-11),"Restricted spectrum")
        for scatter_fields in info["reference_scatter"].values():
            for k in ("between","within"):
                matrix=np.array(scatter_fields[k+"_gram"])
                check(matrix.shape==(32,32) and np.allclose(matrix,matrix.T) and
                      np.isclose(np.trace(matrix)/len(matrix),scatter_fields[k+"_trace"]),"Prototype scatter")
    return dict(archive_artifacts=8,geometry_rows=len(rows),global_singular_values=len(s),
                restricted_spectra=len(DOMAINS),paired_geometry_replay=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Offline geometry replay; no model or training")
    parser.add_argument("--verify-dir",type=Path,required=True)
    print(json.dumps(verify(parser.parse_args().verify_dir),indent=2))
