"""Instrument frozen local Qwen on sealed histories and fixed singleton queries."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "first_writer_v1_3" / "run.py"
V13_SHA = "7bf0840493c537ad2fba00b196171417d1287c406ede75795d7df8fa20f56edf"
if hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != V13_SHA:
    raise ValueError("Unexpected v1.3 capture and loader source")
spec = importlib.util.spec_from_file_location("transport_previous_writer", SOURCE)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
v12, v11, v1 = prior.v12, prior.v11, prior.v1
torch, require = prior.torch, prior.require
START = {("A", "familiar"): 0, ("B", "familiar"): 0,
         ("A", "unseen"): 32768, ("B", "unseen"): 32800}
SITES = (1, 3, 5)
HISTORY = ("first", "bank1", "bank2", "bank3", "bank4", "bank5")
QUERY = tuple(f"{prefix}{s}" for s in SITES for prefix in ("inj","res"))
STAGES = HISTORY + QUERY


def unit(vectors):
    norms = vectors.norm(dim=-1)
    require(torch.isfinite(norms).all() and (norms > 0).all(), "Undefined or nonfinite diagnostic direction")
    return vectors / norms.unsqueeze(-1)


def history(web, ids):
    """Capture each real bank at the last history prefix, separately checking each deposited row."""
    seen, partial, trace, handles = {}, {}, {}, []
    accumulated = carried = first_sum = None

    def record(site, field):
        def hook(_, args, output):
            require((site,field) not in partial, "Repeated history projection")
            partial[site,field] = output[:, -1].detach().clone()
        return hook

    def observe(site):
        def hook(splice, args, output):
            nonlocal accumulated, carried, first_sum
            previous = args[1][:, -1]
            actual = output[1][:, -1]
            deposit = v12.capped_deposit(partial.pop((site, "address")), partial.pop((site, "value")),
                                         splice.temperature, splice.top_k)
            local = .9 * previous + .1 * deposit
            if site == 1:
                accumulated = previous
                if hasattr(web, "initial_packets"):
                    require(torch.equal(previous, web.initial_packets.expand_as(previous)), "Unexpected seeded state")
                first_sum = deposit.sum(dim=1)
                seen["first"] = unit(first_sum)
            accumulated = .9 * accumulated + .1 * deposit
            local_error = (actual - local).abs().flatten(1).amax(1)
            path_error = (actual - accumulated).abs().flatten(1).amax(1)
            require(torch.allclose(actual,local,rtol=1e-6,atol=1e-7) and
                    torch.allclose(actual,accumulated,rtol=1e-6,atol=1e-7), "Frozen writer recurrence mismatch")
            pooled = actual.sum(dim=1)
            seen[f"bank{site}"] = unit(pooled)
            contribution = (.1 * .9**(site-1)) * first_sum
            trace[str(site)] = dict(bank_sum_norm=pooled.norm(dim=1), first_contribution_norm=contribution.norm(dim=1),
                                    remainder_norm=(pooled-contribution).norm(dim=1),
                                    cosine_to_first=(seen[f"bank{site}"].double()*seen["first"].double()).sum(1),
                                    deposit_sum_norm=deposit.sum(dim=1).norm(dim=1),
                                    local_recurrence_max_abs=local_error, path_recurrence_max_abs=path_error)
            if site == 5:
                carried = actual.detach().clone()
        return hook

    try:
        require(len(web.splices)==5, "Expected five write updates")
        for site, splice in enumerate(web.splices,1):
            for field in ("address","value"):
                handles.append(splice.write[field].register_forward_hook(record(site,field)))
            handles.append(splice.register_forward_hook(observe(site)))
        web.reset_state()
        web(ids)
    finally:
        for handle in handles:
            handle.remove()
    require(set(seen)==set(HISTORY) and not partial and torch.equal(carried, web.packet_state),
            "Fifth bank differs from committed state")
    per_lane = [{s:{k:float(x[i]) for k,x in values.items()} for s,values in trace.items()} for i in range(len(ids))]
    return seen, carried, per_lane


def features(history_observations, captured):
    return {**history_observations, **{f"res{s}":captured["post"][s] for s in SITES},
            **{f"inj{s}":captured["injection"][s] for s in SITES}}


def slice_capture(cap, indices):
    return {k:({site:x[indices] for site,x in v.items()} if isinstance(v,dict) else v[indices])
            for k,v in cap.items()}


def pack_fidelity(by_site, i):
    return {str(s):{key:by_site[s][key][i].tolist() for key in ("clamp_delta","pred_delta","natural_delta")}
            for s in SITES}


def run_references(web, refs, zero, trans, digest):
    """Only reference rows enter this function. The third context is held out of Jacobian fitting."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in refs:
        groups[row["replicate"],row["domain"]][row["ref_id"]].append(row)
    require(set(groups)==set(START),"Missing reference domain")
    receipts, validation, fit_log, models, readers = [], [], [], {}, {}
    for rep in ("A","B"):
        posts = {s:[] for s in SITES}
        centers, center_posts = {}, {}
        held = []
        for domain in ("familiar","unseen"):
            group = rep,domain
            matrices = []
            tick = perf_counter()
            for j,(rid,rows) in enumerate(sorted(groups[group].items())):
                rows = sorted(rows,key=lambda r:r["cue_id"])
                require([r["cue_id"] for r in rows]==list(range(START[group],START[group]+32))
                        and all(r["role"]==("prototype" if j<2 else "calibration") for r in rows),
                        "Reference coverage or roles differ")
                hs, banks, _ = history(web,torch.tensor([r["history"] for r in rows]))
                cap = trans.capture(web,banks)
                matrices.append((rid,rows[0]["role"],features(hs,cap)))
                if j < 2:
                    for s in SITES:
                        posts[s].append(cap["post"][s].clone())
                    if (j,domain) in ((0,"familiar"),(1,"unseen")):
                        centers[j] = banks[:1].clone()
                        center_posts[j] = {s:cap["post"][s][:1].clone() for s in SITES}
                else:
                    held.append((rows[:4],banks[:4].clone(),slice_capture(cap,torch.arange(4))))
                del cap,banks
            require(len(matrices)==3,"Expected two prototype contexts and one scale context")
            for stage in STAGES:
                raw = [m[2][stage] for m in matrices]
                readers[group,stage], receipt = v11.reference_reader(*raw)
                receipts.append(dict(replicate=rep,domain=domain,stage=stage,feature_width=raw[0].shape[-1],
                                     references=[dict(ref_id=r,role=role,feature_sha256=v11.tensor_digest(x))
                                                 for (r,role,_),x in zip(matrices,raw,strict=True)],**receipt))
            v1.report("reference_observations",tick,replicate=rep,domain=domain,streams=96)
        require(set(centers)=={0,1} and len(held)==2,"Fit center or validation group missing")
        tick = perf_counter()
        fitted, records = trans.fit(web,zero,{s:torch.cat(posts[s]) for s in SITES},
                                    torch.cat([centers[j] for j in (0,1)]),
                                    {s:torch.cat([center_posts[j][s] for j in (0,1)]) for s in SITES})
        models[rep] = fitted
        fit_log.append(dict(replicate=rep,sites=records,
                            factor_bytes=sum(x.numel()*x.element_size() for s in SITES for x in fitted[s])))
        v1.report("transport_fit",tick,replicate=rep,sites=list(SITES))
        for rows,banks,cap in held:
            tick = perf_counter()
            starts = torch.tensor([START[rep, r["domain"]] for r in rows])
            result = trans.validation(web,banks,cap,zero,fitted,starts)
            for i,row in enumerate(rows):
                validation.append(dict(replicate=rep,domain=row["domain"],ref_id=row["ref_id"],cue_id=row["cue_id"],
                                       fidelity=pack_fidelity(result,i)))
            v1.report("transport_calibration_validation",tick,replicate=rep,domain=rows[0]["domain"],streams=len(rows))
    receipt = dict(panel_sha256=digest,frozen_v13_source_sha256=V13_SHA,reference_streams=len(refs),
                   scale_floor=v11.SCALE_FLOOR,readers=receipts,transport=fit_log,validation=validation)
    return readers,models,receipt


class Choices(v11.Choices):
    def __init__(self, rows):
        self.rows, self.groups = rows,defaultdict(list)
        starts,pairs = [],[]
        for i,row in enumerate(rows):
            twin = rows[i^1]
            group = row["replicate"],row["domain"]
            require(row["lane"]==i%2 and row["donor_trial_id"]==twin["trial_id"] and
                    (group,row["context_id"])==((twin["replicate"],twin["domain"]),twin["context_id"]) and
                    row["cue_id"]!=twin["cue_id"] and row["query"]==[100], "Invalid fixed-query twin")
            self.groups[group].append(i)
            starts.append(START[group])
            pairs.append((rows[i-i%2]["cue_id"],rows[i-i%2+1]["cue_id"]))
        self.starts = torch.tensor(starts)
        self.candidates = self.starts[:,None]+torch.arange(32)
        self.pair_indices = torch.tensor(pairs)-self.starts[:,None]
        require(((self.pair_indices>=0)&(self.pair_indices<32)).all(),"Cue outside domain")


def score_reader(feature,zfeature,stage,readers,choices):
    n=len(feature)
    scores,zero = (torch.empty((n,32),dtype=torch.float64) for _ in range(2))
    for group,ind in choices.groups.items():
        center,templates,scale = readers[group,stage]
        for item,out in ((feature[ind],scores),(zfeature,zero)):
            vec = torch.nn.functional.normalize(item.double()-center,dim=1)
            out[ind] = (vec@templates.T)/scale
    d = (feature[::2]-feature[1::2]).norm(dim=1).repeat_interleave(2).tolist()
    return [dict(D=distance,**row) for distance,row in
            zip(d,v12.paired_records(scores,zero,choices),strict=True)]


def full_scores(short,choices):
    logits=short["restricted_logits"].expand(len(choices.rows),-1)
    winners=short["full_winner"].expand(len(choices.rows)).tolist()
    records=choices.records(logits,full=False)
    for row,v,values in zip(records,winners,logits.tolist(),strict=True):
        row.update(v=int(v),scores=values)
    return records


def full_raw(logits,choices):
    logits=logits.expand(len(choices.rows),-1)
    return full_scores(dict(restricted_logits=logits.gather(1,choices.candidates),full_winner=logits.argmax(1)),choices)


def interventions(own,zero):
    return [dict(own=r,swapped=own[i^1],zero=zero[i]) for i,r in enumerate(own)]


def zero_batch_control(web, singleton, trans):
    n = 32
    repeated = trans.capture(web, torch.zeros_like(web.initial_packets)[None].expand(n, -1, -1))
    delta = repeated["logits"].double() - singleton["logits"].double()
    alphabets = {}
    for start in sorted(set(START.values())):
        columns = slice(start, start+32)
        errors = delta[:,columns]
        winners = repeated["logits"][:,columns].argmax(1)
        anchor = singleton["logits"][:,columns].argmax(1)
        alphabets[str(start)] = dict(rms=float(errors.square().mean().sqrt()),max_abs=float(errors.abs().max()),
                                     winner_agreement_count=int((winners==anchor).sum()))
    sites = {str(s):{f"{k}_max_abs":float((repeated[k][s]-singleton[k][s]).abs().max())
                     for k in ("injection","post")} for s in SITES}
    return dict(lanes=n, full_max_abs=float(delta.abs().max()), full_rms=float(delta.square().mean().sqrt()),
                full_winner_agreement_count=int((repeated["logits"].argmax(1)==singleton["logits"].argmax(1)).sum()),
                candidates=alphabets, sites=sites)


def run_keyed(base,web,panel,digest,dest,trans):
    tick=perf_counter()
    zero=trans.capture(web,torch.zeros_like(web.initial_packets)[None])
    numeric_control=zero_batch_control(web,zero,trans)
    v1.report("identical_zero_batch_control",tick,lanes=32)
    readers,models,receipt=run_references(web,panel["references"],zero,trans,digest)
    receipt["zero_batch_control"]=numeric_control
    v12.dump_exclusive(dest/"calibration.json",receipt)
    v1.report("calibration_sealed",tick,readers=len(readers),validation_lanes=len(receipt["validation"]))
    reset=v1.raw_last(base,torch.tensor([[100]]))
    mirrored=set()
    with (dest/"writer_predictions.jsonl").open("x",encoding="utf-8",newline="\n") as sink:
        for start in range(0,len(panel["keyed"]),32):
            rows=panel["keyed"][start:start+32]
            choices=Choices(rows)
            rep=rows[0]["replicate"]
            require(all(r["replicate"]==rep for r in rows),"Mixed replication batch")
            ids=torch.tensor([r["history"] for r in rows])
            query=torch.tensor([r["query"] for r in rows])
            tick=perf_counter()
            hs,banks,trace=history(web,ids)
            own=trans.capture(web,banks)
            obs=features(hs,own)
            v1.report("history_and_query",tick,replicate=rep,rows=len(rows),first_row=start)
            if rep not in mirrored:
                tick=perf_counter()
                reversed_logits=trans.capture(web,banks[[1,0]])["logits"]
                expected=own["logits"][[1,0]]
                err=(reversed_logits-expected).abs().max().item()
                candidates=choices.candidates[[1,0]]
                c_ok=torch.equal(expected.gather(1,candidates).argmax(1),reversed_logits.gather(1,candidates).argmax(1))
                v_ok=torch.equal(expected.argmax(1),reversed_logits.argmax(1))
                v1.report("explicit_swap_check",tick,replicate=rep,lane_ids=[rows[1]["trial_id"],rows[0]["trial_id"]],
                          max_abs=err,within_1e_3=err<=1e-3,candidate_winners_match=c_ok,full_winners_match=v_ok)
                mirrored.add(rep)
            staged={}
            for stage in STAGES:
                literal=torch.zeros_like(obs[stage][:1])
                zfeature=(zero["post"][int(stage[-1])] if stage.startswith("res") else
                          zero["injection"][int(stage[-1])] if stage.startswith("inj") else literal)
                staged[stage]=score_reader(obs[stage],zfeature,stage,readers,choices)
            tick=perf_counter()
            fit=trans.evaluate(web,banks,own,zero,models[rep],choices.starts)
            v1.report("counterfactuals_and_lenses",tick,replicate=rep,rows=len(rows),first_row=start)
            tick=perf_counter()
            lens={"native":interventions(full_scores(fit["native"],choices),full_scores(fit["native_zero"],choices))}
            for site in SITES:
                sr=fit["sites"][site]
                for prefix,name in (("logit","ordinary"),("jac","jacobian")):
                    lens[f"{prefix}{site}"]=interventions(full_scores(sr[name],choices),full_scores(sr[name+"_zero"],choices))
            intact=full_raw(v1.raw_last(base,torch.cat((ids,query),dim=1)),choices)
            reset_scores=full_raw(reset,choices)
            v12.flush_rows(sink,[dict(r,stages={k:x[i] for k,x in staged.items()},lenses={k:x[i] for k,x in lens.items()},
                                      intact=intact[i],reset=reset_scores[i],write_trace=trace[i],
                                      checks=dict(fifth_bank_equals_carry=True),
                                      fidelity=pack_fidelity(fit["sites"],i)) for i,r in enumerate(rows)])
            v1.report("keyed_and_flush",tick,completed_rows=start+len(rows))
    web.reset_state()


@torch.inference_mode()
def main(args):
    import transport
    raw=args.panels.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    require(digest==(HERE/"panels.sha256").read_text().strip(),"Panel digest mismatch")
    panel=json.loads(raw)
    require(tuple(len(panel[k]) for k in ("keyed","references","positive"))==(128,384,64),"Panel size mismatch")
    files=("calibration.json","writer_predictions.jsonl","positive_predictions.jsonl","execution.json")
    require(not any((args.outdir/n).exists() for n in files),"Fresh destination required")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tick=perf_counter()
    base,web,ridge=v1.load_frozen(args)
    v1.report("frozen_assets_verified",tick,panel_sha256=digest,intraop=8,interop=1)
    status={}
    for name,fn,params in (("keyed",run_keyed,(base,web,panel,digest,args.outdir,transport)),
                           ("positive",prior.run_positive,(web,ridge,panel["positive"],args.outdir))):
        try:
            fn(*params)
            status[name]="complete"
        except Exception as exc:
            status[name]=type(exc).__name__
            traceback.print_exc()
        finally:
            web.reset_state()
    v12.dump_exclusive(args.outdir/"execution.json",dict(panel_sha256=digest,suites=status))
    require(all(s=="complete" for s in status.values()),"Incomplete v1.4 diagnostic")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("surgery-dir","model","ggml-lib","adapter","decoder","panels","outdir"):
        parser.add_argument("--"+arg,type=Path,required=True)
    main(parser.parse_args())
