"""Score the sealed read-path study with frozen local Qwen and independent enrolled readers."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "transport_v1_4" / "run.py"
PREVIOUS_SHA = "6bc99edd16b66a58e843e4af9eef8fb85690b9baedc23bceabfa7221298de994"
if hashlib.sha256(PREVIOUS.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=PREVIOUS_SHA:
    raise ValueError("Unexpected v1.4 frozen runner")
spec=importlib.util.spec_from_file_location("readpath_frozen_previous",PREVIOUS)
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
v1,v11,v12,torch,require=old.v1,old.v11,old.v12,old.torch,old.require
CUES={("A","familiar"):0,("B","familiar"):0,("A","unseen"):65536,("B","unseen"):65568}
STAGES=("first","pre","write_logits","mask","write_weights","deposit","post","read_logits","alpha",
        "mix","projected","injected","residual")
MODES=("ordinary","shared","uniform","oracle","no_write","identity","patch")
SCALES=("raw","matched")
MODE_SCALE=tuple((m,s) for m in MODES for s in SCALES)
ARMS=("own","swapped","zero")


class Choices(v11.Choices):
    def __init__(self,rows):
        self.rows,self.groups=rows,defaultdict(list)
        pairs,starts=[],[]
        for i,row in enumerate(rows):
            twin=rows[i^1]
            group=row["replicate"],row["domain"]
            require(row["lane"]==i%2 and row["cue_id"]!=twin["cue_id"] and row["donor_trial_id"]==twin["trial_id"]
                    and (group,row["context_id"])==((twin["replicate"],twin["domain"]),twin["context_id"]),"Invalid twin")
            self.groups[group].append(i)
            starts.append(CUES[group])
            pairs.append((rows[i-i%2]["cue_id"],rows[i-i%2+1]["cue_id"]))
        self.starts=torch.tensor(starts)
        self.candidates=self.starts[:,None]+torch.arange(32)
        self.pair_indices=torch.tensor(pairs)-self.starts[:,None]
        require(((self.pair_indices>=0)&(self.pair_indices<32)).all(),"Cue outside fixed alphabet")
        self.twin=torch.arange(len(rows))^1


def row_scores(scores,choices):
    result=choices.records(scores,full=False)
    for row,values in zip(result,scores.tolist(),strict=True):
        row["scores"]=values
    return result


def head_records(logits,choices):
    require(logits.ndim==2 and (len(logits)==len(choices.rows) or len(logits)==1),"Unexpected logit batch")
    partition=torch.logsumexp(logits.float(),dim=1).expand(len(choices.rows)).tolist()
    expanded=logits.expand(len(choices.rows),-1)
    winners=logits.argmax(1).expand(len(choices.rows)).tolist()
    result=row_scores(expanded.gather(1,choices.candidates),choices)
    for row,win,lse in zip(result,winners,partition,strict=True):
        row.update(v=win,logsumexp=lse)
    return result


def arms(own,donor,zero):
    return [dict(own=o,swapped=d,zero=z) for o,d,z in zip(own,donor,zero,strict=True)]


def flipped(items):
    return [items[i^1] for i in range(len(items))]


def feature_triplet(name,values,readers,choices,donor=None):
    """Project three real feature arms with the same frozen reader for the recipient domain."""
    own,zero=values
    n=len(own)
    donor=own[choices.twin] if donor is None else donor
    zero=zero.expand(n,-1)
    scored=[]
    for feature in (own,donor,zero):
        scores=torch.empty((n,32),dtype=torch.float64)
        for g,i in choices.groups.items():
            center,templates,scale=readers[g,name]
            norm=torch.nn.functional.normalize(feature[i].double()-center,dim=1)
            scores[i]=(norm@templates.T)/scale
        scored.append(row_scores(scores,choices))
    distance=(own-donor).double().norm(dim=1).tolist()
    norms=[x.double().norm(dim=1).tolist() for x in (own,donor,zero)]
    return [dict(row,D=d,norm=norms[0][i],control_norms={a:norms[j][i] for j,a in enumerate(ARMS)})
            for i,(row,d) in enumerate(zip(arms(*scored),distance,strict=True))]


def expanded(obs,indices=None,count=None):
    if indices is not None:
        return {k:x[indices] for k,x in obs.items() if k!="logits"}
    return {k:x.expand(count,*x.shape[1:]) for k,x in obs.items() if k!="logits"}


def refs_and_oracle(web,references,zero,ch,digest):
    grouped=defaultdict(lambda:defaultdict(list))
    for row in references:
        grouped[row["replicate"],row["domain"]][row["ref_id"]].append(row)
    require(set(grouped)==set(CUES),"Missing enrollment domain")
    readers,book,receipts,oracle_receipts={},{},[],[]
    for g,contexts in sorted(grouped.items()):
        tick=perf_counter()
        cohort,prototypes=[],[]
        for j,(rid,rows) in enumerate(sorted(contexts.items())):
            rows=sorted(rows,key=lambda r:r["cue_id"])
            role=rows[0]["role"]
            require(all(r["role"]==role for r in rows) and role==("prototype" if j<2 else "calibration")
                    and [r["cue_id"] for r in rows]==list(range(CUES[g],CUES[g]+32)),"Unexpected enrollment data")
            hs,banks,_=old.history(web,torch.tensor([r["history"] for r in rows]))
            if j<2: prototypes.append(banks)
            cap=ch.capture_first(web,banks,zero["h"])
            stage={"first":hs["first"],**ch.features(cap)}
            require(set(stage)==set(STAGES),"First splice feature mismatch")
            cohort.append((rid,role,stage))
        require(len(cohort)==3 and len(prototypes)==2,"Reference count")
        book[g]=ch.derive_oracle(*prototypes)
        require(book[g].shape==(32,) and ((book[g]>=0)&(book[g]<web.initial_packets.shape[0])).all(),
                "Invalid candidate slot dictionary")
        oracle_receipts.append(dict(replicate=g[0],domain=g[1],reference_ids=[r[0] for r in cohort[:2]],
                                    slots=book[g].tolist()))
        for name in STAGES:
            raw=[c[2][name] for c in cohort]
            readers[g,name],info=v11.reference_reader(*raw)
            receipts.append(dict(stage=name,replicate=g[0],domain=g[1],feature_width=raw[0].shape[-1],
                                 references=[dict(ref_id=rid,role=role,feature_sha256=v11.tensor_digest(x))
                                             for (rid,role,_),x in zip(cohort,raw,strict=True)],**info))
        v1.report("reference_domain",tick,replicate=g[0],domain=g[1],references=96,readers=len(STAGES))
    return readers,book,dict(panel_sha256=digest,v14_source_sha256=PREVIOUS_SHA,reference_streams=len(references),
                             scale_floor=v11.SCALE_FLOOR,readers=receipts,oracle=oracle_receipts)


def oracle_slot_ids(choices,book):
    slots=torch.empty(len(choices.rows),dtype=torch.long)
    for g,ind in choices.groups.items():
        idx=[choices.rows[i]["cue_id"]-CUES[g] for i in ind]
        slots[ind]=book[g][idx]
    return slots


def linear_margins(terms,choices,readers):
    """Linear cue contrast in the fixed template basis, before normalization of observations."""
    n=len(choices.rows)
    values={}
    for name,space in (("","mix"),("projected_","projected")):
        directions=torch.empty_like(terms[name+"content"],dtype=torch.float64)
        for g,idx in choices.groups.items():
            _,u,scale=readers[g,space]
            true=[choices.rows[i]["cue_id"]-CUES[g] for i in idx]
            foil=[choices.rows[i^1]["cue_id"]-CUES[g] for i in idx]
            directions[idx]=.5*(u[true]-u[foil])/scale
        c=(directions*terms[name+"content"]).sum(1)
        a=(directions*terms[name+"routing"]).sum(1)
        for prefix,x in (("content",c),("routing",a),("mix",c+a)):
            values["linear_"+name+prefix+"_margin"]=x.tolist()
    return [{k:col[i] for k,col in values.items()} for i in range(n)]


def mixed(alpha,bank):
    return (alpha.to(torch.float64).unsqueeze(1)@bank.to(torch.float64)).squeeze(1)


def decompose_controls(web,ch,cap,zobs,readers,choices):
    donor=expanded(cap,indices=choices.twin)
    geometry={}
    for k,right in (("donor",donor),("zero",zobs)):
        terms,records=ch.decompose(web,cap,right)
        geometry[k]=[dict(r,**linear) for r,linear in zip(records,linear_margins(terms,choices,readers),strict=True)]
    a=.5*(cap["alpha"].double()+donor["alpha"].double())
    b=.5*(cap["post"].double()+donor["post"].double())
    by={"content":(mixed(a,cap["post"]),mixed(a,zobs["post"])),
        "routing":(mixed(cap["alpha"],b),mixed(zobs["alpha"],b))}
    return {k:feature_triplet("mix",v,readers,choices) for k,v in by.items()},geometry


def delay_banks(web,banks,tokens):
    """Each of the two neutral tokens gets its own genuine frozen or updating pass and fresh ordinary state."""
    require(tokens.shape==(len(banks),2),"Two singleton delay chunks required")
    frozen=banks
    updated=banks
    changes=[]
    for j in range(2):
        t=tokens[:,j:j+1].contiguous()
        _,frozen=v11.readonly_query(web,frozen,t)
        require(torch.equal(frozen,banks),"Frozen carry changed during neutral delay")
        web.packet_state=updated
        next_bank=v1.capture(web,t)
        changes.append((next_bank-updated).flatten(1).norm(dim=1).tolist())
        updated=next_bank
    web.reset_state()
    return frozen,updated,changes


def native_interventions(web,ch,cap,zobs,donor,book,readers,choices,anchor,patch_vector,zero_cache):
    """Score causal variants. Label-free donor scores can reuse identical-query twin forwards."""
    n=len(choices.rows)
    slots=oracle_slot_ids(choices,book)
    unlabelled=[k for k in MODE_SCALE if k[0] not in ("oracle","patch")]
    oracle=[("oracle",s) for s in SCALES]
    patch=[("patch",s) for s in SCALES]
    variants=ch.interventions(web,cap,anchor,slots)
    own_logits=ch.native_paths(web,cap["pre"],variants,[k for k in unlabelled+oracle if k!=("ordinary","raw")])
    own_logits["ordinary","raw"]=cap["logits"]
    own={k:head_records(x,choices) for k,x in own_logits.items()}
    del own_logits
    donor_variants=ch.interventions(web,donor,anchor,slots)
    oracle_donor_logits=ch.native_paths(web,donor["pre"],donor_variants,oracle)
    oracle_donor={k:head_records(x,choices) for k,x in oracle_donor_logits.items()}
    del oracle_donor_logits
    zero_variants=ch.interventions(web,zobs,anchor,slots,patch=patch_vector)
    extra=ch.native_paths(web,zobs["pre"],zero_variants,oracle+patch)
    zero_oracle={k:head_records(extra[k],choices) for k in oracle}
    for k in patch: own[k]=head_records(extra[k],choices)
    del extra
    native,stages={},{}
    for mode,scale in MODE_SCALE:
        k=mode,scale
        tag=mode+"_"+scale
        if mode=="patch":
            own_feature=zero_variants[mode][scale]
            donor_feature=own_feature[choices.twin]
            zero_feature=torch.zeros_like(own_feature)
            donor_scores=flipped(own[k])
            zero_scores=head_records(zero_cache["patch_zero"],choices)
        else:
            own_feature=variants[mode][scale]
            donor_feature=donor_variants[mode][scale] if mode=="oracle" else own_feature[choices.twin]
            zero_feature=zero_variants[mode][scale]
            donor_scores=oracle_donor[k] if mode=="oracle" else flipped(own[k])
            zero_scores=zero_oracle[k] if mode=="oracle" else head_records(zero_cache[k],choices)
        stages[tag]=feature_triplet("injected",(own_feature,zero_feature),readers,choices,donor=donor_feature)
        native[tag]=arms(own[k],donor_scores,zero_scores)
    return native,stages


def cache_zero_paths(web,z,ch,anchor):
    slots=torch.zeros(1,dtype=torch.long)
    variants=ch.interventions(web,z,anchor,slots,patch=torch.zeros_like(z["h"]))
    modes=[k for k in MODE_SCALE if k[0] not in ("oracle","patch") and k!=("ordinary","raw")]
    zero=ch.native_paths(web,z["pre"],variants,modes+[("patch","raw")])
    zero["ordinary","raw"]=z["logits"]
    zero["patch_zero"]=zero["patch","raw"]
    return zero


def ordinary_native(logits,zero,choices):
    own=head_records(logits,choices)
    return arms(own,flipped(own),head_records(zero,choices))


def routing_records(obs,temperature):
    """Observed raw routing at the fixed first query splice in native slot order."""
    selected=obs["selected"]
    arrays={
        "write_logits":obs["write_logits"],
        "write_logits_scaled":obs["write_logits"]/temperature,
        "selected_slots":selected,
        "selected_weights":obs["write_weights"].gather(1,selected),
        "read_logits_scaled":obs["read_logits"],
        "alpha":obs["alpha"],
    }
    rows={k:x.tolist() for k,x in arrays.items()}
    return [{k:v[i] for k,v in rows.items()} for i in range(len(selected))]


def numeric_checks(own,other):
    """Observe max absolute coordinate errors in the ordinary donor/zero deltas."""
    def delta(k):
        return own[k].double()-other[k].double()
    def peak(x):
        return x.flatten(1).abs().amax(1).tolist()
    projected=delta("projected")
    injected=delta("injected")
    residual=delta("residual")
    pre_read=delta("h")
    data={
        "prefix_max_abs":peak(pre_read),
        "projection_cast_delta_max_abs":peak(projected-injected),
        "residual_delta_reconstruction_max_abs":peak(residual-(pre_read+injected)),
        "query_write_recurrence_max_abs":peak(own["post"]-(.9*own["pre"]+.1*own["deposit"])),
    }
    return [{k:v[i] for k,v in data.items()} for i in range(len(projected))]


def frozen_receipt(web):
    params=list(web.parameters())
    return dict(inference_mode=torch.is_inference_mode_enabled(),
                grad_enabled=torch.is_grad_enabled(),training_modules=sum(m.training for m in web.modules()),
                trainable_parameter_tensors=sum(p.requires_grad for p in params),
                parameter_tensors_with_grad=sum(p.grad is not None for p in params),
                initial_packets_sha256=v11.tensor_digest(web.initial_packets))


def keyed(base,web,panel,digest,dest,ch):
    tick=perf_counter()
    zero=ch.capture(web,torch.zeros_like(web.initial_packets)[None])
    anchor=ch.zero_anchor(zero)
    zfeat=ch.features(zero)
    temperature=float(web.splices[0].temperature)
    zero_routing=routing_records(zero,temperature)[0]
    readers,book,cal=refs_and_oracle(web,panel["references"],zero,ch,digest)
    cal["anchor"]=dict(norm=float(anchor["norm"]),alpha=anchor["alpha"].reshape(-1).tolist())
    cal["routing_units"]=dict(temperature=temperature,write_logits="unscaled frozen address projection",
                              write_logits_scaled="address output divided by temperature before top-k softmax",
                              read_logits_scaled="query-slot dot product divided by square root of hidden width",
                              alpha="dense unit-sum read probabilities",selected_weights="top-k softmax probabilities")
    cal["zero_routing"]=zero_routing
    v12.dump_exclusive(dest/"calibration.json",cal)
    v1.report("calibration_sealed",tick,readers=len(readers),oracles=len(book),streams=len(panel["references"]))
    zero_cache=cache_zero_paths(web,zero,ch,anchor)
    mirrored=set()
    with (dest/"writer_predictions.jsonl").open("x",encoding="utf-8",newline="\n") as sink:
        for start in range(0,len(panel["keyed"]),32):
            rows=panel["keyed"][start:start+32]
            choices=Choices(rows)
            rep=rows[0]["replicate"]
            require(all(r["query"]==[100] and r["replicate"]==rep for r in rows),"Fixed query or replica mismatch")
            require(all(r["delay"]==rows[i^1]["delay"] and not set(r["delay"]) & set(choices.candidates[i].tolist())
                        for i,r in enumerate(rows)),"Matched neutral delay required")
            ids=torch.tensor([r["history"] for r in rows])
            delays=torch.tensor([r["delay"] for r in rows])
            tick=perf_counter()
            hs,banks,_=old.history(web,ids)
            cap=ch.capture(web,banks)
            donor=expanded(cap,indices=choices.twin)
            zobs=expanded(zero,count=len(rows))
            own_routing=routing_records(cap,temperature)
            route=arms(own_routing,flipped(own_routing),[zero_routing]*len(rows))
            numeric={k:numeric_checks(cap,right) for k,right in (("donor",donor),("zero",zobs))}
            own_features={"first":hs["first"],**ch.features(cap)}
            stages={}
            for k in STAGES:
                zero_feature=torch.zeros_like(hs["first"][:1]) if k=="first" else zfeat[k]
                stages[k]=feature_triplet(k,(own_features[k],zero_feature),readers,choices)
            cmp,geo=decompose_controls(web,ch,cap,zobs,readers,choices)
            v1.report("history_and_reads",tick,replicate=rep,rows=len(rows),first_trial=start)
            tick=perf_counter()
            patch,full,reset=ch.intact_displacement(base,ids)
            intact_scores,reset_scores=head_records(full,choices),head_records(reset,choices)
            del full,reset
            variants,iv_stages=native_interventions(web,ch,cap,zobs,donor,book,readers,choices,anchor,patch,zero_cache)
            v1.report("matched_native_interventions",tick,replicate=rep,first_trial=start,rows=len(rows))
            tick=perf_counter()
            frozen,updated,changes=delay_banks(web,banks,delays)
            # Direct final query on the carried, byte-identical frozen bank with the same batching.
            frozen_obs=ch.capture(web,frozen)
            frozen_diff=(frozen_obs["logits"]-cap["logits"]).abs().amax(1).tolist()
            frozen_native=ordinary_native(frozen_obs["logits"],zero["logits"],choices)
            del frozen_obs
            update_obs=ch.capture(web,updated)
            delayed_intact=head_records(v1.raw_last(base,torch.cat((ids,delays,torch.full((len(rows),1),100)),dim=1)),choices)
            retained=feature_triplet("pre",(ch.features(update_obs)["pre"],zfeat["pre"]),readers,choices)
            update_native=ordinary_native(update_obs["logits"],zero["logits"],choices)
            if rep not in mirrored:
                first=ch.capture(web,banks[[1,0]])
                ref=cap["logits"][[1,0]]
                err=float((first["logits"]-ref).abs().max())
                v1.report("direct_swap_check",tick,replicate=rep,max_abs=err,within_1e_3=err<=1.e-3)
                mirrored.add(rep)
            observed=[]
            for i,row in enumerate(rows):
                d0=dict(bank=stages["pre"][i],native=variants["ordinary_raw"][i],intact=intact_scores[i])
                frozen2=dict(bank=stages["pre"][i],native=frozen_native[i],intact=delayed_intact[i])
                update2=dict(bank=retained[i],native=update_native[i],intact=delayed_intact[i])
                observed.append(dict(row,stages={k:v[i] for k,v in stages.items()},
                                     intervention_stages={k:v[i] for k,v in iv_stages.items()},
                                     native={k:v[i] for k,v in variants.items()},
                                     components={k:v[i] for k,v in cmp.items()},geometry={k:v[i] for k,v in geo.items()},
                                     intact=intact_scores[i],reset=reset_scores[i],delays=dict(d0=d0,frozen2=frozen2,update2=update2),
                                     routing=route[i],oracle_slot=int(oracle_slot_ids(choices,book)[i]),
                                     checks=dict(frozen_bank_equal=True,frozen_replay_logits_max_abs=frozen_diff[i],
                                                 contrasts={k:v[i] for k,v in numeric.items()},
                                                 updating_step_norms=[x[i] for x in changes])))
            v12.flush_rows(sink,observed)
            v1.report("delays_and_flush",tick,completed_rows=start+len(rows))
    web.reset_state()


def positive(web,ridge,cases,dest):
    """Same copy-grammar ridge and affine scores as v1.3, retaining the full 32-score vector."""
    with (dest/"positive_predictions.jsonl").open("x",encoding="utf-8",newline="\n") as sink:
        for start in range(0,len(cases),32):
            tick=perf_counter()
            rows=cases[start:start+32]
            c=Choices(rows)
            require(all(r["domain"]=="familiar" for r in rows),"Original grammar domain")
            web.reset_state()
            bank=v1.capture(web,torch.tensor([r["history"] for r in rows]))
            raw=v12.old_ridge_scores(torch.cat((bank,torch.zeros_like(bank[:1]))),ridge)
            own=row_scores(raw[:-1],c)
            scores=arms(own,flipped(own),row_scores(raw[-1:].expand(len(rows),-1),c))
            v12.flush_rows(sink,[dict(row,scores=s) for row,s in zip(rows,scores,strict=True)])
            v1.report("positive_and_flush",tick,completed_rows=start+len(rows))
    web.reset_state()


@torch.inference_mode()
def main(args):
    import channel
    raw=args.panels.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    require(digest==(HERE/"panels.sha256").read_text().strip(),"Sealed panel differs")
    panel=json.loads(raw)
    require(tuple(len(panel[k]) for k in ("keyed","references","positive"))==(128,384,64),"Input coverage")
    require(not any((args.outdir/n).exists() for n in ("calibration.json","writer_predictions.jsonl",
            "positive_predictions.jsonl","execution.json")),"New scorer destination required")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tick=perf_counter()
    base,web,ridge=v1.load_frozen(args)
    v1.report("frozen_assets_verified",tick,panel_sha256=digest)
    frozen_before=frozen_receipt(web)
    require(frozen_before["inference_mode"] and not any(frozen_before[k] for k in
            ("grad_enabled","training_modules","trainable_parameter_tensors","parameter_tensors_with_grad")),
            "Frozen model and adapter required")
    versions=[(p,p._version) for p in web.parameters() if not p.is_inference()]
    outcomes={}
    for name,operation,params in (("keyed",keyed,(base,web,panel,digest,args.outdir,channel)),
                                  ("positive",positive,(web,ridge,panel["positive"],args.outdir))):
        try:
            operation(*params)
            outcomes[name]="complete"
        except Exception as error:
            outcomes[name]=type(error).__name__
            traceback.print_exc()
        finally:
            web.reset_state()
    frozen_after=frozen_receipt(web)
    unchanged=sum(p._version==version for p,version in versions)
    # Inference tensors do not have version counters. Local asset files retain their load-time hash pins.
    v12.dump_exclusive(args.outdir/"execution.json",dict(panel_sha256=digest,suites=outcomes,
                       before=frozen_before,after=frozen_after,versioned_parameter_tensors=len(versions),
                       unchanged_parameter_versions=unchanged,
                       unversioned_inference_parameter_tensors=sum(p.is_inference() for p in web.parameters())))
    require(frozen_before==frozen_after and unchanged==len(versions),"Observable frozen state changed")
    require(all(o=="complete" for o in outcomes.values()),"Incomplete read-path diagnostic")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("surgery-dir","model","ggml-lib","adapter","decoder","panels","outdir"):
        parser.add_argument("--"+arg,type=Path,required=True)
    main(parser.parse_args())
