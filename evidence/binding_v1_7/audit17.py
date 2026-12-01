"""Historical frozen Qwen binding audit. No curriculum adapters or optimization of model weights."""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F


FORMS=("A","C","change1","change2","reverse")
SITES=tuple(range(1,6))
STORAGE=("input","address","sparse","value","deposit","commit")
READ=("mixture","projected","residual")
FEATURES=tuple(f"s{s}.{n}" for s in SITES for n in STORAGE+READ)
RIDGE=.1
BATCH=32
SKETCH_SEED=170307
RANDOM_SEED=170308
LABEL_SEED=170309
BOOT_SEED=170310


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(obj):
    # Identical to the public panel generator's byte representation.
    return hashlib.sha256((json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8")).hexdigest()


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_rows(out, rows):
    for r in rows:
        out.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    out.flush()


def save(path, obj):
    with path.open("x",encoding="utf-8",newline="\n") as sink:
        json.dump(obj,sink,indent=2,allow_nan=False)
        sink.write("\n")


def key_stats(code):
    rows=F.normalize(code.double(),dim=-1)
    check(rows.shape[0]==2 and torch.all(rows.norm(dim=1)>.99),"Expected nonzero two-key address")
    gram=rows @ rows.T
    eig=torch.linalg.eigvalsh(gram).clamp_min(0.)
    p=eig[eig>1e-14]/eig.sum()
    return dict(gram=gram.tolist(),coherence=float(gram[0,1]),absolute_coherence=float(gram[0,1].abs()),
                effective_rank=float(torch.exp(-(p*p.log()).sum())))


def outer_control(write_keys, read_keys, words, assignments, order):
    """Candidate embeddings in rows. Privileged keys and values enter the analytic baseline only."""
    k=F.normalize(write_keys.double(),dim=1)
    q=F.normalize(read_keys.double(),dim=1)
    v=F.normalize(words.double(),dim=1)
    bank=torch.zeros((k.shape[1],v.shape[1]),dtype=v.dtype)
    for i in order:
        bank+=torch.outer(k[i],v[assignments[i]])
    return bank,(q@bank)@v.T


def delta_update(bank, key, value, beta):
    check(0<=beta<=1 and torch.allclose(key.norm(),key.new_tensor(1.),atol=1e-6),"Unit key and beta in [0,1] required")
    e=value-bank.T@key
    return bank+beta*key[:,None]*e[None,:]


def kernel(x,q,z,t):
    # Product kernel explicitly contains query × bank interactions. Each factor is bounded in cosine.
    return (x@z.T)*(1.+q@t.T)/2.


class Probe:
    def __init__(self, x, q, targets):
        x=x.double()
        self.center=x.mean(0)
        self.x=F.normalize(x-self.center,dim=1)
        self.q=F.normalize(q.double(),dim=1)
        self.mean=targets.double().mean(0)
        gram=kernel(self.x,self.q,self.x,self.q)
        self.dual=torch.linalg.solve(gram+RIDGE*torch.eye(len(x),dtype=gram.dtype),targets.double()-self.mean)

    def scores(self,x,q,words):
        features=F.normalize(x.double()-self.center,dim=1)
        qry=F.normalize(q.double(),dim=1)
        direction=self.mean+kernel(features,qry,self.x,self.q)@self.dual
        return F.normalize(direction,dim=1)@F.normalize(words.double(),dim=1).T

    def receipt(self):
        return dict(reference_lanes=len(self.x),feature_width=self.x.shape[1],center_sha256=tensor_hash(self.center),
                    training_features_sha256=tensor_hash(self.x),queries_sha256=tensor_hash(self.q),
                    dual_sha256=tensor_hash(self.dual),target_mean_sha256=tensor_hash(self.mean))


@contextmanager
def last_head(base):
    def last(_,args,out):
        return (out[0][:,-1:],*out[1:]) if isinstance(out,tuple) else out[:,-1:]
    h=base.model.layers[-1].register_forward_hook(last)
    try:
        yield
    finally:
        h.remove()


def capture(web, ids, banks, writing, candidates, coords):
    """Read genuine first/last token-position slices at all five grafts, never override their outputs."""
    h=[]; parts={}; receipts={}
    def attach(layer,name):
        def hook(_,args,out):
            key=(layer,name)
            check(key not in parts,"Repeated projection")
            parts[key]=out[:,-1].detach()
            if name=="address":parts[layer,"input"]=args[0][:,-1].detach()
            if name=="projected":parts[layer,"mixture"]=args[0][:,-1].detach()
        return hook
    def finish(site):
        def hook(mod,args,out):
            prev=args[1][:,-1]
            actual=out[1][:,-1].detach()
            if writing:
                addr=parts.pop((site,"address"))
                value=parts.pop((site,"value"))
                u,i=(addr/mod.temperature).topk(mod.top_k,dim=-1)
                mass=torch.zeros_like(addr).scatter(1,i,u.softmax(-1))
                raw=mass[:,:,None]*value[:,None,:]
                dep=raw/raw.norm(dim=-1,keepdim=True).clamp_min(1.)
                err=(actual-(.9*prev+.1*dep)).abs().flatten(1).amax(1)
                check(torch.isfinite(err).all() and err.max()<=2e-6,"Original splice write recurrence")
                fields=dict(input=parts.pop((site,"input")),address=addr,sparse=mass,value=value,
                            deposit=dep[:,:,coords].flatten(1),commit=actual[:,:,coords].flatten(1))
                for n,t in fields.items():receipts[f"s{site}.{n}"]=t.clone()
                receipts[f"s{site}.error"]=err
            else:
                alpha=out[2][:,-1,0].detach()
                mix=parts.pop((site,"mixture"))
                err=(mix-(alpha[:,None,:]@actual).squeeze(1)).abs().amax(1)
                check(err.max()<=2e-6,"First-class query mixture closure")
                for n,t in (("mixture",mix),("projected",parts.pop((site,"projected"))),
                            ("residual",out[0][:,-1]),("alpha",alpha),("error",err)):
                    receipts[f"s{site}.{n}"]=t.detach().clone()
        return hook
    prev,metrics=web.packet_state,web.last_metrics
    try:
        for site,mod in enumerate(web.splices,1):
            if writing:
                for n in ("address","value"):h.append(mod.write[n].register_forward_hook(attach(site,n)))
            else:
                h.append(mod.read["output"].register_forward_hook(attach(site,"projected")))
            h.append(mod.register_forward_hook(finish(site)))
        web.packet_state=banks
        with last_head(web.base):
            z=web(ids)[:,-1]
        check(not parts and len(web.splices)==5 and torch.isfinite(z).all(),"Incomplete frozen forward")
        carry=web.packet_state.detach().clone()
        if not writing:
            receipts["scores"]=z[:,candidates].float().clone()
            receipts["winner"]=z.argmax(1)
            receipts["logsumexp"]=z.float().logsumexp(1)
        return carry,receipts
    finally:
        for handle in h:handle.remove()
        web.packet_state,web.last_metrics=prev,metrics


def feature_book(base,web,panel,log):
    data=panel["contexts"];split=panel["split"];cids=sorted(r["context_id"] for r in data)
    check(len(cids)==len(set(cids))==4,"Four independent audit contexts required")
    candidates=panel["candidates"]
    check(len(set(candidates))==len(candidates)==32,"Unexpected candidate dictionary")
    emb=base.get_input_embeddings()
    lex={}
    def embed(tokens):
        for tok in set(tokens)-lex.keys():
            if hasattr(base,"store"):
                # The historical GGUF loader exposes a metadata-only embedding descriptor.
                # Read just the requested token row through the same dequantizer as v1.0.
                v=base.store.tensor("token_embd.weight",slice(tok,tok+1))[0]
            else:
                v=emb(torch.tensor([tok],dtype=torch.long))[0]
            lex[tok]=v.detach().cpu().double()
        return torch.stack([lex[t] for t in tokens])
    words=F.normalize(embed(candidates),dim=-1)
    prompt={};cases={};sources={}
    for c in data:
        cid=c["context_id"]
        for qi,query in enumerate(c["queries"]):
            prompt[cid,qi]=embed(query).mean(0)
        for form in FORMS:
            obj=c["form"][form]
            check(sorted(obj["key_order"])==[0,1] and len(obj["histories"])==2,"Two acquisition events required")
            cases[cid,form]=(obj,c)
            h0,h1=(tuple(t) for t in obj["histories"])
            sources[cid,form]=(h0,(h0,h1))
    slots,width=web.initial_packets.shape
    cols=torch.randperm(width,generator=torch.Generator().manual_seed(SKETCH_SEED))[:min(64,width)].sort().values
    initial=web.initial_packets.detach()
    clock=monotonic()
    def batch_jobs(mapping,writing,event):
        batches=defaultdict(list);out={}
        for job,(tok,p) in mapping.items():batches[len(tok)].append((job,tok,p))
        for length,group in sorted(batches.items()):
            for off in range(0,len(group),BATCH):
                block=group[off:off+BATCH]
                tok=torch.tensor([v[1] for v in block],dtype=torch.long)
                banks=torch.stack([v[2] for v in block])
                carry,fields=capture(web,tok,banks,writing,candidates,cols)
                for j,(key,_,_) in enumerate(block):
                    out[key]=(carry[j].clone() if writing else None,{n:x[j].clone() for n,x in fields.items()})
                log(dict(split=split,operation=event,length=length,lanes=len(block),elapsed_s=monotonic()-clock))
        return out
    first={s[0]:(s[0],initial) for s in sources.values()}
    first=batch_jobs(first,True,"first_fact")
    second={s[1]:(s[1][1],first[s[0]][0]) for s in sources.values()}
    second=batch_jobs(second,True,"second_fact")
    index={cid:i for i,cid in enumerate(cids)}
    donors={}
    jobs={}
    for (cid,form),(obj,ct) in cases.items():
        other=cids[(index[cid]+1)%len(cids)]
        for qi in (0,1):
            query=tuple(ct["queries"][qi])
            for arm,source in (("own",sources[cid,form][1]),("zero",None),
                               ("cross_context",sources[other,form][1] if split!="train" and form in ("A","C") else None)):
                if arm=="cross_context" and (split=="train" or form not in ("A","C")):continue
                jobs[source,query]=(query,torch.zeros_like(initial) if source is None else second[source][0])
                donors[cid,form,qi,arm]=(source,query)
    queries=batch_jobs(jobs,False,"query")
    def storage_parts(key,stage):
        first_key,second_key=sources[key]
        _,name=stage.split(".")
        last=second[second_key][1][stage].flatten()
        if name=="commit":return last
        return torch.cat((first[first_key][1][stage].flatten(),last))
    entries=[]; geometry=[]
    for (cid,form),(obj,ct) in cases.items():
        other=cids[(index[cid]+1)%len(cids)]
        swap="C" if form=="A" else "A" if form!="reverse" else "C"
        k0,k1=sources[cid,form]
        left,right=first[k0][1],second[k1][1]
        for s in SITES:
            code=f"s{s}.sparse"
            k=torch.stack((left[code],right[code]))[np.argsort(obj["key_order"]).tolist()]
            reads=[queries[donors[cid,form,i,"own"]][1] for i in (0,1)]
            al=torch.stack([entry[f"s{s}.alpha"] for entry in reads])
            d1=second[k1][0].double()
            d0=second[sources[cid,"A"][1]][0].double()
            geometry.append(dict(split=split,context_id=cid,form=form,site=s,write=key_stats(k),read=key_stats(al),
                  read_write_gram=(F.normalize(al.double(),dim=1)@F.normalize(k.double(),dim=1).T).tolist(),
                  write_recurrence_max=float(max(left[f"s{s}.error"],right[f"s{s}.error"])),
                  read_mixture_max=float(max(r[f"s{s}.error"] for r in reads)),
                  full_final_bank_norm=float(d1.norm()),full_final_bank_distance_to_A=float((d1-d0).norm())))
        for qi in (0,1):
            query=tuple(ct["queries"][qi]);items={}
            for arm,storage,src_arm in (("own",(cid,form),"own"),("swapped",(cid,swap),"swapped"),
                                        ("zero",None,"zero"),("cross_context",(other,form),"cross_context")):
                if arm=="cross_context" and (split=="train" or form not in ("A","C")):continue
                qobs=queries[(sources[cid,swap][1],query) if arm=="swapped" else donors[cid,form,qi,src_arm]][1]
                xx={}
                for stage in FEATURES:
                    name=stage.split(".")[1]
                    if name in READ:xx[stage]=qobs[stage]
                    else:
                        feat=storage_parts(storage if storage is not None else (cid,form),stage)
                        xx[stage]=feat if storage is not None else torch.zeros_like(feat)
                # Query-only design has a genuine varying query input, even for a fixed bank.
                xx["query_only"]=prompt[cid,qi]
                ix=obj["key_order"].index(qi)
                xx["order_only"]=torch.tensor([ix==0,ix==1],dtype=torch.float64)
                items[arm]=(xx,dict(scores=qobs["scores"].tolist(),vocab_winner=int(qobs["winner"]),
                                    logsumexp=float(qobs["logsumexp"])))
            entries.append(dict(cid=cid,form=form,qi=qi,cues=list(obj["answers"]),values=list(ct["values"]),
                                order=list(obj["key_order"]),query=prompt[cid,qi],arms=items))
    return entries,geometry,words


def fit_probe(train, words, ids):
    q=torch.stack([r["query"] for r in train])
    values=words[[ids.index(r["cues"][r["qi"]]) for r in train]]
    return {name:Probe(torch.stack([r["arms"]["own"][0][name] for r in train]),q,values)
            for name in (*FEATURES,"query_only","order_only")}


def baselines(book, words, ids, dims, split_index):
    nslots=dims[0]
    dictionaries={}
    for j,cid in enumerate(sorted({r["cid"] for r in book})):
        rng=torch.Generator().manual_seed(RANDOM_SEED+100*split_index+j)
        random=F.normalize(torch.randn(4,nslots,dtype=torch.float64,generator=rng),dim=1)
        orth=torch.eye(nslots,dtype=torch.float64)[:2]
        dictionaries[cid]={"orthogonal":(orth,orth),"random_tied":(random[:2],random[:2]),
                           "random_untied":(random[:2],random[2:])}
    return dictionaries


def score_split(book,model,words,ids,dims,split,split_index):
    q=torch.stack([r["query"] for r in book])
    rules=baselines(book,words,ids,dims,split_index)
    book_by={(r["cid"],r["form"],r["qi"]):r for r in book}
    out=[dict(split=split,context_id=r["cid"],form=r["form"],query_index=r["qi"],values=r["values"],
              answers=r["cues"],candidates=ids,scores={},native={a:v[1] for a,v in r["arms"].items()}) for r in book]
    for arm in ("own","swapped","zero","cross_context"):
        ix=[i for i,r in enumerate(book) if arm in r["arms"]]
        if not ix:continue
        for name,p in model.items():
            x=torch.stack([book[i]["arms"][arm][0][name] for i in ix])
            z=p.scores(x,q[ix],words).tolist()
            for i,v in zip(ix,z,strict=True):out[i]["scores"].setdefault(name,{})[arm]=v
        for i in ix:
            r=book[i];cid=r["cid"];qi=r["qi"];form=r["form"]
            if arm=="swapped":form="C" if form in ("A","reverse") else "A"
            other_cid=cid
            if arm=="cross_context":
                contexts=sorted(rules);other_cid=contexts[(contexts.index(cid)+1)%len(contexts)]
            selected=book_by[other_cid,form,qi]
            vals=[ids.index(v) for v in selected["cues"]]
            z=torch.zeros(32,dtype=torch.float64)
            bag=words[vals].mean(0)@words.T
            out[i]["scores"].setdefault("bag",{})[arm]=(z if arm=="zero" else bag).tolist()
            for label,(wk,rk) in rules[other_cid].items():
                read_keys=rules[cid][label][1]
                _,v=outer_control(wk,read_keys,words,vals,selected["order"])
                out[i]["scores"].setdefault(label,{})[arm]=(z if arm=="zero" else v[qi]).tolist()
    for r in out:r["scores"]["native"]={k:s["scores"] for k,s in r["native"].items()}
    contexts=sorted(rules)
    geometry=[dict(split=split,control="candidate_lexical_gram",candidates=ids,gram=(words@words.T).tolist())]
    for i,cid in enumerate(contexts):
        nxt=contexts[(i+1)%len(contexts)]
        for name,(k,q) in rules[cid].items():
            geometry.append(dict(split=split,context_id=cid,control=name,write=key_stats(k),read=key_stats(q),
                                 read_write_gram=(q@k.T).tolist(),other_context_id=nxt,
                                 read_to_other_write=(q@rules[nxt][name][0].T).tolist()))
    return out,geometry


@torch.inference_mode()
def run(base,web,train_panel,final_panels,outdir):
    """Frozen archive and train-only external diagnostic. No sealed values enter reference fitting."""
    out=Path(outdir);start=monotonic()
    check(train_panel["split"]=="train" and [p["split"] for p in final_panels]==["A","B"],"Unexpected split order")
    alphabets=[set(p["candidates"]) for p in [train_panel,*final_panels]]
    check(not any(a&b for i,a in enumerate(alphabets) for b in alphabets[i+1:]),"Geometry candidate leakage")
    check(not any(p.requires_grad for p in web.parameters()),"Historical graft must be frozen")
    names=("audit_predictions.jsonl","audit_geometry.jsonl","audit_progress.jsonl","audit_calibration.json","audit_results.json")
    check(out.is_dir() and not any((out/n).exists() for n in names),"Fresh audit directory required")
    with (out/names[2]).open("x",encoding="utf8",newline="\n") as progress, \
         (out/names[0]).open("x",encoding="utf8",newline="\n") as predictions, \
         (out/names[1]).open("x",encoding="utf8",newline="\n") as geo:
        def log(r):
            event=dict(phase="historical_audit",**r)
            write_rows(progress,[event])
            print(json.dumps(event),flush=True)
        train,cal_geo,word=feature_book(base,web,train_panel,log)
        model=fit_probe(train,word,train_panel["candidates"])
        save(out/names[3],dict(training_panel_sha256=fingerprint(train_panel),stages=list(model),
                training_contexts=len(train_panel["contexts"]),training_lanes=len(train),ridge=RIDGE,
                seed=SKETCH_SEED,bank_shape=list(web.initial_packets.shape),candidate_embedding_sha256=tensor_hash(word),
                probes={n:m.receipt() for n,m in model.items()}))
        write_rows(geo,cal_geo)
        allrows=[]
        for i,panel in enumerate(final_panels,1):
            book,g,words=feature_book(base,web,panel,log)
            scores,ctrl=score_split(book,model,words,panel["candidates"],list(web.initial_packets.shape),panel["split"],i)
            write_rows(predictions,scores)
            write_rows(geo,g+ctrl)
            allrows.extend(scores)
            log(dict(split=panel["split"],operation="archived",lanes=len(scores),elapsed_s=monotonic()-start))
    from verify17 import analyze
    result=analyze(allrows)
    result["elapsed_seconds"]=monotonic()-start
    result["final_panel_sha256"]={p["split"]:fingerprint(p) for p in final_panels}
    save(out/names[4],result)
    return result
