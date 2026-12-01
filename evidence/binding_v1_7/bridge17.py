"""Forward-only Qwen associative writer, native read bridge and disjoint development curriculum."""
from collections import defaultdict
from contextvars import ContextVar
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F


NAMES=("historical","novelty","plain","delta","projection_only","writer_only","combined")
TRAINED=("projection_only","writer_only","combined")
STAGES=("single","crossed","delays")
BET=.1
SEED=170713
EPS=.125
RATE=.15
LIMIT=2.
TIER_LIMIT=1420.
ADVANCED_DEADLINE=ContextVar("advanced_bridge_budget",default=None)


class StageDeadline(Exception):
    pass


def require(x,why):
    if not x: raise ValueError(why)


class Config:
    """Only coefficients are privately fitted. Every direction is reproducible from the frozen graft."""
    def __init__(self,name,theta=None):
        require(name in NAMES,"Unknown reader/writer configuration")
        self.name=name
        self.theta=torch.zeros(16) if theta is None else torch.as_tensor(theta,dtype=torch.float32).detach().cpu().contiguous()
        require(self.theta.shape==(16,) and torch.isfinite(self.theta).all(),"Invalid bridge coefficients")
        require(name in TRAINED or torch.count_nonzero(self.theta)==0,"Baseline cannot learn")

    def digest(self):
        return hashlib.sha256(self.name.encode("ascii")+b"\0"+self.theta.numpy().tobytes()).hexdigest()

    def groups(self):
        if self.name=="projection_only": return None,None,self.theta
        if self.name=="writer_only": return self.theta[:8],self.theta[8:],None
        if self.name=="combined": return self.theta[:4],self.theta[4:8],self.theta[8:]
        return None,None,None


def configs(web=None):
    return {k:Config(k) for k in NAMES}


def sparse_address(scores,k):
    """Unit L2 sparse key and the dense unit L2 precursor; selection uses forward logits only."""
    dense=F.normalize(scores.softmax(-1),dim=-1)
    vals,idx=scores.topk(k,dim=-1)
    sparse=torch.zeros_like(scores).scatter(-1,idx,F.normalize(vals.softmax(-1),dim=-1))
    return sparse,dense


def delta_update(bank,address,value,beta=BET,cap=True,forget=1.):
    """Calculate one possibly capped/forgotten directional update at arbitrary leading batch dimensions."""
    require(0<=beta<=1 and 0<=forget<=1 and bank.shape[-2:]==(address.size(-1),value.size(-1)),
            "Invalid delta dimensions or rates")
    require(torch.allclose(address.norm(dim=-1),torch.ones_like(address[...,0]),atol=2e-6,rtol=1e-6),"Nonunit key")
    base=forget*bank
    before=(address.unsqueeze(-2)@base).squeeze(-2)
    error=value-before
    raw=base+beta*address.unsqueeze(-1)*error.unsqueeze(-2)
    new=raw/raw.norm(dim=-1,keepdim=True).clamp_min(1.) if cap else raw
    return new,before,error,raw


def key_features(h):
    """Every causal prefix builds a possible key from earlier context, and a local two-token value."""
    x=h.float()
    n=x.size(1)
    index=torch.arange(n,device=x.device)
    prefix=x.cumsum(1)/(index+1)[None,:,None]
    key=prefix[:,(index-2).clamp_min(0)]
    value=.5*(x+x[:,(index-1).clamp_min(0)])
    return key,value,prefix


def directions(splice,width):
    # Deterministic evenly-spaced rows of the immutable historical first address map. Row-capped on tiny fixtures.
    W=splice.write["address"].weight.float()
    idx=torch.arange(width,device=W.device)*W.size(0)//width
    return F.normalize(W[idx],dim=-1)


def address_code(splice,key,coeff=None):
    """Shared frozen slot map, with bounded trainable modulation when present, then unit top-k."""
    W=F.normalize(splice.write["address"].weight.float(),dim=-1)
    d=key.size(-1)
    norm=F.normalize(key.float(),dim=-1)
    scores=(norm@W.T)*math.sqrt(d)
    if coeff is not None:
        b=directions(splice,len(coeff))
        projected=(norm@b.T)*math.sqrt(d)
        slot=torch.arange(1,W.size(0)+1,device=W.device)
        harmonics=torch.arange(1,len(coeff)+1,device=W.device)
        spread=torch.cos(math.pi*(slot[:,None]-.5)*harmonics[None]/W.size(0))
        scores=scores+(projected*coeff)@spread.T/math.sqrt(len(coeff))
    return sparse_address(scores,splice.top_k)


def correction(first,source,coeff):
    """At most rank four, with output directions from the frozen native first-splice output map."""
    if coeff is None: return torch.zeros_like(source)
    width=4
    basis=directions(first,width)
    out=F.normalize(F.linear(basis,first.read["output"].weight.float()),dim=-1)
    latent=source.float()@basis.T
    if len(coeff)==16: mapping=coeff.reshape(4,4)
    elif len(coeff)==8:
        mapping=torch.diag(coeff[:4])+torch.diag(coeff[4:]).roll(1,dims=1)
    elif len(coeff)==4: mapping=torch.diag(coeff)
    else: raise ValueError("Unsupported rank-four correction")
    return ((latent@mapping.T)@out).to(source)


def _original_deposit(module,h):
    n=h.size(1)
    summary=h.float().cumsum(1)/torch.arange(1,n+1,device=h.device)[None,:,None]
    logits=module.write["address"](summary)/module.temperature
    values,idx=logits.topk(module.top_k,dim=-1)
    mass=torch.zeros_like(logits).scatter(-1,idx,values.softmax(-1))
    raw=mass[...,None]*module.write["value"](summary).unsqueeze(-2)
    return raw/raw.norm(dim=-1,keepdim=True).clamp_min(1.)


def _original_read(module,h,B):
    q=module.read["query"](h.float())
    alpha=((q.unsqueeze(-2)@B.transpose(-1,-2))/math.sqrt(h.size(-1))).softmax(-1)
    return (alpha@B).squeeze(-2),alpha


def _lane(module,first,site,h,b,old,mode,trace,apply_read):
    a,vcoef,rcoef=mode.groups()
    key,local,q=key_features(h)
    code,dense=address_code(first,key,a)
    qcode,_=address_code(first,q,a)
    v0=module.write["value"](local)
    target=F.normalize(v0+correction(first,v0,vcoef),dim=-1)
    isdelta=mode.name in ("delta","writer_only","combined")
    receipt={}
    if isdelta:
        B,before,error,raw=delta_update(b,code,target)
        # Ideal associative read is a diagnostic. Every primary model uses the historical read address.
        mix,alpha=_original_read(module,h,B)
        if trace:
            rec=target-(code.unsqueeze(-2)@B).squeeze(-2)
            receipt=dict(associative_query_code=qcode[:,-1],associative_mix=(qcode[:,-1,None]@B[:,-1]).squeeze(1),
                         error_before=error[:,-1].norm(dim=-1),error_after=rec[:,-1].norm(dim=-1),
                         cap_delta=(B[:,-1]-raw[:,-1]).flatten(1).norm(dim=-1),
                         post_cap_max=B[:,-1].norm(dim=-1).amax(1),
                         contraction_defect=(rec[:,-1]-(1-BET)*error[:,-1]).norm(dim=-1),
                         ideal_update_norm=(raw[:,-1]-b[:,-1]).flatten(1).norm(dim=-1))
    else:
        if mode.name in ("historical","projection_only"): B=old
        elif mode.name=="novelty":
            dep=_original_deposit(module,h)
            gate=.1*(1-F.cosine_similarity(b,dep,dim=-1,eps=1e-12)).clamp(0,1).unsqueeze(-1)*(dep.norm(dim=-1,keepdim=True)>0)
            B=(1-gate)*b+gate*dep
        else:
            # A bank of unaddressed exponential summaries, all with the same value and 64 different timescales.
            slot=torch.arange(b.size(-2),device=b.device)
            rate=(.02+.16*(slot+.5)/b.size(-2))[...,None]
            B=(1-rate)*b+rate*target.unsqueeze(-2)
        mix,alpha=_original_read(module,h,B)
    injection=module.read["output"](mix)
    if rcoef is not None and site==0 and apply_read:
        injection=torch.cat((injection[:,:-1],injection[:,-1:]+correction(first,mix[:,-1:],rcoef)),dim=1)
    result=(h+injection.to(h),B,alpha.detach())
    if trace:
        if not isdelta:
            qcode=F.normalize(alpha.squeeze(-2),dim=-1)
            if mode.name=="plain":
                code=F.normalize(rate[:,0],dim=0).expand_as(code)
                dense=code
            else:
                raw_scores=module.write["address"](q)/module.temperature
                code,dense=sparse_address(raw_scores,module.top_k)
                target=module.write["value"](q)
        qcode=F.normalize(alpha.squeeze(-2),dim=-1)
        receipt["directional_beta"]=h.new_full((len(h),),BET if isdelta else 0.)
        receipt["slot_rate_mean"]=(gate[:,-1].mean((1,2)) if mode.name=="novelty" else
                                   h.new_full((len(h),),0. if isdelta else .1))
        # Mean BASE coefficient. Delta then applies its directional rank-one correction.
        receipt["prior_multiplier_mean"]=1.-receipt["slot_rate_mean"]
        receipt["post_cap_max"]=B[:,-1].norm(dim=-1).amax(1)
        receipt.update(key=code[:,-1],dense_key=dense[:,-1],query_code=qcode[:,-1],target=target[:,-1],
                       mixture=mix[:,-1],injection=injection[:,-1],bank_norm=B[:,-1].flatten(1).norm(dim=-1))
    return result,receipt


@torch.inference_mode()
def batch_run(web,banks,input_ids,configs_per_lane,query=True,restore=None,trace=False):
    """Packed equal-length genuine native forwards. Restore is an optional per-lane first read injection."""
    cfgs=list(configs_per_lane)
    require(input_ids.ndim==2 and banks.ndim==3 and len(banks)==len(input_ids)==len(cfgs)>0 and len(web.splices)==5,
            "Expected a frozen five-splice graft and matched lanes")
    require(banks.device.type=="cpu" and input_ids.dtype==torch.long and not any(m.training for m in web.modules())
            and not any(p.requires_grad for p in web.parameters()),"Frozen CPU graft required")
    if len(cfgs)>96:
        parts=[batch_run(web,banks[i:i+96],input_ids[i:i+96],cfgs[i:i+96],query,
                         None if restore is None else restore[i:i+96],trace) for i in range(0,len(cfgs),96)]
        out={k:torch.cat([r[k] for r in parts]) for k in parts[0] if k!="trace"}
        if trace:
            out["trace"]=[]
            for i in range(len(parts[0]["trace"])):
                names=set.intersection(*(set(r["trace"][i]) for r in parts))
                out["trace"].append({k:torch.cat([r["trace"][i][k] for r in parts]) for k in names})
        return out
    if restore is not None: require(query and restore.shape==(len(cfgs),banks.size(-1)),"Invalid recipient restore")
    prior=web.packet_state
    metrics=getattr(web,"last_metrics",None)
    groups=defaultdict(list)
    for i,cfg in enumerate(cfgs): groups[cfg].append(i)
    observed={}
    frames=[]
    native_read={}
    hooks=[]
    first=web.splices[0]
    def hook(site):
        def override(module,args,old):
            h,b=args
            # First site may receive [N,1,S,D] over a longer prefix, later sites [N,T,S,D].
            b=b.expand(-1,h.size(1),-1,-1)
            residual,B,attention=[v.clone() for v in old]
            data={}
            for cfg,ids in groups.items():
                keep=(cfg.name=="historical" or cfg.name=="projection_only" and (not query or site!=0))
                needed=(trace is True or trace=="first" and site==0) or (site==0 and query)
                if keep and not needed: continue
                ph=h[ids]
                result,fields=_lane(module,first,site,ph,b[ids],old[1][ids],cfg,needed,query)
                if not keep:
                    residual[ids],B[ids],attention[ids]=result
                if needed:
                    if keep and site==0 and native_read:
                        fields["mixture"]=native_read["mixture"][ids]
                        fields["injection"]=native_read["injection"][ids]
                    for key,t in fields.items():
                        if key not in data: data[key]=t.new_zeros((len(cfgs),*t.shape[1:]))
                        data[key][ids]=t
            if site==0 and query:
                for name in ("injection","mixture","query_code"): observed[name]=data[name].clone()
                if restore is not None:
                    residual[:,-1]=h[:,-1]+restore.to(h)
            if trace is True or trace=="first" and site==0: frames.append(data)
            return residual,B,attention
        return override
    try:
        def record(_,args,out):
            if not native_read:
                native_read.update(mixture=args[0][:,-1].detach(),injection=out[:,-1].detach())
        hooks.append(first.read["output"].register_forward_hook(record))
        hooks.extend(s.register_forward_hook(hook(i)) for i,s in enumerate(web.splices))
        # Only positionwise terminal norm/unembedding follow the last frozen layer.
        def last(_,inputs,output):
            if isinstance(output,tuple): return (output[0][:,-1:],*output[1:])
            return output[:,-1:]
        hooks.append(web.base.model.layers[-1].register_forward_hook(last))
        web.packet_state=banks
        logits=web(input_ids)[:,-1]
        require(torch.isfinite(logits).all(),"Nonfinite native logits")
        observed["bank"]=web.packet_state.detach().clone()
        if query: observed["logits"]=logits.clone()
        if trace: observed["trace"]=frames
        return observed
    finally:
        for h in hooks:h.remove()
        web.packet_state=prior
        if metrics is not None: web.last_metrics=metrics


def store(web,banks,input_ids,config,trace=False):
    res=batch_run(web,banks,input_ids,[config]*len(banks),False,trace=trace)
    return (res["bank"],res["trace"]) if trace else res["bank"]


def query(web,banks,input_ids,config,restore=None):
    return batch_run(web,banks,input_ids,[config]*len(banks),True,restore)


def load_all(path,web=None):
    path=Path(path)
    receipt=json.loads(path.read_bytes())
    pool=configs(web)
    for name in TRAINED:
        obj=torch.load(path.parent/"private"/(name+".pt"),map_location="cpu",weights_only=True)
        pool[name]=Config(name,obj["theta"])
    require({k:v.digest() for k,v in pool.items()}==receipt["candidate_sha256"],"Frozen bridge digest mismatch")
    return pool


def load_selected(path,web=None):
    rec=json.loads(Path(path).read_bytes())
    return load_all(path,web)[rec["selected"]]


def _forms(tier):
    return ("single","single_donor") if tier=="single" else ("A","C")


def _checks(train,dev,lang):
    require(train["split"]=="train" and dev["split"]=="dev" and len(lang)>=2,"Development-only artifacts required")
    coded=[]
    for p in (train,dev):
        rows=p["contexts"]
        require(len(rows)==4 and len({r["context_id"] for r in rows})==4 and len(set(p["candidates"]))==32,"Development count")
        keys={s for r in rows for s in r["key_names"]}
        require(len(keys)==8,"Repeated development key")
        coded.append((set(p["candidates"]),keys))
    require(not (coded[0][0]&coded[1][0] or coded[0][1]&coded[1][1]),"Training/selection identity overlap")
    return True


def _packed(web,requests,querying,trace=False):
    """Each job maps a stable key to (state, integer input sequence, configuration)."""
    buckets=defaultdict(list)
    for uid,(b,ids,cfg) in requests.items(): buckets[len(ids)].append((uid,b,ids,cfg))
    results={}
    for length,group in buckets.items():
        # Limit peak prefix-bank materialization on naturally longer chunks.
        cap=min(64,max(1,512//length))
        for j in range(0,len(group),cap):
            cutoff=ADVANCED_DEADLINE.get()
            if cutoff is not None and monotonic()>=cutoff: raise StageDeadline()
            block=group[j:j+cap]
            seq=torch.tensor([s[2] for s in block],dtype=torch.long)
            res=batch_run(web,torch.stack([s[1] for s in block]),seq,[s[3] for s in block],querying,trace=trace)
            for i,(uid,*_) in enumerate(block):
                val={k:x[i] for k,x in res.items() if k!="trace"}
                if trace: val["trace"]=[{k:x[i] for k,x in site.items()} for site in res["trace"]]
                results[uid]=val
    return results


def _native_row(vec,ids,target,foil):
    z=vec.double()
    ranks=z[ids]
    return dict(scores=ranks.tolist(),winner=int(vec.argmax()),candidate_winner=ids[int(ranks.argmax())],
                partition=float(z.logsumexp(0)),true=float(z[target]),foil=float(z[foil]))


def _compact_geom(traces):
    """Representation properties across distinct input keys with a common history assignment."""
    result=[]
    for (nm,s),d in traces.items():
        keys=torch.stack([x["key"] for x in d]).double()
        dense=torch.stack([x["dense_key"] for x in d]).double()
        gram=keys@keys.T
        eig=torch.linalg.eigvalsh(gram).clamp_min(0)
        probs=eig/eig.sum().clamp_min(1e-30)
        active=probs>0
        row=dict(model=nm,site=s+1,samples=len(keys),key_gram=gram.tolist(),
                 dense_key_gram=(dense@dense.T).tolist(),mean_sparse_dense_cosine=float((dense*keys).sum(-1).mean()),
                 effective_rank=float((-(probs[active]*probs[active].log()).sum()).exp()),
                 maximum_coherence=float(gram.triu(1).max()),mean_support=float(keys.ne(0).double().sum(-1).mean()))
        for field in ("error_before","error_after","contraction_defect","cap_delta","ideal_update_norm",
                      "post_cap_max","bank_norm","directional_beta","slot_rate_mean","prior_multiplier_mean"):
            delta_stat=field in ("error_before","error_after","contraction_defect","cap_delta","ideal_update_norm")
            has_delta=nm.rstrip("+-") in ("delta","writer_only","combined")
            if field in d[0] and (not delta_stat or has_delta):
                row[field]=[float(x[field]) for x in d]
        result.append(row)
    return result


def _score_state(web,rows_by_id,candidates,paths,stored,tier,endpoint):
    requests={}
    for uid,(model,ctx,assignment) in paths.items():
        facts=1 if tier=="single" else 2
        for f in range(facts):
            requests[(*uid,f)]=(stored[uid],ctx["queries"][f],model)
    answers=_packed(web,requests,True)
    saved=defaultdict(list)
    for (name,i,which,f),data in answers.items():
        row=rows_by_id[i]
        forms=_forms(tier)
        true=row["form"][forms[which]]["answers"][f]
        foil=row["form"][forms[1-which]]["answers"][f]
        meas=_native_row(data["logits"],candidates,true,foil)
        saved[name].append(dict(context_id=i,assignment=which,fact=f,target=true,other=foil,endpoint=endpoint,**meas))
    return saved


def measure(web,models,panel,rows,tier,geometry=False):
    paths={}
    forms=_forms(tier)
    for k,model in models.items():
        for ctx in rows:
            for i in range(2): paths[k,ctx["context_id"],i]=model,ctx,i
    stored={uid:web.initial_packets for uid in paths}
    tracebag=defaultdict(list)
    all_rows={r["context_id"]:r for r in rows}
    for j in range(1 if tier=="single" else 2):
        jobs={u:(stored[u],c["form"][forms[i]]["histories"][j],m) for u,(m,c,i) in paths.items()}
        data=_packed(web,jobs,False,trace=(True if geometry else "first") if j==0 else False)
        stored={u:r["bank"] for u,r in data.items()}
        if j==0:
            for (name,i,f),out in data.items():
                if f==0:
                    for s,frame in enumerate(out["trace"]): tracebag[name,s].append(frame)
    info=_compact_geom(tracebag)
    ans=_score_state(web,all_rows,panel["candidates"],paths,stored,tier,"0/immediate")
    if tier=="delays":
        for n in range(1,33):
            if n in (2,8,32):
                jobs={u:(stored[u],c["competing"][str(n)],m) for u,(m,c,_) in paths.items()}
                new={u:x["bank"] for u,x in _packed(web,jobs,False).items()}
                extra=_score_state(web,all_rows,panel["candidates"],paths,new,tier,str(n)+"/competing")
                for k,v in extra.items(): ans[k].extend(v)
            jobs={u:(stored[u],c["unrelated"][n-1],m) for u,(m,c,_) in paths.items()}
            stored={u:x["bank"] for u,x in _packed(web,jobs,False).items()}
            if n in (2,8,32):
                extra=_score_state(web,all_rows,panel["candidates"],paths,stored,tier,str(n)+"/unrelated")
                for k,v in extra.items(): ans[k].extend(v)
    return ans,info


def _metrics(rows):
    lookup={(r["context_id"],r["assignment"],r["fact"],r["endpoint"]):r for r in rows}
    components=[]
    for r in rows:
        twin=lookup[r["context_id"],1-r["assignment"],r["fact"],r["endpoint"]]
        require(twin["target"]==r["other"] and twin["other"]==r["target"],"Invalid crossed cue bookkeeping")
        contrast=(r["true"]-r["foil"])-(twin["foil"]-twin["true"])
        ce=r["partition"]-r["true"]
        components.append((ce,max(0.,1-contrast),.5*contrast,r["candidate_winner"]==r["target"],
                           r["winner"]==r["target"],twin["candidate_winner"]==r["target"],twin["winner"]==r["target"]))
    means=[sum(col)/len(col) for col in zip(*components,strict=True)]
    return dict(zip(("ce","hinge","margin","candidate","full","swapped_candidate","swapped_full"),means,strict=True))


def _intact(base,rows,tier):
    """Correct ordinary stream and same queries, both crossed conditions; no bank interface."""
    jobs=defaultdict(list)
    for ctx in rows:
        for idx,form in enumerate(_forms(tier)):
            spec=ctx["form"][form]
            for f in range(1 if tier=="single" else 2):
                ids=sum(spec["histories"],[])+ctx["queries"][f]
                jobs[len(ids)].append((ids,spec["answers"][f],ctx["context_id"],idx,f))
    out=[]
    for pairs in jobs.values():
        for i in range(0,len(pairs),8):
            chunk=pairs[i:i+8]
            toks=torch.tensor([e[0] for e in chunk])
            vec=base(input_ids=toks,use_cache=False).logits[:,-1]
            out.extend(dict(context_id=ctx,assignment=a,fact=f,target=t,winner=int(v.argmax()))
                       for v,(_,t,ctx,a,f) in zip(vec,chunk,strict=True))
    return out


def _regularization(geo,model):
    first=next(r for r in geo if r["model"]==model and r["site"]==1)
    g=torch.tensor(first["key_gram"],dtype=torch.float64)
    return float(g.triu(1).square().sum()/(len(g)*(len(g)-1)/2)) if len(g)>1 else 0.


def _kl(teacher,student):
    p=teacher.double().log_softmax(-1)
    return float((p.exp()*(p-student.double().log_softmax(-1))).sum())


def _hash(value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _write(sink,value):
    sink.write(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n")
    sink.flush()


def _adam(model,state,delta,hi,lo):
    m,v,t=state
    t+=1
    grad=delta*(hi-lo)/(2*EPS)
    m=.9*m+.1*grad
    v=.999*v+.001*grad.square()
    z=model.theta-RATE*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1e-6)
    z=z*min(1.,LIMIT/max(1.e-9,float(z.norm())))
    return Config(model.name,z),(m,v,t)


def _tier_fits(web,panel,models,states,rng,tier,lang,log,raw,step_offset):
    for step in range(2):
        group=panel["contexts"][2*step:2*step+2]
        delta=(torch.randint(2,(16,),generator=rng)*2-1).float()
        probes={name+sign:Config(name,models[name].theta+factor*EPS*delta)
                for name in TRAINED for sign,factor in (("+",1),("-",-1))}
        preds,geo=measure(web,probes,panel,group,tier)
        prompt=lang[(step_offset+step)%len(lang)]
        tokens=prompt["tokens"][:-1]
        require(len(tokens)>0,"Empty intact preservation prompt")
        teacher=web.base(input_ids=torch.tensor([tokens]),use_cache=False).logits[0,-1].clone()
        jobs={k:(torch.zeros_like(web.initial_packets),tokens,m) for k,m in probes.items()}
        language=_packed(web,jobs,True)
        obj={}
        for label,res in preds.items():
            met=_metrics(res)
            kl=_kl(teacher,language[label]["logits"])
            reg=_regularization(geo,label)
            theta=float(probes[label].theta.square().sum())
            obj[label]=dict(**met,language_kl=kl,coherence_penalty=reg,parameter_norm_squared=theta,
                            loss=met["ce"]+.25*met["hinge"]+.5*kl+.02*reg+.005*theta)
            for r in res: _write(raw,dict(tier=tier,step=step+1,config=label,**r))
        for name in TRAINED:
            models[name],states[name]=_adam(models[name],states[name],delta,obj[name+"+"]["loss"],obj[name+"-"]["loss"])
        _write(log,dict(tier=tier,step=step+1,contexts=[r["context_id"] for r in group],language_trial=prompt["trial_id"],
                        perturbation=delta.tolist(),objectives=obj,post_sha256={n:models[n].digest() for n in TRAINED}))


@torch.inference_mode()
def train_select(base,web,training,dev,language,outdir,deadline=None):
    """Accept only development splits. deadline is an optional absolute time.monotonic() cursor."""
    _checks(training,dev,language)
    require(web.base is base,"Frozen base mismatch")
    dest=Path(outdir); dest.mkdir(parents=True,exist_ok=True)
    private=dest/"private"; private.mkdir(exist_ok=True)
    require(not (dest/"selection.json").exists() and all(not (private/(n+".pt")).exists() for n in TRAINED),
            "Fresh candidate destination required")
    start=monotonic()
    stop=min(start+TIER_LIMIT,deadline if deadline is not None else float("inf"))
    models=configs()
    states={n:(torch.zeros(16),torch.zeros(16),0) for n in TRAINED}
    rng=torch.Generator().manual_seed(SEED)
    intact_controls={k:_intact(base,dev["contexts"],k) for k in ("single","crossed")}
    intact_dev={k:sum(x["winner"]==x["target"] for x in val)/len(val)>=.8 for k,val in intact_controls.items()}
    gates={}; trained=[]; prior_ok=True
    saved_pool=None
    with (dest/"bridge_updates.jsonl").open("x",encoding="utf8",newline="\n") as log,(dest/"bridge_train.jsonl").open(
            "x",encoding="utf8",newline="\n") as raw,(dest/"bridge_dev.jsonl").open("x",encoding="utf8",newline="\n") as ds,(
            dest/"bridge_geometry.jsonl").open("x",encoding="utf8",newline="\n") as gs:
        for stage_id,tier in enumerate(STAGES):
            # All advanced time checks are fixed before scoring. Save the last complete dev evaluation on a block.
            remaining=stop-monotonic()
            needed={"single":0,"crossed":420,"delays":1250}[tier]
            if not prior_ok or remaining<needed:
                gates[tier]=dict(status="BLOCKED",reason="previous_gate" if not prior_ok else "time_reserve")
                prior_ok=False
                continue
            intact=intact_controls["single" if tier=="single" else "crossed"]
            marker=ADVANCED_DEADLINE.set(stop-80 if stage_id else None)
            try:
                _tier_fits(web,training,models,states,rng,tier,language,log,raw,2*stage_id)
                pred,geom=measure(web,models,dev,dev["contexts"],tier,geometry=True)
            except StageDeadline:
                gates[tier]=dict(status="BLOCKED",reason="advanced_time_reserve",partial_rows_preserved=True)
                prior_ok=False
                continue
            finally:
                ADVANCED_DEADLINE.reset(marker)
            metrics={}
            for name,rows in pred.items():
                metrics[name]=_metrics(rows)
                for row in rows: _write(ds,dict(tier=tier,config=name,**row))
            for g in geom: _write(gs,dict(tier=tier,**g))
            chosen=min(NAMES,key=lambda n:metrics[n]["ce"])
            stat=metrics[chosen]
            intact_acc=sum(r["target"]==r["winner"] for r in intact)/len(intact)
            endpoints={ep:_metrics([r for r in pred[chosen] if r["endpoint"]==ep]) for ep in sorted({r["endpoint"] for r in pred[chosen]})}
            restricted=all(x["candidate"]>=.5 and x["margin"]>0 for x in endpoints.values())
            full=all(x["full"]>=.25 for x in endpoints.values())
            prior_ok=restricted and (full or intact_acc<.8)
            gates[tier]=dict(status="PASS" if prior_ok else "FAIL",progression_scope="both" if intact_acc>=.8 else "candidate_only",
                             restricted=restricted,unrestricted=full and intact_acc>=.8,
                             intact_competent=intact_acc>=.8,intact_full_accuracy=intact_acc,intact_rows=intact,
                             selected=chosen,metrics=metrics,endpoints=endpoints,remaining_seconds=stop-monotonic())
            trained.append(tier)
            saved_pool=dict(models)
            checkpoint=private/tier
            checkpoint.mkdir(exist_ok=False)
            for name in TRAINED:
                with (checkpoint/(name+".pt")).open("xb") as fout: torch.save(dict(theta=saved_pool[name].theta),fout)
            with (dest/("bridge_complete_"+tier+".json")).open("x",encoding="utf8",newline="\n") as fout:
                _write(fout,dict(tier=tier,selected=chosen,gate=gates[tier]["status"],seconds=monotonic()-start,
                                 candidate_sha256={k:v.digest() for k,v in saved_pool.items()}))
    require(saved_pool is not None,"Missing completed immediate training stage")
    last=trained[-1]; chosen=gates[last]["selected"]
    receipt=dict(selected=chosen,tier=last,trained_tiers=trained,gates=gates,seed=SEED,
                 intact_development_qualified=intact_dev,intact_development_controls=intact_controls,
                 selected_sha256=saved_pool[chosen].digest(),candidate_sha256={k:v.digest() for k,v in saved_pool.items()},
                 selection_metric="lowest mean own native full-vocabulary CE; ties in baseline-first declared order",
                 tie_order=list(NAMES),training_sha256=_hash(training),dev_sha256=_hash(dev),language_sha256=_hash(language),
                 seconds=monotonic()-start)
    for n in TRAINED:
        with (private/(n+".pt")).open("xb") as out: torch.save(dict(theta=saved_pool[n].theta),out)
    with (dest/"selection.json").open("x",encoding="utf8",newline="\n") as out:
        json.dump(receipt,out,indent=2,allow_nan=False);out.write("\n")
    return saved_pool[chosen],receipt
