"""Observe and intervene at the first frozen Qwen packet read, at the single query 100."""
import math

import torch
from torch.nn import functional as F


QUERY = 100
MODES = ("ordinary", "shared", "uniform", "oracle", "no_write", "identity", "patch")
STAGES = ("pre", "write_logits", "mask", "write_weights", "deposit", "post", "read_logits",
          "alpha", "mix", "projected", "injected", "residual")
TERMS = ("content", "routing", "projected_content", "projected_routing")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def _observe(web, banks, h):
    splice = web.splices[0]
    fields, handles = {}, []
    require(banks.ndim == 3 and len(banks) > 0, "Expected per-lane matrix of incoming packets")

    def record(name):
        def hook(module, args, out):
            require(name not in fields and out.ndim == 3 and out.size(1) == 1, "Invalid query projection")
            fields[name] = out[:, 0].detach().clone()
            if name == "projected":
                fields["mix"] = args[0][:, 0].detach().clone()
        return hook

    def after_first(module, args, out):
        hidden, incoming = args
        obs = fields
        require("post" not in obs and hidden.shape[1] == incoming.shape[1] == 1, "Invalid first site")
        residual, outgoing, attention = out
        obs["h"] = hidden[:,0].detach().clone()
        obs["pre"] = incoming[:,0].detach()
        require(torch.equal(obs["pre"],banks), "Incoming bank mismatch")
        top, indices = (obs["write_logits"]/module.temperature).topk(module.top_k,dim=-1)
        obs["selected"] = indices
        obs["write_weights"] = torch.zeros_like(obs["write_logits"]).scatter(-1,indices,top.softmax(-1))
        obs["mask"] = torch.zeros_like(obs["write_logits"]).scatter(-1,indices,1.)
        raw = obs["write_weights"].unsqueeze(-1)*obs["write_value"][:,None,:]
        obs["deposit"] = raw/raw.norm(dim=-1,keepdim=True).clamp_min(1.)
        obs["post"] = outgoing[:,0].detach()
        require(torch.allclose(.9*obs["pre"]+.1*obs["deposit"],obs["post"],atol=1e-7,rtol=1e-6),
                "First query write recurrence differs")
        logits = (obs["q"][:,None,:] @ obs["post"].transpose(1,2)).squeeze(1)
        obs["read_logits"] = logits / math.sqrt(hidden.shape[-1])
        obs["alpha"] = attention[:,0,0].detach()
        if not torch.allclose(obs["read_logits"].softmax(-1),obs["alpha"],atol=2e-7,rtol=1e-6):
            raise ValueError("Dense read attention mismatch")
        obs["injected"] = obs["projected"].to(hidden.dtype)
        obs["residual"] = residual[:,0].detach().clone()
        require(torch.equal(obs["h"]+obs["injected"],obs["residual"]), "First residual addition differs")
        require(torch.allclose(_mix(obs["alpha"],obs["post"]),obs["mix"],atol=2e-7,rtol=1e-6),
                "Attention-weighted mixture differs")

    prior, metrics = web.packet_state, getattr(web,"last_metrics",None)
    try:
        handles.append(splice.write["address"].register_forward_hook(record("write_logits")))
        handles.append(splice.write["value"].register_forward_hook(record("write_value")))
        handles.append(splice.read["query"].register_forward_hook(record("q")))
        handles.append(splice.read["output"].register_forward_hook(record("projected")))
        handles.append(splice.register_forward_hook(after_first))
        if h is None:
            web.packet_state = banks
            tokens = torch.full((len(banks),1),QUERY,dtype=torch.long,device=banks.device)
            fields["logits"] = web(tokens)[:,0]
        else:
            hidden = h.expand(len(banks),-1)
            splice(hidden[:,None,:],banks[:,None,:,:])
    finally:
        for handle in handles:
            handle.remove()
        web.packet_state = prior
        if metrics is not None:
            web.last_metrics = metrics
    return fields


@torch.inference_mode()
def capture(web, banks):
    return _observe(web,banks,None)


@torch.inference_mode()
def capture_first(web, banks, zero_h):
    """Exact first-splice module entry, with a pre-read residual measured on the fixed query."""
    require(zero_h.ndim==2 and len(zero_h) in (1,len(banks)), "Invalid pre-read hidden state")
    return _observe(web,banks,zero_h)


def _unit_sum(x):
    return F.normalize(x.sum(1),dim=-1)


def features(obs):
    return {name:(_unit_sum(obs[name]) if name in ("pre","post","deposit") else obs[name]) for name in STAGES}


def _mix(alpha, values):
    return (alpha.unsqueeze(1) @ values).squeeze(1)


def zero_anchor(obs):
    require(len(obs["alpha"])==1 and torch.count_nonzero(obs["pre"])==0,"Expected literal singleton zero bank")
    norm=obs["injected"][0].double().norm().item()
    require(math.isfinite(norm) and norm>0, "Undefined positive norm anchor")
    return dict(alpha=obs["alpha"].clone(),norm=norm)


def derive_oracle(ref1,ref2):
    """One slot per candidate from two independent class-balanced reference contexts."""
    require(ref1.shape==ref2.shape and ref1.ndim==3 and len(ref1)==32,"Expected two complete reference contexts")
    a,b=ref1.double(),ref2.double()
    contrasts=((a-a.mean(0))+(b-b.mean(0)))*.5
    return contrasts.norm(dim=-1).argmax(dim=-1)


def norm_match(x, target):
    """Preserve the direction and point a zero input to zero with no invented direction."""
    z=x.double()
    norms=z.norm(dim=-1,keepdim=True)
    scale=torch.where(norms>0,target/norms.clamp_min(torch.finfo(z.dtype).tiny),0.)
    return (z*scale).to(x.dtype)


@torch.inference_mode()
def interventions(web,obs,anchor,oracle_ids,patch=None):
    """Calculate the first residual and first outgoing bank for each frozen intervention."""
    splice=web.splices[0]
    h, p, b=obs["h"],obs["pre"],obs["post"]
    n,slots,d=b.shape
    ids=torch.as_tensor(oracle_ids,device=b.device,dtype=torch.long)
    require(ids.shape==(n,) and (ids>=0).all() and (ids<slots).all(),"Invalid recipient oracle slots")
    shared=anchor["alpha"].expand(n,-1)
    require(shared.shape==(n,slots),"Shared attention shape")
    no_write_alpha=((obs["q"][:,None] @ p.transpose(1,2))/math.sqrt(d)).squeeze(1).softmax(-1)
    project=splice.read["output"]
    proposed={
        "ordinary":obs["injected"],
        "shared":project(_mix(shared,b)).to(h.dtype),
        "uniform":project(b.mean(1)).to(h.dtype),
        "oracle":project(b[torch.arange(n,device=b.device),ids]).to(h.dtype),
        "no_write":project(_mix(no_write_alpha,p)).to(h.dtype),
        "identity":obs["mix"].to(h.dtype),
    }
    if patch is not None:
        require(patch.shape==h.shape and torch.count_nonzero(p)==0,"Patch needs a common zero side state")
        proposed["patch"]=patch.to(h.dtype)
    result={}
    for name,raw in proposed.items():
        matched=norm_match(raw,anchor["norm"])
        result[name]=dict(raw=raw,matched=matched,raw_residual=h+raw,matched_residual=h+matched,
                          outgoing=p if name=="no_write" else b)
    return result


@torch.inference_mode()
def native_paths(web,banks,variants,names,max_lanes=96):
    """Batch independently specified read interventions with a hard per-forward lane bound.

    Only the no-write condition substitutes the outgoing bank; all other arms
    preserve that lane's actual bank in the instrumented forward.
    """
    names=list(names)
    require(len(set(names))==len(names) and max_lanes>0 and len(banks)>0,"Invalid native intervention pack")
    results={k:[] for k in names}
    for mode,scale in names:
        require(mode in variants and scale in ("raw","matched"),"Unknown mode or scale")
        if mode=="patch":
            require(torch.count_nonzero(banks)==0,"Patch path must use a common incoming zero bank")
    prior,metrics=web.packet_state,getattr(web,"last_metrics",None)
    try:
        for start in range(0,len(banks),max_lanes):
            end=min(start+max_lanes,len(banks))
            span=slice(start,end)
            n=end-start
            pack=max_lanes//n
            for off in range(0,len(names),pack):
                labels=names[off:off+pack]
                vectors=torch.cat([variants[mode][scale][span] for mode,scale in labels])
                stored=banks[span].repeat(len(labels),1,1)
                skip=torch.tensor([m=="no_write" for m,_ in labels],device=banks.device).repeat_interleave(n)
                seen=0

                def override(_,args,out):
                    nonlocal seen
                    seen+=1
                    h, incoming=args
                    _, updated,attention=out
                    outgoing=torch.where(skip[:,None,None,None],incoming,updated)
                    return h+vectors.to(h)[:,None,:],outgoing,attention

                handle=web.splices[0].register_forward_hook(override)
                try:
                    web.packet_state=stored
                    tokens=torch.full((len(stored),1),QUERY,dtype=torch.long,device=banks.device)
                    logits=web(tokens)[:,0]
                    require(seen==1 and torch.isfinite(logits).all(),"Invalid counterfactual forward")
                    for j,label in enumerate(labels):
                        results[label].append(logits[j*n:(j+1)*n].clone())
                finally:
                    handle.remove()
    finally:
        web.packet_state=prior
        if metrics is not None:
            web.last_metrics=metrics
    return {k:torch.cat(rows,dim=0) for k,rows in results.items()}


@torch.inference_mode()
def intact_displacement(base,histories):
    """Untouched Qwen layer-seven last-position displacement, intact history versus query alone."""
    def read(tokens):
        stored=[]
        def hook(_,args,out):
            tensor=out[0] if isinstance(out,tuple) else out
            stored.append(tensor[:,-1].clone())
        handle=base.model.layers[6].register_forward_hook(hook)
        try:
            answer=base(input_ids=tokens,use_cache=False).logits[:,-1].clone()
        finally:
            handle.remove()
        require(len(stored)==1,"Untouched layer 7 missing")
        return stored[0],answer

    q=torch.full((len(histories),1),QUERY,dtype=torch.long,device=histories.device)
    h0,reset=read(q[:1])
    h,intact=read(torch.cat((histories,q),dim=1))
    return h-h0,intact,reset


def decompose(web,a,b):
    """Exact symmetric product difference on written banks; ambient norms in float64."""
    x,y=a["post"].double(),b["post"].double()
    alpha,beta=a["alpha"].double(),b["alpha"].double()
    require(len(b["post"]) in (1,len(x)), "Decomposition control count")
    abar=(alpha+beta)*.5
    content=_mix(abar,x-y)
    routing=_mix(alpha-beta,(x+y)*.5)
    project=web.splices[0].read["output"]
    require(project.bias is None,"Linear output map expected for projected difference")
    W=project.weight.detach().double()
    pc,pr=F.linear(content,W),F.linear(routing,W)
    dm=a["mix"].double()-b["mix"].double()
    dp=a["projected"].double()-b["projected"].double()
    dh=a["h"].double()-b["h"].double()
    dr=a["residual"].double()-b["residual"].double()
    residual_error=(dm-content-routing).abs().amax(1)
    projected_error=(dp-pc-pr).abs().amax(1)
    addition_error=(dr-dh-pc-pr).abs().amax(1)
    # Softmax yields positive weights on every slot in the frozen path. xlogy
    # also supplies the conventional zero contribution in deterministic fixtures.
    eps=torch.finfo(abar.dtype).tiny
    js=.5*(torch.xlogy(alpha,alpha/abar.clamp_min(eps)).sum(1)+
           torch.xlogy(beta,beta/abar.clamp_min(eps)).sum(1))
    ma,mb=a["mask"].bool(),b["mask"].bool()
    def delta_norm(field):
        return (a[field].double()-b[field].double()).flatten(1).norm(dim=-1)
    columns=dict(content_norm=content.norm(dim=1),routing_norm=routing.norm(dim=1),delta_mix_norm=dm.norm(dim=1),
                 mix_cross_dot=(content*routing).sum(1),content_total_dot=(content*dm).sum(1),
                 routing_total_dot=(routing*dm).sum(1),mix_max_abs_error=residual_error,
                 projected_content_norm=pc.norm(dim=1),projected_routing_norm=pr.norm(dim=1),
                 delta_projected_norm=dp.norm(dim=1),projected_cross_dot=(pc*pr).sum(1),
                 projected_content_total_dot=(pc*dp).sum(1),projected_routing_total_dot=(pr*dp).sum(1),
                 projected_max_abs_error=projected_error,residual_max_abs_error=addition_error,
                 base_residual_delta_norm=dh.norm(dim=1),read_logits_delta_norm=delta_norm("read_logits"),
                 alpha_delta_norm=(alpha-beta).norm(dim=1),alpha_js_nats=js,pre_delta_norm=delta_norm("pre"),
                 post_delta_norm=(x-y).flatten(1).norm(dim=1),injection_delta_norm=delta_norm("injected"),
                 residual_delta_norm=delta_norm("residual"),write_mask_jaccard=((ma&mb).sum(1)/(ma|mb).sum(1)))
    require(torch.allclose(dm,content+routing,atol=2e-6,rtol=2e-5) and
            torch.allclose(dp,pc+pr,atol=2e-5,rtol=2e-5) and
            torch.allclose(dr,dh+pc+pr,atol=2e-5,rtol=2e-5),
            "Symmetric decomposition failed to reconstruct actual change")
    fields={k:v.tolist() for k,v in columns.items()}
    receipts=[{k:values[i] for k,values in fields.items()} for i in range(len(x))]
    return dict(content=content,routing=routing,projected_content=pc,projected_routing=pr),receipts
