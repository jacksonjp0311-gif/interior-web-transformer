"""Frozen native Qwen queries with an optional first-splice read-output correction."""
import hashlib
import json
from pathlib import Path

import torch


NAMES=("identity","regularized")


def require(ok,message):
    if not ok: raise ValueError(message)


class ReadAdapter:
    """A rank-r correction with fixed development-only input/output bases and r² fitted coefficients."""

    def __init__(self,name,directions_in,directions_out,theta):
        require(name in NAMES,"Unknown native reader")
        require(directions_in.ndim==2 and directions_in.shape==directions_out.shape and
                theta.shape==(directions_in.size(0),)*2 and directions_in.size(0)>0,"Invalid correction dimensions")
        self.name=name
        self.left=directions_in.detach().to(dtype=torch.float32,device="cpu").contiguous()
        self.right=directions_out.detach().to(dtype=torch.float32,device="cpu").contiguous()
        self.theta=theta.detach().to(dtype=torch.float32,device="cpu").contiguous()
        require(all(torch.isfinite(t).all() for t in (self.left,self.right,self.theta)),"Nonfinite correction")

    def coefficients(self,theta):
        return ReadAdapter(self.name,self.left,self.right,theta)

    def project(self,mix,original):
        require(mix.shape==original.shape and mix.size(-1)==self.left.size(1),"Unexpected frozen read feature")
        adjustment=((mix.float()@self.left.T)@self.theta.T)@self.right
        baseline=mix if self.name=="identity" else original
        return (baseline.float()+adjustment).to(original.dtype)

    def digest(self):
        h=hashlib.sha256()
        h.update(self.name.encode("ascii"))
        for tensor in (self.left,self.right,self.theta):
            h.update(json.dumps([list(tensor.shape),str(tensor.dtype)]).encode("ascii"))
            h.update(tensor.numpy().tobytes(order="C"))
        return h.hexdigest()

    def save_private(self,path):
        with Path(path).open("xb") as sink:
            torch.save(dict(name=self.name,directions_in=self.left,directions_out=self.right,
                            theta=self.theta,digest=self.digest()),sink)


def load_candidate(path,expected_digest=None):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    obj=ReadAdapter(payload["name"],payload["directions_in"],payload["directions_out"],payload["theta"])
    require(payload["digest"]==obj.digest() and (expected_digest is None or obj.digest()==expected_digest),
            "Native candidate digest mismatch")
    return obj


def load_selected(selection_path,private_dir=None):
    selection_path=Path(selection_path)
    record=json.loads(selection_path.read_bytes())
    name=record["selected"]
    if name=="original":
        require(record["selected_sha256"] is None,"Original selection has an unexpected candidate digest")
        return None
    require(name in NAMES and record["selected_sha256"]==record["trained_sha256"][name],"Unknown selection")
    folder=Path(private_dir) if private_dir is not None else selection_path.parent/"private"
    return load_candidate(folder/(name+".pt"),record["selected_sha256"])


@torch.inference_mode()
def native_ensemble(web,candidates,banks,input_ids):
    """Run all alternatives through the actual suffix on the same native input, in order."""
    require(banks.ndim==3 and input_ids.ndim==2 and input_ids.shape[0]==len(banks)>0 and input_ids.size(1)>0,
            "Expected one incoming bank and one ordinary input per lane")
    require(input_ids.dtype==torch.long and banks.device.type=="cpu" and input_ids.device.type=="cpu",
            "Pinned CPU path requires CPU banks and token IDs")
    require(candidates and len(banks)*len(candidates)<=96,"Native alternative pack exceeds 96 lanes")
    require(not any(m.training for m in web.modules()) and not any(p.requires_grad for p in web.parameters()),
            "Base and historical splice parameters must be frozen")
    candidates=list(candidates)
    batch=len(banks)
    seen=0
    def apply_corrections(_,args,output):
        nonlocal seen
        seen+=1
        require(seen==1 and output.shape[0]==batch*len(candidates),"Unexpected first read call")
        mix=args[0]
        out=[]
        for i,candidate in enumerate(candidates):
            span=slice(i*batch,(i+1)*batch)
            original=output[span]
            if candidate is None:
                out.append(original)
            else:
                corrected=candidate.project(mix[span,-1:],original[:,-1:])
                out.append(torch.cat((original[:,:-1],corrected),dim=1))
        return torch.cat(out,dim=0)
    prior=web.packet_state
    metrics=getattr(web,"last_metrics",None)
    handle=web.splices[0].read["output"].register_forward_hook(apply_corrections)
    try:
        web.packet_state=banks.repeat(len(candidates),1,1)
        raw=web(input_ids.repeat(len(candidates),1))
        logits=raw[:,-1].detach()
        require(seen==1 and logits.ndim==2 and torch.isfinite(logits).all(),"Invalid native output logits")
        return [s.clone() for s in logits.split(batch,dim=0)]
    finally:
        handle.remove()
        web.packet_state=prior
        if metrics is not None: web.last_metrics=metrics


def native_sequence(web,candidate,banks,input_ids):
    """First-boundary projection at the final position only, followed by exact native logits."""
    return native_ensemble(web,[candidate],banks,input_ids)[0]


def native_query(web,candidate,banks,query_ids):
    require(query_ids.ndim==2 and query_ids.shape[1]==1,"Expected independent one-token reset query")
    return native_sequence(web,candidate,banks,query_ids)
