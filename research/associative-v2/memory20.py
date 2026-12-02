"""Bounded intrinsic associative matrix between independent Qwen forwards."""
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


KINDS=("delta-linear","delta-gated","additive-gated","ungated-write")
SEEDS=(201,202)


@dataclass
class Features:
    key: torch.Tensor
    value: torch.Tensor
    context: torch.Tensor


def features(runtime, sequences):
    """No labels, token identities as indexes, or saved history enter the three features."""
    chunks=runtime.features(sequences)
    # Index 1 is a fixed structural position in all registered fact and query grammars.
    # A single-token chunk can still be processed by using its only position.
    return Features(torch.stack([c.anchored[min(1,len(c.anchored)-1)] for c in chunks]).detach().float(),
                    torch.stack([c.anchored[-1] for c in chunks]).detach().float(),
                    torch.stack([c.last for c in chunks]).detach().float())


def write_features(runtime,sequences):
    """Same contextualized selectors as the query, computed through just the first block."""
    rows=runtime.lexical(sequences)
    keys,values=zip(*rows,strict=True)
    v=torch.stack(values).detach().float()
    return Features(torch.stack(keys).detach().float(),v,v)


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def bounded_update(state,key,value,beta,cap,*,additive=False):
    """One physical state [batch,value width,key width]. Return a new state."""
    prediction=torch.bmm(state,key.unsqueeze(2)).squeeze(2)
    update=value if additive else value-prediction
    proposed=state+(beta.reshape(-1,1)*update).unsqueeze(2)*key.unsqueeze(1)
    scale=(cap/proposed.flatten(1).norm(dim=1).clamp_min(1e-8)).clamp_max(1)
    return proposed*scale[:,None,None]


class LowRank(nn.Module):
    def __init__(self, dim_in, dim_out, rank):
        super().__init__()
        self.down=nn.Linear(dim_in,rank,bias=False)
        self.up=nn.Linear(rank,dim_out,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.up(self.down(x))


class Memory(nn.Module):
    """Only the matrix returned by write is passed to the next chunk, by the caller."""
    def __init__(self,width,kind="delta-gated",seed=201,key_dim=64,rank=16):
        super().__init__()
        if kind not in KINDS or not 1<=rank<=min(width,key_dim):
            raise ValueError("Unknown variant or invalid rank")
        self.width,self.kind,self.seed,self.key_dim,self.rank=width,kind,seed,key_dim,rank
        self.value_norm=math.sqrt(width)
        self.cap=4*self.value_norm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            fixed=torch.randn(width,key_dim)/math.sqrt(width)
            self.register_buffer("base_key",fixed)
            self.wk=LowRank(width,key_dim,rank)
            self.wq=LowRank(width,key_dim,rank)
            self.wv=LowRank(2*width,width,rank)
            self.bridge=LowRank(width,width,rank)
            self.write_gate=nn.Linear(width,1) if kind!="ungated-write" else None
            if self.write_gate is not None:
                nn.init.zeros_(self.write_gate.weight); nn.init.constant_(self.write_gate.bias,2.2)
            self.read_gate=nn.Linear(width,1) if kind!="delta-linear" else None
            if self.read_gate is not None:
                nn.init.zeros_(self.read_gate.weight); nn.init.zeros_(self.read_gate.bias)
            self.gain=nn.Parameter(torch.tensor(0.0))

    def initial(self,batch):
        return self.base_key.new_zeros(batch,self.width,self.key_dim)

    def address(self,feature,*,read=False):
        x=unit(feature)*self.value_norm
        transform=self.wq if read else self.wk
        return unit(x@self.base_key+transform(x))

    def write(self,state,key,value,context):
        k=self.address(key)
        lex=unit(value)*self.value_norm
        ctx=unit(context)*self.value_norm
        # A full-width lexical identity path and a shared trainable contextual transform.
        v=unit(lex+self.wv(torch.cat((lex,unit(key)*self.value_norm),dim=1)))*self.value_norm
        beta=state.new_ones(len(k)) if self.write_gate is None else self.write_gate(ctx).sigmoid().flatten()
        return bounded_update(state,k,v,beta,self.cap,additive=self.kind=="additive-gated")

    def query(self,state,key,residual):
        u=self.address(key,read=True)
        r=torch.bmm(state,u.unsqueeze(2)).squeeze(2)
        # All shared transforms are bias-free on r so zero-state restoration is exact.
        direction=(r+self.bridge(r))/self.value_norm
        strength=2*self.gain.sigmoid()
        if self.read_gate is not None:
            q=unit(residual)*self.value_norm
            strength=strength*torch.sigmoid(self.read_gate(q)+4*(r.norm(dim=1,keepdim=True)/self.value_norm-.5))
        # Euclidean radius is bounded by two times the native input residual norm.
        direction=direction/direction.norm(dim=1,keepdim=True).clamp_min(1)
        return residual+residual.norm(dim=1,keepdim=True)*strength*direction

    def save(self,path):
        with Path(path).open("xb") as stream:
            torch.save({"config":{"width":self.width,"kind":self.kind,"seed":self.seed,
                                  "key_dim":self.key_dim,"rank":self.rank},
                        "state":self.state_dict()},stream)

    @classmethod
    def load(cls,path):
        receipt=torch.load(path,weights_only=True,map_location="cpu")
        result=cls(**receipt["config"])
        result.load_state_dict(receipt["state"],strict=True)
        return result.eval()
