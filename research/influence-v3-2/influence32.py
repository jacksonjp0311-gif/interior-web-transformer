"""Two native residual policies. No target, token selector, history or token mask."""
from hashlib import sha256

import torch
from torch.nn.functional import normalize
import paths32
from native30 import lookup
from ordered25 import BATCH, CAP, features, winners
from reader31 import generate as baseline
from termination32 import stop_signal

POLICIES = ("span", "contrast")
RADIUS = .30


def digest(delta):
    return sha256(delta.contiguous().numpy().astype("<f4",copy=False).tobytes()).hexdigest()


@torch.no_grad()
def metric(rt):
    """Regularized covariance of all frozen final-head rows, without token labels."""
    W = rt.head_weight
    d = rt.base.output_norm.flatten().float()
    gram = torch.zeros(len(d),len(d),dtype=torch.float64)
    total = torch.zeros_like(d,dtype=torch.float64)
    for i in range(0,len(W),8192):
        rt.check_deadline()
        x = (W[i:i+8192]*d).double()
        total += x.sum(0)
        gram.addmm_(x.T,x)
    gram /= len(W)
    gram -= torch.outer(total/len(W),total/len(W))
    gram.diagonal().add_(.15*gram.diagonal().mean().clamp_min(1e-12))
    return torch.linalg.cholesky(gram).float()


def span(x):
    return x.amax(1)-x.amin(1)


class Influence:
    """Immutable shared metric. The currently addressed raw vector supplies content."""
    def __init__(self,name,factor):
        if name not in POLICIES:
            raise ValueError("Unknown intervention")
        self.name,self.factor = name,factor

    @torch.no_grad()
    def apply(self,rt,h,r,on):
        delta,amount = torch.zeros_like(h),h.new_zeros(len(h))
        if not on.any():
            return delta,amount
        x,v = h[on],r[on]
        norm = x.norm(dim=1,keepdim=True)
        # Precondition dense numerical content, reducing average off-direction
        # logit variation per unit of alignment with the memory vector.
        d = normalize(torch.cholesky_solve(v.T,self.factor).T,dim=1)*norm
        a = rt.head(x)
        scale = (x.square().mean(1,keepdim=True)+rt.base.config.eps).rsqrt()
        b = torch.nn.functional.linear(d*scale*rt.base.output_norm,rt.head_weight)
        # If a proposed read is weak, do not bypass any membership checks.
        if self.name=="span":
            t = (.24/(.24+span(a)+span(b))).clamp_max(RADIUS)
        else:
            # Smooth contrast on the entire vocabulary. No choice of token ID.
            w = rt.head(v).softmax(1)
            u = a-(a*w).sum(1,keepdim=True)
            slope = b-(b*w).sum(1,keepdim=True)
            t = a.new_zeros(len(a))
            for _ in range(5):
                logits = 2*(u+t[:,None]*slope)
                gap = .5*logits.logsumexp(1)
                descent = -(logits.softmax(1)*slope).sum(1)
                t = (t+(gap-.01).clamp_min(0)/descent.clamp_min(.01)).clamp(
                    min=1e-5,max=RADIUS)
        delta[on] = t[:,None]*d
        amount[on] = t
        if not torch.isfinite(delta).all():
            raise ArithmeticError("Invalid displacement")
        return delta,amount


@torch.no_grad()
def generate(rt,net,memories,queries,scratch=None,capture=None):
    if not isinstance(net,Influence):
        return baseline(rt,net,memories,queries,scratch)
    # capture belongs only to the measurement harness. Generation never reads it.
    out,logs = [[] for _ in queries],[[] for _ in queries]
    cursor = torch.zeros(len(queries),dtype=torch.uint8)
    for p in range(CAP):
        rows = (cursor==p).nonzero().flatten().tolist()
        if not rows:
            break
        f = features(rt,[tuple(queries[i])+tuple(out[i]) for i in rows],scratch)
        for k in range(0,len(rows),BATCH):
            ix = rows[k:k+BATCH]
            h = torch.stack([x[0] for x in f[k:k+BATCH]])
            raw,end,conf,member,status = lookup([memories[i] for i in ix],[queries[i] for i in ix],p)
            on = member & (conf>0)
            delta,t = net.apply(rt,h,raw,on)
            z = h+delta
            chosen = list(winners(rt,z))
            raw_top = rt.head(raw).argmax(1)
            for j,i in enumerate(ix):
                y,runner,gap = chosen[j]
                out[i].append(y)
                signal = stop_signal(memories[i],queries[i],p,bool(on[j]),float(end[j]))
                cursor[i] = (p+1) | (128 if on[j] and signal>0 else 0)
                logs[i].append(dict(winner=y,runner=runner,lead=gap,raw=int(raw_top[j]),
                    member=bool(member[j]),confidence=float(conf[j]),status=status[j],
                    raw_stop=float(end[j]),stop=signal,active=bool(on[j]),g=float(on[j]),
                    alpha=float(t[j]),base_norm=float(h[j].norm()),delta_norm=float(delta[j].norm()),
                    displacement_sha256=digest(delta[j])))
                if capture is not None:
                    capture[i,p] = delta[j].clone()
    return out,logs


def recall(memory,net,query):
    out,steps=generate(memory.rt,net,[memory],[query])
    return out[0] if steps[0][0]["active"] else None
