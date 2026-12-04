"""Frozen linear map on normalized current-query and numerical memory features."""
import torch
from torch.nn.functional import normalize
import paths33
from influence32 import Influence, RADIUS, digest

POLICIES = ("difference","tangent")


def basis(h,r,factor):
    x=normalize(h,dim=1)
    u=normalize(r,dim=1)
    v=normalize(torch.cholesky_solve(r.T,factor).T,dim=1)
    return torch.stack((x,u,v),dim=2)


def predict(z,weights):
    return z @ z.new_tensor(weights)


def direction(z,weights,kind):
    x=z[:,:,0]
    f=predict(z,weights)
    if kind=="difference":
        d=f-x
    elif kind=="tangent":
        d=f-(x*f).sum(1,keepdim=True)*x
    elif kind=="raw":
        d=z[:,:,1]
    else:
        raise ValueError("Unregistered direction")
    return normalize(torch.where(d.norm(dim=1,keepdim=True)>1e-7,d,z[:,:,1]),dim=1)


def strength(a,b,w):
    # Same continuous criterion and five tangent steps as v3.2.
    u=a-(a*w).sum(1,keepdim=True)
    slope=b-(b*w).sum(1,keepdim=True)
    t=a.new_zeros(len(a))
    for _ in range(5):
        logits=2*(u+t[:,None]*slope)
        gap=.5*logits.logsumexp(1)
        descent=-(logits.softmax(1)*slope).sum(1)
        t=(t+(gap-.01).clamp_min(0)/descent.clamp_min(.01)).clamp(1e-5,RADIUS)
    return t


class Aligned(Influence):
    """Read-only policy. No intact representations, target IDs or cached states."""
    def __init__(self,factor,weights,kind):
        super().__init__("contrast",factor)
        if kind not in (*POLICIES,"raw") or len(weights)!=3:
            raise ValueError("Wrong alignment policy")
        self.weights=tuple(float(x) for x in weights)
        self.kind=kind

    @torch.no_grad()
    def apply(self,rt,h,r,on):
        delta,amount=torch.zeros_like(h),h.new_zeros(len(h))
        if not on.any():
            return delta,amount
        x,v=h[on],r[on]
        norm=x.norm(dim=1,keepdim=True)
        z=basis(x,v,self.factor)
        d=direction(z,self.weights,self.kind)
        a=rt.head(x)
        w=rt.head(v).softmax(1)
        scale=(x.square().mean(1,keepdim=True)+rt.base.config.eps).rsqrt()
        def radius(axis):
            b=torch.nn.functional.linear((axis*norm)*scale*rt.base.output_norm,rt.head_weight)
            return strength(a,b,w)
        # All directions see the identical budget on identical prefixes. Neither
        # the fit nor its shuffling can change the radius on a given input.
        t=torch.minimum(radius(z[:,:,1]),radius(z[:,:,2]))
        delta[on]=t[:,None]*(d*norm)
        amount[on]=t
        if not torch.isfinite(delta).all():
            raise ArithmeticError("Nonfinite intervention")
        return delta,amount
