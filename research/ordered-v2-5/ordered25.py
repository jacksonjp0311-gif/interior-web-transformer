"""Bounded native interface. No history or output IDs are held by a Stream."""

import torch

import paths25
from address25 import Core
from geometry24 import row_directions

CAP = 4
BATCH = 32


class Scratch:
    """Evaluation only. Reuse identical *current* forwards across experimental arms.

    Each new prefix must first have been generated. No STORE can populate the
    reset-query cache. None of these tables is needed by the single-stream API.
    """
    def __init__(self,rt):
        self.rt = rt
        self.query = {}
        self.store = {}
        self.roles = {}
        self.count = 0

    def residuals(self,seqs):
        self.count += len(seqs)
        missing = list(dict.fromkeys(tuple(x) for x in seqs if tuple(x) not in self.query))
        for t,f in zip(missing,self.rt.features(missing) if missing else [],strict=True):
            self.query[t] = (f.last.clone(),f.anchored[1].clone())
        return [self.query[tuple(x)] for x in seqs]

    def lexical(self,seqs):
        missing = list(dict.fromkeys(tuple(x) for x in seqs if tuple(x) not in self.store))
        if missing:
            self.store.update(zip(missing,self.rt.lexical(missing),strict=True))
        return [self.store[tuple(x)] for x in seqs]

    def report(self):
        return dict(distinct_query_prefixes=len(self.query),distinct_legacy_store_chunks=len(self.store),
                    current_query_requests=self.count,distinct_role_calls=len(self.roles))


def features(rt,seqs,scratch):
    if scratch is not None:
        return scratch.residuals(seqs)
    return [(f.last,f.anchored[1]) for f in rt.features(seqs)]


def unpack_role(record):
    return (record["key"],record["relation"],tuple(record["value"]))


class Interface:
    """Frozen weights and no per-stream data. Oracle spans are supplied outside deployment."""
    def __init__(self,rt,reader,selector,family,mode="learned"):
        self.rt,self.reader,self.selector = rt,reader,selector
        self.legacy = family=="v24"
        self.mode = mode
        self.core = None if self.legacy else Core(reader,family)
        self.size = reader.bytes_per_stream if self.legacy else self.core.bytes_per_stream

    def initial(self,n):
        s = (self.reader if self.legacy else self.core).initial(n)
        if s[0].numel()*s.element_size()!=self.size or self.size>523280:
            raise ValueError("Incorrect state size")
        return s

    def locate(self,ids,query,scratch=None):
        if self.mode=="fixed":
            return (1,3,() if query else (len(ids)-1,)) if len(ids)>=4 else None
        if self.mode!="learned":
            raise ValueError("Only development may supply diagnostic roles")
        if scratch is None:
            return self.selector.select(self.rt,ids,query)
        key = (self.reader.seed,query,tuple(ids))
        if key not in scratch.roles:
            scratch.roles[key] = self.selector.select(self.rt,ids,query)
        return scratch.roles[key]

    def addresses(self,ids,roles,p):
        pair = torch.tensor([[x[k],x[r]] for x,(k,r,_) in zip(ids,roles,strict=True)],dtype=torch.long)
        z = self.rt.base.embed(pair).float()
        return self.core.address(z[:,0],z[:,1],p)

    @torch.no_grad()
    def commit(self,state,chunks,roles):
        """Use only current tokens and current roles. Return write addresses for diagnostics."""
        traces = [[] for _ in chunks]
        for p in range(CAP):
            ix = [i for i,loc in enumerate(roles) if loc is not None and p<len(loc[2])]
            if not ix:
                break
            u = self.addresses([chunks[i] for i in ix],[roles[i] for i in ix],p)
            observed = [chunks[i][roles[i][2][p]] for i in ix]
            v = row_directions(self.rt,observed)*self.reader.value_norm
            final = torch.tensor([p+1==len(roles[i][2]) for i in ix])
            state[ix] = self.core.write(state[ix],u,v,final)
            for i,k in zip(ix,u,strict=True):
                traces[i].append(k.clone())
        return state,traces

    @torch.no_grad()
    def read(self,state,queries,roles,p,h,anchor):
        """Read position p with no target or prefix labels. Missing addresses leave h untouched."""
        if self.legacy:
            r = self.reader.retrieve(state,anchor)
            return self.reader.blend(r,h)[0],r,None,None,None
        idx = [i for i,loc in enumerate(roles) if loc is not None]
        r = torch.zeros_like(h)
        stop,conf = h.new_zeros(len(h)),h.new_full((len(h),),-3.)
        address = h.new_zeros((len(h),62))
        if idx:
            address[idx] = self.addresses([queries[i] for i in idx],[roles[i] for i in idx],p)
            r[idx],stop[idx],conf[idx] = self.core.read(state[idx],address[idx])
        z = self.reader.blend(r,h)[0]
        return torch.where((conf>0)[:,None],z,h),r,stop,conf,address


def winners(rt,z):
    logits = rt.head(z)
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Nonfinite native score")
    val,y = logits.max(1)
    logits.scatter_(1,y[:,None],-torch.inf)
    second,rival = logits.max(1)
    return zip(y.tolist(),rival.tolist(),(val.double()-second.double()).tolist(),strict=True)


@torch.no_grad()
def generate(rt,queries,interface=None,state=None,roles=None,scratch=None,diagnostics=True):
    """Greedy native generation. Inputs contain no gold length, target or candidates.

    The high bit marks termination, low bits count actual emitted tokens. The
    cursor is initialized locally and discarded on return, even on exceptions.
    """
    n = len(queries)
    cursor = torch.zeros(n,dtype=torch.uint8)
    generated,events = [[] for _ in queries],[[] for _ in queries]
    if interface is not None and not interface.legacy and roles is None:
        roles = [interface.locate(x,True,scratch) for x in queries]
    for p in range(CAP):
        ix = (cursor==p).nonzero().flatten().tolist()
        if not ix:
            break
        prompts = [tuple(queries[i])+tuple(generated[i]) for i in ix]
        encoded = features(rt,prompts,scratch)
        for offset in range(0,len(ix),BATCH):
            j = ix[offset:offset+BATCH]
            h,key = [torch.stack(xs) for xs in zip(*encoded[offset:offset+BATCH])]
            z,raw,stop,confidence,addresses = h,None,None,None,None
            if interface is not None:
                z,raw,stop,confidence,addresses = interface.read(
                    state[j],[queries[i] for i in j],None if roles is None else [roles[i] for i in j],p,h,key)
            native = list(winners(rt,z))
            raw_top = rt.head(raw).argmax(1).tolist() if diagnostics and raw is not None else [None]*len(j)
            for b,i in enumerate(j):
                y,rival,gap = native[b]
                generated[i].append(y)
                conf = float(confidence[b]) if confidence is not None else None
                active = conf>0 if conf is not None else interface is not None
                signal = float(stop[b]) if stop is not None else None
                end = active and signal is not None and signal>0
                cursor[i] = (p+1) | (128 if end else 0)
                if diagnostics:
                    events[i].append(dict(winner=y,runner=rival,lead=gap,raw=raw_top[b],
                                          stop=signal,confidence=conf,active=active,
                                          address=None if addresses is None else addresses[b].clone()))
    return generated,events


class Stream:
    """Cache-free deployment. Exactly one numerical bank crosses calls."""
    def __init__(self,model):
        if model.mode!="learned" or model.legacy:
            raise ValueError("Deployment requires a learned role selector and ordinal addresses")
        self.model = model
        self.reset()

    def reset(self):
        self.bank = self.model.initial(1)

    def store(self,ids):
        self.bank,_ = self.model.commit(self.bank,[ids],[self.model.locate(ids,False)])

    def recall(self,ids):
        return generate(self.model.rt,[ids],self.model,self.bank,diagnostics=False)[0][0]
