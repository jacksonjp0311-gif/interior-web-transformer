"""Answer-blind native generation from a current query and one checked numerical state."""
import torch
import paths31
from ordered25 import features, winners, BATCH, CAP
from native30 import generate as frozen30
from reader24 import Reader


def mix(reader, h, raw, member, conf):
    """Original mutable26.Mutable.lookup after common address resolution."""
    on = member & (conf > 0)
    z, alpha, background = reader.blend(raw, h)
    return torch.where(on[:, None], z, h), on.float(), alpha.flatten(), on, background.flatten()


from native30 import lookup


@torch.no_grad()
def generate(rt, net, memories, queries, scratch=None):
    if not isinstance(net, Reader):
        return frozen30(rt, net, memories, queries, scratch)
    # Diagnostic continuation remains visible after abstention. A caller of
    # recall() gets an explicit empty result on a failed initial read.
    generated, traces = [[] for q in queries], [[] for q in queries]
    cursor = torch.zeros(len(queries),dtype=torch.uint8)
    for p in range(CAP):
        ids = (cursor==p).nonzero().flatten().tolist()
        if not ids:
            break
        current = [tuple(queries[i])+tuple(generated[i]) for i in ids]
        residuals = features(rt,current,scratch)
        for k in range(0,len(ids),BATCH):
            lanes = ids[k:k+BATCH]
            h = torch.stack([r[0] for r in residuals[k:k+BATCH]])
            r,end,c,member,status = lookup([memories[i] for i in lanes],[queries[i] for i in lanes],p)
            z,g,a,on,bg = mix(net,h,r,member,c)
            native = list(winners(rt,z))
            raw = rt.head(r).argmax(1)
            for j,i in enumerate(lanes):
                y,runner,lead = native[j]
                generated[i].append(y)
                stop = bool(on[j] and end[j]>0)
                cursor[i] = (p+1) | (128 if stop else 0)
                traces[i].append(dict(winner=y,runner=runner,lead=lead,raw=int(raw[j]),
                                      stop=float(end[j]),confidence=float(c[j]),member=bool(member[j]),
                                      status=status[j],active=bool(on[j]),background=float(bg[j]) if on[j] else 1.,g=float(g[j]),alpha=float(a[j]),
                                      delta_norm=float((z[j]-h[j]).norm())))
    return generated,traces


def recall(memory, net, query):
    out, steps = generate(memory.rt,net,[memory],[query])
    return out[0] if steps[0][0]["active"] else None
