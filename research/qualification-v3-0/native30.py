"""Answer-blind native generation from a current query and one checked numerical state."""
import torch
import paths30
from ordered25 import features, winners, BATCH, CAP
from controller30 import read_rows


def lookup(memories, queries, p):
    records = [m.read(q,p) for m,q in zip(memories,queries,strict=True)]
    raw, end, conf, member, status = zip(*records)
    return torch.stack(raw),torch.tensor(end),torch.tensor(conf),torch.tensor(member),status


@torch.no_grad()
def generate(rt, net, memories, queries, scratch=None):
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
            z,g,a,on = read_rows(net,h,r,member,c,p)
            native = list(winners(rt,z))
            raw = rt.head(r).argmax(1)
            for j,i in enumerate(lanes):
                y,runner,lead = native[j]
                generated[i].append(y)
                stop = bool(on[j] and end[j]>0)
                cursor[i] = (p+1) | (128 if stop else 0)
                traces[i].append(dict(winner=y,runner=runner,lead=lead,raw=int(raw[j]),
                                      stop=float(end[j]),confidence=float(c[j]),member=bool(member[j]),
                                      status=status[j],active=bool(on[j]),g=float(g[j]),alpha=float(a[j]),
                                      delta_norm=float((z[j]-h[j]).norm())))
    return generated,traces


def recall(memory, net, query):
    out, steps = generate(memory.rt,net,[memory],[query])
    return out[0] if steps[0][0]["active"] else None
