"""Native, bounded stream. Only Bank.packed persists between chunks."""
import torch

import paths26
from bank26 import Bank, fingerprint
from geometry24 import row_directions
from ordered25 import Interface, features, winners, BATCH, CAP


class Mutable(Interface):
    def __init__(self, rt, reader, selector):
        super().__init__(rt, reader, selector, "shared")
        self.size = Bank().packed.numel()

    def identity(self, ids, loc):
        k, r, _ = loc
        key, rel = self.rt.base.embed(torch.tensor([[ids[k], ids[r]]])).float()[0]
        return fingerprint(key, rel)

    @torch.no_grad()
    def update(self, bank, ids, delete=False, scratch=None, evict=False):
        loc = self.locate(ids, delete, scratch)
        if loc is None:
            return "selector"
        tag = self.identity(ids, loc)
        if delete:
            return bank.delete(tag, self.addresses([ids], [loc], 0)[0])
        positions = loc[2]
        if not 1 <= len(positions) <= CAP:
            return "span"
        u = torch.stack([self.addresses([ids], [loc], p)[0] for p in range(len(positions))])
        v = row_directions(self.rt, [ids[i] for i in positions]) * self.reader.value_norm
        end = v.new_full((len(positions), 1), -1.)
        end[-1] = 1.
        return bank.write(tag, u, torch.cat((v, end), 1), evict=evict)

    def lookup(self, banks, queries, roles, p, h):
        raw = torch.zeros_like(h)
        signed, conf = h.new_zeros(len(h)), h.new_full((len(h),), -3.)
        member = torch.zeros(len(h), dtype=torch.bool)
        for i, (bank, ids, loc) in enumerate(zip(banks, queries, roles, strict=True)):
            if loc is None:
                continue
            tag = self.identity(ids, loc)
            q = self.addresses([ids], [loc], p)[0]
            raw[i], signed[i], conf[i], member[i] = bank.read(tag, q, p)
        on = member & (conf > 0)
        z = torch.where(on[:, None], self.reader.blend(raw, h)[0], h)
        return z, raw, signed, conf, on, member


def inject(model, banks, queries, roles, p, h, anchor):
    if isinstance(model, Mutable):
        return model.lookup(banks, queries, roles, p, h)
    if model is None:
        return h, None, None, None, torch.zeros(len(h), dtype=torch.bool), None
    z, raw, stop, conf, _ = model.read(torch.stack(banks), queries, roles, p, h, anchor)
    return z, raw, stop, conf, conf > 0, None


@torch.no_grad()
def generate(rt, queries, model=None, banks=None, scratch=None):
    """Ordinary greedy head. No target, gold prefix, end length or role hints."""
    outputs, steps = [[] for _ in queries], [[] for _ in queries]
    cursor = torch.zeros(len(queries), dtype=torch.uint8)
    roles = [model.locate(q, True, scratch) if model else None for q in queries]
    for p in range(CAP):
        ix = (cursor == p).nonzero().flatten().tolist()
        if not ix:
            break
        f = features(rt, [tuple(queries[i])+tuple(outputs[i]) for i in ix], scratch)
        for offset in range(0, len(ix), BATCH):
            j = ix[offset:offset+BATCH]
            h, anchor = map(torch.stack, zip(*f[offset:offset+BATCH]))
            z, raw, stop, conf, on, member = inject(
                model, [banks[i] for i in j] if banks is not None else None,
                [queries[i] for i in j], [roles[i] for i in j], p, h, anchor)
            chosen = list(winners(rt, z))
            readout = rt.head(raw).argmax(1).tolist() if raw is not None else [None]*len(j)
            for b, i in enumerate(j):
                y, rival, lead = chosen[b]
                outputs[i].append(y)
                active = bool(on[b])
                signal = None if stop is None else float(stop[b])
                end = active and signal is not None and signal > 0
                cursor[i] = (p+1) | (128 if end else 0)
                steps[i].append(dict(winner=y, runner=rival, lead=lead, raw=readout[b],
                                     stop=signal, confidence=None if conf is None else float(conf[b]),
                                     active=active, member=None if member is None else bool(member[b])))
    return outputs, steps


class Stream:
    """Cache-free deployment. Deletion is a caller operation on a current query."""
    __slots__ = ("model", "bank")

    def __init__(self, model):
        if not isinstance(model, Mutable):
            raise TypeError("Expected a frozen mutable interface")
        self.model, self.bank = model, Bank()

    def store(self, ids):
        return self.model.update(self.bank, ids)

    def delete(self, ids):
        return self.model.update(self.bank, ids, delete=True)

    def recall(self, ids):
        return generate(self.model.rt, [ids], self.model, [self.bank])[0][0]

    def reset(self):
        self.bank = Bank()
