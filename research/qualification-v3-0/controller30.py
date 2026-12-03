"""A relevance logit and a bounded residual gain. Only this small extension is fitted."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

import paths30
from ordered25 import features
from plan30 import cases
from interface30 import Memory

CHECKS = (0, 8, 16, 32, 48, 64)
MAX_ALPHA = 16.


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("axis", torch.zeros(2048))
        self.register_buffer("center", torch.zeros(()))
        self.register_buffer("scale", torch.ones(()))
        self.relevance = nn.Parameter(torch.tensor([0., 3., 0., 0.]))
        self.strength = nn.Parameter(torch.tensor([-1.25, 0., 0., 0.]))

    def calibrate(self, positive, negative):
        with torch.no_grad():
            a, b = F.normalize(positive), F.normalize(negative)
            self.axis.copy_(F.normalize(a.mean(0)-b.mean(0), dim=0))
            x, y = (a @ self.axis).mean(), (b @ self.axis).mean()
            self.center.copy_((x+y)/2)
            self.scale.copy_(((x-y)/2).clamp_min(.01))

    def forward(self, h, raw, valid, ordinal):
        sim = ((F.normalize(h) @ self.axis-self.center)/self.scale).clamp(-3,3)
        rho = (raw.norm(dim=1)/2048**.5).clamp(0,2)
        ones = torch.ones_like(sim)
        r = torch.stack([ones, 2*valid.float()-1, sim, rho-.8], 1)
        a = torch.stack([ones, sim, (ordinal>0).float(), rho-.8], 1)
        g = torch.sigmoid(r @ self.relevance)
        cap = (4*h.norm(dim=1)/raw.norm(dim=1).clamp_min(2048**.5)).clamp_max(MAX_ALPHA)
        return g, cap*torch.sigmoid(a @ self.strength)

    def digest(self):
        h = hashlib.sha256()
        for k,v in sorted(self.state_dict().items()):
            h.update(k.encode("ascii"))
            h.update(v.detach().cpu().numpy().astype("<f4",copy=False).tobytes())
        return h.hexdigest()


def read_rows(controller, h, raw, member, conf, p):
    ok = member & (conf>0)
    proposed, alpha = controller(h,raw,ok,torch.full((len(h),),p))
    on = ok & (proposed>=.5)
    g = torch.where(on, proposed, 0.)
    return h+(g*alpha)[:,None]*raw, g, alpha, on


def component_logits(rt, h, raw):
    # Exact real-arithmetic expansion of the bias-free final RMSNorm and linear head.
    # Train efficiently without a second copy of the 2 GB frozen matrix.
    with torch.no_grad():
        z = torch.cat([h,raw])
        norm = (z.square().mean(1)+rt.base.config.eps).sqrt()
        proj = torch.cat([rt.head(x) for x in z.split(32)])*norm[:,None]
        a,b = proj.chunk(2)
        def at(gain):
            mag = ((h+gain[:,None]*raw).square().mean(1)+rt.base.config.eps).rsqrt()
            return (a+gain[:,None]*b)*mag[:,None]
        probe = torch.linspace(.02,.8,len(h))
        exact = torch.cat([rt.head(x) for x in (h+probe[:,None]*raw).split(32)])
        error = float((at(probe)-exact).abs().max())
        if not error < .005:
            raise ArithmeticError("Calibration head expansion mismatch")
    return at, error


@torch.no_grad()
def calibration(rt, reader, book, scratch):
    if book["split"] not in ("train","dev"):
        raise ValueError("Closed calibration boundary")
    root = Memory(rt,reader,book["markers"])
    prompts, vectors, labels, ordinals, first = [],[],[],[],[]
    for c in cases(book):
        if c["task"] != "reverse" or c["a"] != 0:
            continue
        m = root.empty()
        for w in c["history"]:
            if m.store(w["ids"]) != "ok":
                raise ValueError("Unusable calibration write")
        q = c["queries"][0]["ids"]
        y = c["targets"][0]
        first.append(len(labels))
        for p,t in enumerate(y):
            raw, _, _, member, _ = m.read(q,p)
            if not member:
                raise ValueError("Unusable calibration address")
            # Supervised prefixes are confined to calibration. Sealed generation
            # always uses actual native emissions and the signed end signal.
            prompts.append(q+y[:p])
            vectors.append(raw)
            labels.append(t)
            ordinals.append(p)
    n = len(labels)
    negatives = [x["ids"][:-1] for x in book["language"]]
    negatives += [g[k] for g in book["groups"] for k in ("ambiguous","irrelevant")]
    donors = torch.tensor([first[j%len(first)] for j in range(len(negatives))])
    prompts.extend(negatives)
    h = torch.stack([x[0] for x in features(rt,prompts,scratch)])
    raw = torch.stack(vectors+[vectors[i] for i in donors.tolist()])
    scores, err = component_logits(rt,h,raw)
    base = scores(torch.zeros(len(h)))[n:].log_softmax(1)
    return dict(h=h,raw=raw,labels=torch.tensor(labels),ordinal=torch.tensor(ordinals+[0]*len(donors)),
                valid=torch.arange(len(h))<n,donors=donors,scores=scores,base=base,head_error=err)


def objective(net, data):
    h,raw,y = data["h"],data["raw"],data["labels"]
    n = len(y)
    g, a = net(h,raw,data["valid"],data["ordinal"])
    # Preserve distributions both when a wrong address is proposed and when
    # the genuine query's entire gain is transplanted to the unrelated stream.
    scores = data["scores"](torch.cat((g[:n]*a[:n],a[data["donors"]])))
    logits = scores[:n]
    target = logits[torch.arange(n),y]
    rival = logits.scatter(1,y[:,None],-torch.inf).max(1).values
    ce = F.cross_entropy(logits,y)
    margin = F.relu(2.-(target-rival)).mean()
    route = F.binary_cross_entropy(g,data["valid"].float())
    def kl(z):
        ref = data["base"]
        return (ref.exp()*(ref-z.log_softmax(1))).sum(1).mean()
    forced = kl(scores[n:])
    adaptive = kl(data["scores"](a)[n:])
    loss = ce + .25*margin + route + .25*forced + adaptive
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite objective")
    rec = dict(loss=float(loss.detach()),ce=float(ce.detach()),margin_penalty=float(margin.detach()),
               bce=float(route.detach()),forced_kl=float(forced.detach()),adaptive_kl=float(adaptive.detach()),
               hit=int(((target>rival)&(g[:n]>=.5)).sum()),n=n,
               routed=int((g[:n]>=.5).sum()),false_positive=int((g[n:]>=.5).sum()),
               negatives=len(g)-n,mean_positive_alpha=float(a[:n].detach().mean()))
    return loss,rec


def rank(rec):
    d = rec["dev"]
    ok = 10*d["hit"]>=9*d["n"] and d["false_positive"]==0
    return (not ok, d["forced_kl"] if ok else d["loss"],d["loss"],rec["step"])


def fit(rt,reader,train,dev,scratch,tick):
    if (train["split"],dev["split"])!=("train","dev"):
        raise ValueError("Wrong split")
    data = calibration(rt,reader,train,scratch)
    valid = calibration(rt,reader,dev,scratch)
    net = Controller()
    n = len(data["labels"])
    net.calibrate(data["h"][:n], data["h"][n:])
    opt = torch.optim.Adam(net.parameters(),lr=.08)
    rows, states = [], []
    for step in range(CHECKS[-1]+1):
        rt.check_deadline()
        opt.zero_grad(set_to_none=True)
        loss, metrics = objective(net,data)
        if step in CHECKS:
            with torch.no_grad():
                _, comparison = objective(net,valid)
                rows.append(dict(step=step,train=metrics,dev=comparison,sha256=net.digest()))
                states.append({k:v.detach().clone() for k,v in net.state_dict().items()})
                tick("step-"+str(step))
        if step!=CHECKS[-1]:
            loss.backward()
            opt.step()
    i = min(range(len(rows)),key=lambda i:rank(rows[i]))
    net.load_state_dict(states[i])
    net.eval().requires_grad_(False)
    return net,dict(candidates=rows,step=rows[i]["step"],sha256=net.digest(),
                    train_head_max_error=data["head_error"],dev_head_max_error=valid["head_error"],
                    shared_bytes=sum(x.numel()*x.element_size() for x in net.state_dict().values()))
