"""Portable reconstruction of fit, conditional errors and paired dev contrasts."""
import json
from pathlib import Path

import numpy as np
from paths33 import V30, V32
from audit26 import require, estimate, clustered
from intact33 import recount

MODES=("canonical","literal")
NAMES=("v26","v30","v32","raw","difference","tangent","shuffle_difference","shuffle_tangent")


def read(p):
    return json.loads(p.read_bytes())


def key(row):
    return tuple(row[k] for k in ("group","a","q"))


def adequate(keys):
    return len(keys)>=8 and len({k[0] for k in keys})>=4


def rotate(keys):
    """Deterministic multiset-preserving derangement by independent context."""
    keys=sorted(keys)
    if not adequate(keys):
        raise ValueError("Insufficient contexts")
    result=keys[4:]+keys[:4]
    require(all(i[0]!=j[0] for i,j in zip(keys,result,strict=True)),"Within-group shuffle")
    return result


def coefficients(rows):
    if not rows:
        return dict(fit=[1.,.1,0.],shuffle=[1.,.1,0.])
    reg=.01*len(rows)
    gram=np.sum([r["gram"] for r in rows],axis=0)+reg*np.eye(3)
    return {name:np.linalg.solve(gram,np.sum([r[name] for r in rows],axis=0)+
            np.array([reg,0.,0.])).tolist() for name in ("fit","shuffle")}


def decompose(keys,c,mse):
    # c_ij = Y_i dot Y_j. Equal weight per eligible row, independent of CI weights.
    groups={}
    for i,k in enumerate(keys):
        groups.setdefault(k,[]).append(i)
    within=sum(float(np.trace(c[np.ix_(ix,ix)])-c[np.ix_(ix,ix)].sum()/len(ix))
               for ix in groups.values())/len(keys)
    total=float(np.mean(mse))
    require(total+1e-6>=within,"Inconsistent conditional mean")
    return dict(n=len(keys),cells=len(groups),repeated=sum(len(ix)>1 for ix in groups.values()),
                total=total,within=within,map_error=total-within)


def report(example,keys,coef):
    rows=example["rows"]
    require([tuple(r["key"]) for r in rows]==keys,"Development conditioning")
    if not rows:
        require(not example["cosines"],"Unexpected reference")
        return None
    c=np.array(example["cosines"])
    require(c.shape==(len(keys),)*2 and np.allclose(np.diag(c),1.) and
            np.allclose(c,c.T) and np.linalg.eigvalsh(c).min()>-1e-7,"Invalid reference matrix")
    values=[]
    for r in rows:
        g,b=np.array(r["gram"]),np.array(r["fit"])
        require(np.allclose(np.diag(g),1.) and set(r["cos"])==set(NAMES),"Feature drift")
        metrics={name:2-2*dot for name,dot in r["cos"].items()}
        for i,name in enumerate(("reset","bank","preconditioned")):
            metrics[name]=float(1+g[i,i]-2*b[i])
        for name,w in coef.items():
            metrics[name]=float(1+np.dot(w,g@w)-2*np.dot(w,b))
        require(min(metrics.values())>=-1e-6 and all(np.isfinite(x) for x in metrics.values()),"Bad error")
        values.append(dict(group=r["key"][0],errors=metrics))
    def stats(name,control=None):
        return estimate(clustered(values,lambda r:r["errors"][name]-
                                  (r["errors"][control] if control else 0)))
    return dict(errors={k:stats(k) for k in values[0]["errors"]},
                differences={k+"-"+other:stats(k,other) for k,other in (
                    ("fit","reset"),("fit","shuffle"),("tangent","raw"),("difference","raw"),
                    ("tangent","shuffle_tangent"),("difference","shuffle_difference"))},
                decomposition={name:decompose([r[field] for r in rows],c,[x["errors"][name] for x in values])
                               for field,name in (("x","reset"),("z","fit"),("z","shuffle"))})


def verify(directory):
    directory=Path(directory)
    books={s:read(V30/f"panels/{s}.json") for s in ("train","dev")}
    counts,keys={},{}
    for s,book in books.items():
        keys[s]={}
        for mode in MODES:
            rows=read(directory/f"intact.{s}.{mode}.json")
            counts[s+"/"+mode]=recount(book,rows,mode=="canonical")
            keys[s][mode]=sorted(key(r) for r in rows if r["eligible"])
    mode=next((m for m in MODES if adequate(keys["train"][m])),None)
    valid=bool(mode and adequate(keys["dev"][mode]))
    data={}
    for seed in (201,202):
        dev=read(directory/f"development.{seed}.json")
        fit=dev["calibration"]
        rows=fit["rows"]
        require(fit["mode"]==mode and [tuple(r["key"]) for r in rows]==
                (keys["train"][mode] if mode else []),"Fit leakage")
        if mode:
            require([tuple(r["donor"]) for r in rows]==rotate(keys["train"][mode]),"Shuffle drift")
        co=coefficients(rows)
        for name,w in co.items():
            require(np.allclose(w,fit["coefficients"][name],atol=1e-9,rtol=1e-9),"Fit drift")
        old=read(V32/f"results/seal/development.{seed}.json")["records"]
        matches={}
        for name,prior in (("v26","v26"),("v30","v30"),("v32","contrast")):
            def sig(r):
                return (key(r),r["query"],r["target"],r["active"],r["abstain"])
            matches[name]=sum(sig(a)==sig(b) for a,b in zip(dev["records"][name]["rows"],
                            old[prior]["rows"],strict=True))
        valid &= all(n==48 for n in matches.values())
        data[str(seed)]=dict(matches=matches,coefficients=fit["coefficients"],
            heldout={m:report(dev["comparison"][m],keys["dev"][m],co) for m in MODES})
    return dict(coverage=counts,fit_mode=mode,qualified=valid,seeds=data)
