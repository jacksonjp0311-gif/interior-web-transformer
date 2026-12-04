"""Bounded global calibration on marked training examples only."""
import torch
from torch.nn.functional import normalize
from paths33 import V30
from plan30 import cases
from ordered25 import Scratch, features
from measure32 import build, language, old_language
from influence32 import generate, lookup, Influence, digest
from reader31 import mix
from controller30 import read_rows
from alignment33 import basis, Aligned, POLICIES
from geometry33 import adequate, rotate, coefficients, MODES, key


def inputs(rt,root,book,scratch,factor):
    plans=[c for c in cases(book) if c["task"]=="reverse"]
    rows,mem,qs,tx=build(root,plans)
    if any(s[0]!="ok" for t in tx for s in t["writes"]):
        raise ValueError("Invalid development history")
    h=torch.stack([f[0] for f in features(rt,qs,scratch)])
    r,_,conf,member,_=lookup(mem,qs,0)
    if not (member & (conf>0)).all():
        raise ValueError("Missing development address")
    z=basis(h,r,factor)
    return rows,mem,qs,h,r,conf,member,z


def receipt(k,z,y):
    Z=z.double()
    return dict(key=list(k),x=digest(z[:,0]),z=digest(z),
                gram=(Z.T@Z).tolist(),fit=(Z.T@y).tolist())


def calibrate(rt,root,train,refs,factor,scratch):
    if train["split"]!="train" or len(train["groups"])!=12:
        raise ValueError("Calibration boundary")
    mode=next((m for m in MODES if adequate(refs[m])),None)
    examples=[]
    if mode:
        rows,*_,z=inputs(rt,root,train,scratch,factor)
        lookup_z={key(row):axis for row,axis in zip(rows,z,strict=True)}
        ys={k:normalize(v.double(),dim=0) for k,v in refs[mode].items()}
        for k,other in zip(sorted(ys),rotate(ys),strict=True):
            x=lookup_z[k]
            examples.append(dict(receipt(k,x,ys[k]),donor=list(other),
                                 shuffle=(x.double().T@ys[other]).tolist()))
    return dict(mode=mode,rows=examples,coefficients=coefficients(examples))


def policies(factor,fit):
    nets=dict(v32=Influence("contrast",factor),raw=Aligned(factor,[1,0,0],"raw"))
    for prefix,k in (("","fit"),("shuffle_","shuffle")):
        for name in POLICIES:
            nets[prefix+name]=Aligned(factor,fit["coefficients"][k],name)
    return nets


def compare(rows,z,heads,refs):
    idx={key(row):i for i,row in enumerate(rows)}
    data=[]
    if not refs:
        return dict(rows=[],cosines=[])
    Y=normalize(torch.stack([refs[k] for k in sorted(refs)]).double(),dim=1)
    for k,y in zip(sorted(refs),Y,strict=True):
        i=idx[k]
        cos={name:float(normalize(v[i].double(),dim=0)@y) for name,v in heads.items()}
        data.append(dict(receipt(k,z[i],y),cos=cos))
    return dict(rows=data,cosines=(Y@Y.T).tolist())


@torch.no_grad()
def evaluate(rt,root,controller,book,nets,refs,factor,fit,scratch):
    if book["split"]!="dev" or len(book["groups"])!=12:
        raise ValueError("Closed development boundary")
    rows,mem,qs,h,r,conf,member,z=inputs(rt,root,book,scratch,factor)
    heads={"v26":mix(root.reader,h,r,member,conf)[0],
           "v30":read_rows(controller,h,r,member,conf,0)[0]}

    records={}
    for name,net in (("v26",root.reader),("v30",controller),*nets.items()):
        capture={}
        out,logs=generate(rt,net,mem,qs,scratch,capture)
        if isinstance(net,Influence):
            heads[name]=h+torch.stack([capture[i,0] for i in range(len(rows))])
        data,donors=[],{}
        for i,(x,y,s) in enumerate(zip(rows,out,logs,strict=True)):
            r=dict(x,active=y,active_steps=s,abstain=not s[0]["active"])
            data.append(r)
            if x["q"]==0:
                entry=(mem[i],r)
                if isinstance(net,Influence):
                    entry+=(capture[i,0],)
                donors[x["group"],x["a"]]=entry
        method=language if isinstance(net,Influence) else old_language
        records[name]=dict(rows=data,language=list(method(rt,root,net,book,donors,scratch)))
    comparison={m:compare(rows,z,heads,refs[m]) for m in MODES}
    return dict(seed=root.reader.seed,records=records,comparison=comparison,calibration=fit)
