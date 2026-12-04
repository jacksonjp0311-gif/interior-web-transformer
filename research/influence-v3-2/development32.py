"""Predeclared calibration-free comparison, restricted to archived development."""
import paths32
import torch
from plan30 import cases
from ordered25 import Scratch, features
from measure32 import build, language, old_language
from influence32 import generate, lookup, Influence
from frontier32 import audit, summarize


@torch.no_grad()
def evaluate(rt,root,controller,book,policies):
    if book["split"]!="dev" or len(book["groups"])!=12:
        raise ValueError("Closed development boundary")
    scratch=Scratch(rt)
    plans=[c for c in cases(book) if c["task"]=="reverse"]
    rows,mem,qs,tx=build(root,plans)
    if any(s[0]!="ok" for t in tx for s in t["writes"]):
        raise ValueError("Invalid development history")
    records={}
    for name,net in (("v26",root.reader),("v30",controller),*policies.items()):
        capture={}
        out,logs=generate(rt,net,mem,qs,scratch,capture)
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
    # Targets passed only to the offline audit, after all emissions are complete.
    paired=[]
    for start in range(0,len(rows),24):
        sl=slice(start,start+24)
        h=torch.stack([f[0] for f in features(rt,qs[sl],scratch)])
        raw,_,_,member,_=lookup(mem[sl],qs[sl],0)
        if not member.all():
            raise ValueError("Missing development address")
        yy=torch.tensor([r["target"][0] for r in rows[sl]])
        geo=audit(rt,root.reader,h,raw,yy)
        for row,obs in zip(rows[sl],geo,strict=True):
            paired.append(dict(obs,group=row["group"],a=row["a"],q=row["q"],query=row["query"]))
    return dict(seed=root.reader.seed,records=records,frontier=paired,geometry=summarize(paired))
