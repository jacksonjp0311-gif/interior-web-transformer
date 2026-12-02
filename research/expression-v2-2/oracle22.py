"""Bounded privileged diagnostics on training and monitoring examples. No held-out inputs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from geometry22 import BOX, GAP, POSITIVE, RADIUS, max_margin, min_norm, optimizer, ray_interval, values

HERE = Path(__file__).resolve().parent
V21 = HERE.parent / "interference-v2-1"
HEAD_ATOL = .001
WINNER_TIE_ATOL = 1e-4
COUNTS = {"train":8, "dev":4}
SOLVER_CASES = ("memory_background", "four_directions")


def write_obj(stream, obj):
    stream.write(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")


def physical_factor(basis,h):
    # R in QR retains the physical norm even for zero/dependent columns.
    return np.linalg.qr(basis/np.linalg.norm(h),mode="r")


def projected(runtime,h,basis):
    """One fp64 pass over cached native vocab rows for a small batch. No effective-head copy."""
    import torch
    n,width,k = basis.shape
    X=torch.cat((h.unsqueeze(2),basis),dim=2).double()
    den=(h.double().square().mean(1)+runtime.base.config.eps).sqrt()
    features=(X*runtime.base.output_norm.double().view(1,width,1)/den[:,None,None]).permute(1,0,2).reshape(width,-1).contiguous()
    head=runtime.head_weight
    out=torch.empty((len(head),n*(k+1)),dtype=torch.float64)
    for lo in range(0,len(head),4096):
        hi=min(len(head),lo+4096)
        out[lo:hi]=head[lo:hi].double()@features
    return out.reshape(len(head),n,k+1).permute(1,0,2).contiguous().numpy()


def score(z,y):
    v=np.asarray(z)
    rival=int(np.argmax(v[:y])) if y else None
    if y+1<len(v):
        other=y+1+int(np.argmax(v[y+1:]))
        if rival is None or v[other]>v[rival]:rival=other
    return {"winner":int(np.argmax(v)),"rank":1+int((v>v[y]).sum())+int((v[:y]==v[y]).sum()),
            "rival":rival,"target_logit":float(v[y]),"rival_logit":float(v[rival]),
            "margin":float(v[y]-v[rival])}


def basis_solve(b,g,L,ids,k,deadline):
    mx=max_margin(b,g[:,:k],L[:,:k],ids,deadline=deadline)
    mn=min_norm(b,g[:,:k],L[:,:k],ids,mx,deadline=deadline)
    # These sparse rival rows suffice to verify all dual bounds without exposing a head.
    wanted=set(mx["dual"]["ids"])|{mx["weakest_competitor"]}
    if mn is not None:wanted.update(mn["dual"]["ids"])
    keys=sorted(wanted); pos=np.searchsorted(ids,keys)
    return {"max_margin":mx,"min_norm":mn,"coordinates":k,
            "support_rows":[[i,float(b[p]),*g[p,:k].tolist()] for i,p in zip(keys,pos)]}


def interval_solve(b,g,L,ids):
    a=float(np.linalg.norm(L[:,0]))
    limit=min(BOX,RADIUS/a) if a else BOX
    return {"domain":[0.,limit],"strict":ray_interval(b,g[:,0],ids,limit),
            "buffered":ray_interval(b,g[:,0],ids,limit,floor=POSITIVE)}


def build_group(runtime,model,group,cache):
    import torch
    import torch.nn.functional as F
    from qualify20 import history
    inputs=[history(group,a,2,0,"immediate") for a in (0,1)]
    state=model.initial(2)
    encoded={}; anchors={}
    for j,chunks in enumerate(zip(*inputs,strict=True)):
        feature=cache(chunks,storage=True)
        state=model.write(state,feature.key,feature.value,feature.context)
        key_number=[idx for idx in group["order"] if idx<2][j]
        f=model.frozen
        v=F.normalize(feature.value,dim=1)*f.value_norm
        encoded[key_number]=F.normalize(v+f.wv(torch.cat((v,F.normalize(feature.key,dim=1)*f.value_norm),1)),dim=1)
        anchors[key_number]=F.normalize(feature.value,dim=1)
    qs=cache(group["questions"][:2])
    h=qs.context.repeat(2,1)
    keys=qs.key.repeat(2,1)
    states=state.repeat_interleave(2,dim=0)
    read,z0=model.frozen_read(states,keys,h)
    basis=model.basis_from_read(read,h,z0)
    old=model.frozen.query(states,keys,h)
    if not torch.equal(old,z0):raise ArithmeticError("Frozen inherited residual parity failed")
    anchor=torch.stack([anchors[q][a] for a in (0,1) for q in (0,1)])
    value=torch.stack([encoded[q][a] for a in (0,1) for q in (0,1)])
    return h,read,z0,basis,value,anchor


def check_row(runtime, *,split,group,seed,a,q,h,r,z0,B,anchor,value,projection,model,deadline):
    import torch
    import torch.nn.functional as F
    target=int(group["values"][a^q]); foil=int(group["values"][1^a^q])
    V=len(projection); ids=np.flatnonzero(np.arange(V)!=target)
    diff=projection[target]-projection[ids]
    b=diff[:,0]; g=diff[:,1:]; h64=h.double().numpy(); B64=B.double().numpy()
    L=physical_factor(B64,h64)
    row={"split":split,"group":group["group"],"assignment":a,"query":q,"target":target,"foil":foil,"seed":seed,
         "vocabulary":V,"projected_sha256":hashlib.sha256(np.asarray(projection,dtype="<f8").tobytes()).hexdigest(),
         "factor":L.tolist(),"reset_norm":float(h.norm()),"read_norm":float(r.norm()),"box":BOX,"radius_ratio":RADIUS,
         "read_to_encoded_cosine":float(F.cosine_similarity(r[None],value[None])),
         "read_to_source_cosine":float(F.cosine_similarity(r[None],anchor[None]))}
    vectors={"reset":h,"inherited":z0}; coords={"reset":np.zeros(4),"inherited":np.array([1.,0.,0.,0.])}
    if split=="dev":
        row["gain"]=interval_solve(b,g,L,ids)
        row["negative_gain_magnitude"]=interval_solve(b,-g,L,ids)
        for tag,arm,sign in (("ray_witness","gain",1.),("negative_ray_witness","negative_gain_magnitude",-1.)):
            alpha=row[arm]["buffered"]["witness_gain"]
            if alpha is None:alpha=row[arm]["strict"]["witness_gain"]
            if alpha is None:
                # Probe the physical endpoint, explicitly marked infeasible in the interval receipt.
                alpha=row[arm]["domain"][1]
            coords[tag]=np.array([sign*alpha,0.,0.,0.])
        scale=r.norm()
        vectors["true_encoded_value"]=model.reference_from_read(value[None]*scale,h[None])[0]
        vectors["true_source_anchor"]=model.reference_from_read(anchor[None]*scale,h[None])[0]
    row["span"]={}
    for name,k in (("memory_background",2),("four_directions",4)):
        if name=="memory_background" and split!="dev":continue
        result=basis_solve(b,g,L,ids,k,deadline)
        row["span"][name]=result
        for solution in ("max_margin","min_norm"):
            s=result[solution]
            if s is not None:
                coords[name+"_"+solution]=np.pad(s["coeff"],(0,4-k))
    for name,c in coords.items():
        if name not in vectors:
            vectors[name]=(h.double()+B.double()@torch.from_numpy(c).double()).float()
    Z=torch.stack(list(vectors.values()))
    actual=runtime.head(Z)
    normalizer=runtime.base.output_norm
    eps=runtime.base.config.eps
    # Two orders of the head product on the *same actual fp32 residual*.
    equivalent=F.linear(Z*normalizer,runtime.head_weight)*torch.rsqrt(Z.square().mean(1,keepdim=True)+eps)
    rms0=float(np.sqrt(np.mean(h64*h64)+eps))
    row["native"]={}
    for i,(name,zz) in enumerate(vectors.items()):
        observed=actual[i].numpy(); n=score(observed,target)
        alt=equivalent[i].numpy()
        n["effective_reordering_max_abs"]=float(np.abs(observed-alt).max())
        n["effective_reordering_same_winner"]=int(alt.argmax())==n["winner"]
        # A max-margin solution can deliberately tie two incorrect rivals.
        # Measure the regret on each score vector before classifying a disagreement.
        n["effective_reordering_winner_regret"]=max(float(observed.max()-observed[alt.argmax()]),
                                                     float(alt.max()-alt[n["winner"]]))
        n["norm_ratio"]=float((zz-h).double().norm()/h.double().norm())
        if name in coords:
            c=coords[name]; ideal=h64+B64@c
            den=float(np.sqrt(np.mean(ideal*ideal)+eps))
            predicted=(projection[:,0]+np.einsum("ij,j->i",projection[:,1:],c))*rms0/den
            n["projected_rival"]=score(predicted,target)["rival"]
            n["projected_margin"]=score(predicted,target)["margin"]
            n["projected_max_abs"]=float(np.abs(predicted-observed).max())
            n["projected_same_winner"]=int(predicted.argmax())==n["winner"]
        row["native"][name]=n
    row["head_parity"]=all(x["effective_reordering_max_abs"]<=HEAD_ATOL
                           and x["effective_reordering_winner_regret"]<=WINNER_TIE_ATOL
                           for x in row["native"].values())
    for name,s in row["span"].items():
        for kind in ("max_margin","min_norm"):
            record=s[kind]
            if record is None:continue
            n=row["native"][name+"_"+kind]
            record["native_positive_validated"]=bool(row["head_parity"] and n["margin"]>POSITIVE
                    and n["projected_max_abs"]<=HEAD_ATOL and n["projected_same_winner"]
                    and n["norm_ratio"]<=RADIUS+1e-5 and max(map(abs,record["coeff"]))<=BOX+1e-8)
    four=row["span"]["four_directions"]
    teacher=None; chosen=None
    if split=="train":
        for kind in ("min_norm","max_margin"):
            v=four[kind]
            if v and v["primal" if kind=="max_margin" else "actual_min_margin"]>POSITIVE and v["native_positive_validated"]:
                chosen=kind;teacher=(vectors["four_directions_"+kind]-h).detach().clone();break
    row["teacher_returned"]=teacher is not None; row["teacher_kind"]=chosen
    return row,teacher


def raw_table(path,projection):
    with gzip.open(path,"xt",encoding="utf8",newline="\n",compresslevel=2) as f:
        for scores in projection.tolist():write_obj(f,scores)


def run_oracles(runtime,models,train,dev,dest,deadline):
    """Training teacher-only map with keys (seed, group, assignment, query), on immediate crossed cases."""
    import torch
    if str(V21) not in sys.path:sys.path.insert(0,str(V21))
    from qualification21 import FeatureCache
    if train["split"]!="train" or dev["split"]!="dev":raise ValueError("Only training/monitoring books allowed")
    if set(x for g in train["groups"] for x in g["values"]) & set(x for g in dev["groups"] for x in g["values"]):
        raise ValueError("Distillation and development identities must be disjoint")
    if len(train["groups"])<8 or len(dev["groups"])<4:raise ValueError("Insufficient split groups")
    if getattr(runtime.base,"store",None) and "output.bias" in runtime.base.store.shapes:
        raise ValueError("Biased head invalidates these formulas")
    dest=Path(dest); cache=FeatureCache(runtime)
    since=time.monotonic(); deadline=min(deadline,since+2400)
    teacher={};counts=Counter(); methods=Counter(); native_checks=Counter()
    start_status="complete"; scipy_version=optimizer()[1]; head_native_cache={}
    # Alternate splits and seeds. Group 0 in each split is measured before group 1.
    agenda=[(split,book["groups"][i],seed) for i in range(8) for split,book in (("dev",dev),("train",train))
            if i<COUNTS[split] for seed in (201,202)]
    with torch.no_grad(), (dest/"oracle_rows.jsonl").open("x",encoding="utf8",newline="\n") as out:
        try:
            for split,group,seed in agenda:
                if time.monotonic()>=deadline:raise TimeoutError
                model=models["D."+str(seed)]
                h,r,z0,B,values_,anchors=build_group(runtime,model,group,cache)
                qids=tuple(tuple(x) for x in group["questions"][:2])
                if qids not in head_native_cache:
                    base_logits=runtime.native(qids)
                    from_cache=runtime.head(h[:2])
                    head_native_cache[qids]=[(float((l-u).abs().max()),int(l.argmax())==int(u.argmax())) for l,u in zip(base_logits,from_cache)]
                proj=projected(runtime,h,B)
                for i,(a,q) in enumerate(((0,0),(0,1),(1,0),(1,1))):
                    if time.monotonic()>=deadline:raise TimeoutError
                    row,t=check_row(runtime,split=split,group=group,seed=seed,a=a,q=q,h=h[i],r=r[i],z0=z0[i],B=B[i],
                                    anchor=anchors[i],value=values_[i],projection=proj[i],model=model,deadline=deadline)
                    err,winner=head_native_cache[qids][q]
                    row["ordinary_native_vs_cached_reset"]={"max_abs":err,"same_winner":winner}
                    if err>HEAD_ATOL or not winner or not row["head_parity"]:
                        t=None; row["teacher_returned"]=False; row["teacher_kind"]=None
                    if split=="dev" and group["group"]==dev["groups"][0]["group"] and i==0:
                        fn=f"oracle_dev_{seed}_first.jsonl.gz"; raw_table(dest/fn,proj[i]); row["full_projection_file"]=fn
                    write_obj(out,row);out.flush();counts[split]+=1
                    native_checks["reset_parity"]+=int(err<=HEAD_ATOL and winner)
                    native_checks["head_parity"]+=int(row["head_parity"])
                    if t is not None:teacher[seed,group["group"],a,q]=t
                    for key,v in row["span"].items():
                        methods[split+"/"+key+"/"+v["max_margin"]["status"]]+=1
        except TimeoutError:
            start_status="budget_incomplete"
    if counts["train"]!=64 or counts["dev"]!=32:start_status="budget_incomplete"
    summary={"status":start_status,"counts":dict(counts),"train_teachers":len(teacher),"span_statuses":dict(methods),
             "head_checks":dict(native_checks),"seconds":time.monotonic()-since,"subbudget_seconds":2400,
             "scipy":scipy_version,"limits":{"groups_train":8,"groups_dev":4,"cuts":96,"box":BOX,"radius_ratio":RADIUS,
                                              "head_atol":HEAD_ATOL,"winner_tie_atol":WINNER_TIE_ATOL,
                                              "bound_gap":GAP,"positive_buffer":POSITIVE}}
    with (dest/"oracle_summary.json").open("x",encoding="utf8",newline="\n") as f:write_obj(f,summary)
    return teacher

def replay(directory):
    """Reconstruct dual certificates from named support rows and two complete all-vocabulary scans."""
    directory=Path(directory)
    full=0;rows=0;certificates=0;teachers=0;native_effective=0;results=Counter();checks=Counter()
    def close(x,y):
        if not np.isclose(x,y,rtol=1e-7,atol=1e-7):raise ValueError(f"Certificate mismatch {x} {y}")
    with (directory/"oracle_rows.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line);rows+=1
            if row["split"] not in COUNTS or (row["split"]!="train" and row["teacher_returned"]):
                raise ValueError("Invalid geometry split or teacher leakage")
            teachers+=int(row["teacher_returned"])
            for receipt in row["native"].values():
                close(receipt["margin"],receipt["target_logit"]-receipt["rival_logit"])
                native_effective+=1
            if row["teacher_returned"]:
                kind=row["teacher_kind"]; actual=row["native"]["four_directions_"+kind]
                cached=row["ordinary_native_vs_cached_reset"]
                if not (row["head_parity"] and cached["max_abs"]<=HEAD_ATOL and cached["same_winner"]
                        and actual["winner"]==row["target"] and actual["margin"]>POSITIVE and
                        actual["norm_ratio"]<=RADIUS+1e-5 and actual["projected_max_abs"]<=HEAD_ATOL):
                    raise ValueError("Unvalidated teacher")
            proj=None
            if "full_projection_file" in row:
                fn=row["full_projection_file"]
                if fn!=f'oracle_dev_{row["seed"]}_first.jsonl.gz' or row["split"]!="dev":raise ValueError("Projection name")
                with gzip.open(directory/fn,"rt",encoding="utf8") as f:
                    proj=np.asarray([json.loads(t) for t in f],dtype="<f8")
                if hashlib.sha256(proj.tobytes()).hexdigest()!=row["projected_sha256"] or proj.shape!=(row["vocabulary"],5):
                    raise ValueError("Complete projection digest or shape")
                ids=np.arange(len(proj)); use=ids!=row["target"]
                dd=proj[row["target"]]-proj[use]; ids=ids[use];full+=1
                for key,sign,floor,arm in ((key,sign,floor,arm)
                        for key,sign in (("gain",1.),("negative_gain_magnitude",-1.))
                        for floor,arm in ((0.,"strict"),(POSITIVE,"buffered"))):
                    ray=row[key];maximum=ray["domain"][1]
                    # Directly enumerate the necessary bounds with Python scalar arithmetic.
                    low=0.;high=maximum;cl=True;ch=True;possible=True
                    for constant,slope in dd[:,:2]:
                        slope=sign*slope
                        if slope>0:
                            root=(floor-constant)/slope
                            if root>=low: low=root;cl=False
                        elif slope<0:
                            root=(floor-constant)/slope
                            if root<=high:high=root;ch=False
                        elif constant<=floor:possible=False
                    result=possible and (low<high or (low==high and cl and ch))
                    reg=ray[arm]
                    if result!=reg["strictly_feasible"]:raise ValueError("Incorrect ray intersection")
                    close(low,reg["low"]);close(high,reg["high"])
                    if result:
                        witness=reg["witness_gain"]
                        if not np.min(dd[:,0]+sign*dd[:,1]*witness)>floor:raise ValueError("Ray witness fails")
            for name,s in row["span"].items():
                k=s["coordinates"]; L=np.asarray(row["factor"])[:,:k]
                table={rec[0]:np.asarray(rec[1:]) for rec in s["support_rows"]}
                if proj is not None:
                    for j,entries in table.items():
                        if not np.allclose(proj[row["target"],:k+1]-proj[j,:k+1],entries,rtol=0,atol=1e-12):
                            raise ValueError("Incorrect constraint certificate row")
                for kind in ("max_margin","min_norm"):
                    sol=s[kind]
                    if sol is None:continue
                    c=np.asarray(sol["coeff"]);cert=sol["dual"]; w=np.asarray(cert["weights"])
                    v=np.asarray(cert["norm_dual"]); n=np.linalg.norm(L@c)
                    if np.max(np.abs(c))>BOX+1e-8 or n>RADIUS+1e-7 or (w<0).any():
                        raise ValueError("Infeasible model or dual")
                    close(n,sol["norm_ratio"]);certificates+=1
                    named=np.asarray([table[j] for j in cert["ids"]]).reshape(len(w),k+1)
                    g=w@named[:,1:];b=float(w@named[:,0]);err=BOX*np.linalg.norm(g-v@L,1)
                    if kind=="max_margin":
                        close(w.sum(),1)
                        upper=b+RADIUS*np.linalg.norm(v)+err
                        close(upper,sol["upper"])
                        close(float(table[sol["weakest_competitor"]][0]+table[sol["weakest_competitor"]][1:]@c),sol["primal"])
                        if upper < sol["primal"]-1e-7:raise ValueError("Inverted bound")
                    else:
                        if np.linalg.norm(v)>1+1e-8:raise ValueError("Invalid minimum-norm dual vector")
                        lower=w.sum()*sol["margin_target"]-b-err
                        close(lower,sol["lower"])
                        if lower>n+1e-7:raise ValueError("Inverted norm bound")
                    if proj is not None:
                        actual=(dd[:,0]+np.einsum("ij,j->i",dd[:,1:k+1],c)).min()
                        close(actual,sol["primal"] if kind=="max_margin" else sol["actual_min_margin"])
                results[row["split"]+"/"+name+"/"+s["max_margin"]["status"]]+=1
            checks[row["split"]]+=1
    total=json.loads((directory/"oracle_summary.json").read_bytes())
    if dict(checks)!=total["counts"] or dict(results)!=total["span_statuses"] or teachers!=total["train_teachers"]:
        raise ValueError("Geometry recount disagrees with stage summary")
    return {"rows":rows,"cross_checked_dual_bounds":certificates,"full_vocabulary_scans":full,
            "training_witnesses":teachers,"native_margin_receipts":native_effective,"status":total["status"],
            "scope":"All published dual bounds and native margins. Two complete projected-vocabulary examples; other full scans are forward-time receipts."}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay",type=Path,required=True)
    print(json.dumps(replay(ap.parse_args().replay),allow_nan=False))
