"""Recount the native terms exposed in each saved training update. No Torch or inference."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("delta-linear","delta-gated","additive-gated","ungated-write")
WEIGHTS = {"ce":1., "teacher_kl":.15, "donor_hinge":.4, "binding_hinge":.25,
           "key_confusion":.05,"collateral":.1,"retention":.2,"language":.5}

def near(x,y):
    if not math.isfinite(x) or not math.isclose(x,y,abs_tol=2e-5,rel_tol=1e-5):
        raise ValueError(f"Training arithmetic differs: {x} versus {y}")

def audit(path, groups, complete=True):
    updates = Counter()
    tiers = Counter()
    obs = 0
    cap = 4*math.sqrt(2048)
    max_norm = 0.
    min_grad = math.inf
    for raw in path.read_bytes().splitlines():
        row=json.loads(raw)
        name=(row["kind"],row["seed"])
        assert name[0] in KINDS and name[1] in (201,202)
        updates[name]+=1
        assert row["step"]==updates[name]
        tiers[row["tier"]]+=1
        n=row["count"]
        terms=row["terms"]
        assert set(terms)==set(WEIGHTS)
        near(sum(WEIGHTS[k]*v for k,v in terms.items()),row["loss"])
        ce=[]; hinge=[]; quads={}
        seen=set()
        for trial in row["observations"]:
            group=groups[trial["group"]]
            a,q=trial["assignment"],trial["query"]
            truth=group["values"][a^q if q<2 else q]
            y=trial["target"]; f=trial["foil"]
            assert y==truth and trial["candidates"]==group["candidates"]
            key=(group["group"],a,q)
            assert key not in seen
            seen.add(key)
            ix,jx=(trial["candidates"].index(token) for token in (y,f))
            own,donor=(trial[k+"_candidate_logits"] for k in ("own","donor"))
            m=own[ix]-own[jx]; md=donor[ix]-donor[jx]
            near(m,trial["fixed_own_margin"]); near(md,trial["fixed_donor_margin"])
            ce.append(trial["own_log_partition"]-own[ix])
            if q<2:
                hinge.append(max(0,1-m+md))
                quads.setdefault(group["group"],[]).append(m)
        assert len(seen)==4*n
        near(terms["ce"],sum(ce)/len(ce))
        near(terms["donor_hinge"],sum(hinge)/len(hinge))
        b=sum(max(0,1-sum(v)/4) for v in quads.values())/len(quads) if n>=2 else 0
        near(terms["binding_hinge"],b)
        size=row["maximum_state_frobenius"]
        assert 0<=size<=cap+.001 and math.isfinite(row["gradient_norm_before_clipping"])
        max_norm=max(max_norm,size)
        min_grad=min(min_grad,row["gradient_norm_before_clipping"])
        obs+=len(seen)
    if complete and (len(updates)!=8 or set(updates.values())!={64}):
        raise ValueError("Missing a registered optimizer update")
    return {"updates":sum(updates.values()),"observations":obs,"tiers":dict(tiers),
            "largest_observed_state_norm":max_norm,"state_cap":cap,"minimum_logged_gradient_norm":min_grad,
            "scope":"recounted fixed-target margins, native CE, donor/binding hinges, weighted loss, state and budget; teacher and collateral terms use recorded scalars"}

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    groups=json.loads((HERE/"panels/train.json").read_bytes())["groups"]
    ans=audit(a.archive/"training.jsonl",groups)
    if a.out:
        with a.out.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(ans,stream,indent=2);stream.write("\n")
    print(json.dumps(ans))
