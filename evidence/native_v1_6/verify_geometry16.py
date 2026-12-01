"""Independent audit of frozen Phase A using scalar receipts, released scores and v1.5."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(raw) for raw in path.read_bytes().splitlines()]


def assert_ok(value, text):
    if not value: raise ValueError(text)


def eq(a,b,text):
    assert_ok(np.allclose(a,b,rtol=1e-8,atol=1e-11),text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(development,old):
    fresh=rows(development/"geometry_predictions.jsonl")
    doc=load(development/"phase_a.json")
    pin=load(old/"archive_sha256.json")
    assert_ok(doc["manifest_sha256"]==digest(old/"archive_sha256.json") and
              all(digest(old/name)==sha for name,sha in pin.items()),"Historical archive hash")
    inherited=rows(old/"writer_predictions.jsonl")
    prev={r["trial_id"]:r for r in inherited if r["replicate"]=="A"}
    assert_ok(len(fresh)==len(prev)==64 and {r["trial_id"] for r in fresh}==set(prev),"64 historical A trials")
    calibration=load(old/"calibration.json")["readers"]
    methods=("first","pre","post","mix","projected","inverse")
    replications={}
    ranks={}
    max_score=0.
    max_decomp=0.
    ref_count=0
    rng=np.random.default_rng(160501)
    draws=rng.integers(16,size=(20000,16))
    rng=np.random.default_rng(160503)
    permutations=[rng.permutation(32) for _ in range(256)]
    paired_checks=0
    for domain in ("familiar","unseen"):
        group=sorted((r for r in fresh if r["domain"]==domain),key=lambda r:(r["context_id"],r["lane"]))
        ids=sorted(r["cue_id"] for r in group)
        assert_ok(len(set(ids))==len(ids)==32,"32 enrolled targets")
        y=np.array([ids.index(r["cue_id"]) for r in group])
        foil=y[np.arange(32)^1]
        def obs(score):
            n=np.arange(32)
            m=score[n,y]-score[n,foil]
            return np.array([m,np.where(m==0.,.5,m>0.),score.argmax(1)==y]).T
        def compare(key, x):
            clusters=x.reshape(16,2,3).mean(1)
            ci=np.percentile(clusters[draws].mean(1),(2.5,97.5),axis=0)
            published=doc["observations"][domain][key]
            for i,k in enumerate(("margin","two","top32")):
                eq([clusters[:,i].mean(),*ci[:,i]],[published[k]["mean"],*published[k]["ci95"]],"Paired outcome "+key)
        arrays={}
        for m in methods:
            if m!="inverse":
                ref=doc["reference"][domain]["readers"][m]
                old_ref=next(r for r in calibration if (r["domain"],r["replicate"],r["stage"])==(domain,"A",m))
                assert_ok(all(old_ref[k]==v for k,v in ref.items()),"Reference hashes and scales")
                ref_count+=1
            for a in ("own","swapped","zero"):
                z=np.array([r["scores"][m][a] for r in group])
                assert_ok(z.shape==(32,32) and np.isfinite(z).all(),"Candidate scores")
                if m!="inverse":
                    historical=np.array([prev[r["trial_id"]]["stages"][m][a]["scores"] for r in group])
                    max_score=max(max_score,float(abs(z-historical).max()))
                    assert_ok(np.array_equal(z.argmax(1),historical.argmax(1)),"Historical rank")
                datum=obs(z)
                arrays[m,a]=datum
                compare(m+"/"+a,datum)
                shuffled=obs(np.roll(z,1,axis=1))
                compare(m+"/"+a+"/cyclic",shuffled)
                compare(m+"/"+a+"/own_labels_minus_cyclic",datum-shuffled)
                null=np.stack([obs(z[:,j]).mean(0) for j in permutations])
                p=doc["observations"][domain][m+"/"+a+"/label_permutation_null"]
                eq(null.mean(0),p["mean"],"Label null mean")
                eq(np.percentile(null,(2.5,97.5),axis=0).T,p["central95"],"Label null percentiles")
                eq((null>=datum.mean(0)).sum(0),p["ge_counts"],"Label null exceedance")
                paired_checks+=3
            for a in ("swapped","zero"):
                compare(m+"/own-"+a,arrays[m,"own"]-arrays[m,a])
                paired_checks+=1
        for a,b in (("mix","inverse"),("inverse","projected"),("mix","projected")):
            compare(a+"-"+b+"/own",arrays[a,"own"]-arrays[b,"own"])
            paired_checks+=1
        observed={"native/"+a:[0,0] for a in ("own","swapped","zero")}
        observed["intact"]=[0,0]
        max_native=0.
        for r in group:
            pr=prev[r["trial_id"]]
            assert_ok(all(r[k]==pr[k] for k in ("context_id","cue_id","lane","donor_trial_id")),"Paired metadata")
            for name,a,b in [("native/"+a,r["native"][a],pr["delays"]["frozen2"]["native"][a])
                              for a in ("own","swapped","zero")]+[("intact",r["intact"],pr["intact"])]:
                assert_ok(a["v"]==b["v"] and a["c"]==b["c"] and ids[np.argmax(a["scores"])]==a["c"],"Native winner")
                max_native=max(max_native,float(np.max(np.abs(np.array(a["scores"])-b["scores"]))))
                for i,k in enumerate(("c","v")): observed[name][i]+=int(a[k]==r["cue_id"])
            for a,g in r["decomposition"].items():
                g0=pr["geometry"][a]
                max_decomp=max(max_decomp,max(abs(v-g0[k]) for k,v in g.items()))
                for t,u,cp in (("","delta_mix_norm","mix_cross_dot"),("projected_","delta_projected_norm","projected_cross_dot")):
                    err=abs(g[u]**2-g[t+"content_norm"]**2-g[t+"routing_norm"]**2-2*g[cp])
                    assert_ok(err<1e-8,"Squared norm decomposition")
        g=doc["reference"][domain]["geometry"]
        sv=np.array(g["restricted_singular_values"])
        eq(np.linalg.eigvalsh(g["restricted_gram"])[::-1],sv**2,"Restricted map Gram")
        for k,s in g["reference_scatter"].items():
            for term in ("within","between"):
                gram=np.asarray(s[term+"_gram"])
                eq(gram,gram.T,"Gram symmetry")
                assert_ok(np.min(np.linalg.eigvalsh(gram))>-1e-12,"Class Gram PSD")
                eq(np.trace(gram)/32,s[term+"_trace"],"Scatter trace")
            if k in ("mix","projected"):
                # Positive squared singular values of centered class means equal nonzero Gram eigenvalues.
                st=g["reference_class_mean_singulars" if k=="mix" else "output_class_mean_singulars"]
                eq(np.asarray(st)**2,np.linalg.eigvalsh(s["between_gram"])[::-1],"Centroid spectrum")
        e=np.array([r["inverse_error"]["error_norm"]/r["inverse_error"]["centered_mix_norm"] for r in group])
        matched=sum(int(np.argmax(r["scores"]["mix"]["own"])==np.argmax(r["scores"]["inverse"]["own"])) for r in group)
        ranks[domain]=dict(restricted_rank=len(sv),sigma_min=float(sv.min()),sigma_max=float(sv.max()),
                           restricted_condition=float(sv.max()/sv.min()),mean_relative_inverse_error=float(e.mean()),
                           max_relative_inverse_error=float(e.max()),mix_inverse_top1_id_agreements=matched)
        replications[domain]=dict(native_hits_candidate_full=observed,maximum_native_score_difference=max_native,
                                  reader_hits={m:arrays[m,"own"][:,1:].sum(0).tolist() for m in methods})
    glob=doc["global_geometry"]
    s=np.asarray(glob["singular_values"])
    assert_ok(len(s)==2048 and np.all(np.diff(s)<=0) and np.all(s>=0),"Global singular spectrum")
    eq((s>s[0]*1e-8).sum(),glob["numerical_rank"],"Numerical rank")
    eq((s>=s[0]*1e-3).sum(),glob["inverse_rank"],"Conditioned rank")
    eq(s[0]/s[-1],glob["full_condition_2"],"Global condition")
    p=s[s>0]**2 / np.square(s).sum()
    eq(np.exp(-np.dot(p,np.log(p))),glob["energy_effective_rank"],"Effective rank")
    yes=max_score<=1e-3 and max_decomp<=1e-6 and all(v["maximum_native_score_difference"]<=1e-3 for v in replications.values())
    assert_ok(yes==doc["replay"]["passes_tolerance"],"Predecessor replay gate")
    return dict(archive_sha256={n:digest(development/n) for n in ("geometry_predictions.jsonl","phase_a.json")},
                prior_hashes=len(pin),fresh_lanes=len(fresh),identical_reference_reader_receipts=ref_count,
                paired_statistic_groups=paired_checks,rank_and_condition=ranks,
                fresh_reproduction=replications,maximum_conventional_stage_score_difference=max_score,
                maximum_decomposition_scalar_difference=max_decomp,passes_tolerance=yes,
                limits="Raw candidate scores, historical reference hashes, spectrum/Gram identities and reported measurements can be audited. Saved spectra cannot independently rederive the private frozen map or its singular vectors.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development",type=Path,required=True)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=audit(args.development,args.prior)
    with args.out.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write("\n")
