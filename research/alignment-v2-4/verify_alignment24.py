"""Independent scalar, target, and matched-state replay of offline diagnostics."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def near(x, y):
    require(math.isclose(x,y,rel_tol=2e-7,abs_tol=1e-8), "Inconsistent diagnostic arithmetic")


def rows(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def verify_vector(d):
    c, r, v, e = (d[k] for k in ("c","r_norm","v_norm","error_norm"))
    near(c, d["rv_dot"]/max(1e-30,v*v))
    near(r*r, (c*v)**2+e*e)
    near(d["cosine"],d["rv_dot"]/(max(1e-8,r)*max(1e-8,v)))
    a,b = d["alpha"],d["background"]
    require(0 <= b <= 1 and a >= 0 and min(r,v,e,d["blend_roundoff"]) >= 0, "Invalid blend or norm")
    near(d["perturbation_norm"]**2, (b*d["h_norm"])**2 + (a*e)**2 + 2*a*b*d["he_dot"])
    radius = c*d["gamma"]
    require(d["direction_certified"] == (d["gamma"]>0), "Incorrect direction certificate")
    require(d["raw_sufficient"] == (e < radius), "Invalid retrieval sufficiency check")
    require(d["blend_sufficient"] == (d["perturbation_norm"]+d["blend_roundoff"] < a*radius),
            "Invalid residual sufficiency check")
    for k in ("retrieval","control","gain_only"):
        z = d[k]
        near(z["margin"], z["target_logit"]-z["rival_logit"])
        require((z["rank"] == 1) == (z["winner"] == d["token"]) and z["rival"] != d["token"],
                "Contradictory diagnostic rank")
        require((z["rank"] == 1) == (z["margin"]>0 or (z["margin"]==0 and d["token"]<z["rival"])),
                "Wrong tie handling")


def replay(archive, panels):
    geo = {}
    for row in rows(archive/"geometry.jsonl.gz"):
        key = row["split"],row["index"]
        require(key not in geo and row["token"]==row["chunk"][-1], "Invalid STORE link")
        geo[key] = row
    groups = {s:json.loads((panels/(s+".json")).read_bytes())["groups"] for s in ("A","B")}
    cells = defaultdict(list)
    raw_match = {}
    for row in rows(archive/"qualification.jsonl.gz"):
        if row["type"] != "trial":
            continue
        d = row["alignment"]
        verify_vector(d)
        split = row["split"]
        arm,seed = row["model"].split(".")
        g = groups[split][row["group"]]
        seq = g["facts"][str(row["assignment"])][row["query"]]
        y = seq[-1]
        require(y==row["target"]==d["token"], "Misassigned value")
        key = (split,seed,arm[0],row["facts"],row["delay"],row["interference"],row["group"],row["assignment"],row["query"])
        if arm!="A":
            geometry = geo[split,d["geometry_index"]]
            require(geometry["chunk"]==seq, "Wrong observed chunk")
            source = geometry[arm[0]]
            for x,k in (("gamma","gamma"),("direction_winner","winner"),("direction_rank","rank"),
                        ("direction_certified","certified"),("direction_margin","native_margin")):
                require(d[x]==source[k], "Diagnostic direction disagrees with STORE")
            same = [d[n] for n in ("retrieval","control","c","error_norm","gamma","r_norm")]
            require(raw_match.setdefault(key,same)==same, "Readout changed raw retrieval")
        raw = d["retrieval"]["winner"]==y
        final = row["scores"]["correct"]["winner"]==y
        ctrl = d["control"]["winner"]==y
        blend = ctrl if arm=="A" else final
        gain = d["gain_only"]["winner"]==y
        target = d["direction_winner"]==y and d["direction_margin"]>0
        cell = f"{split}/{row['model']}/{row['facts']}/{row['delay']}/{row['interference']}"
        cells[cell].append(dict(direction=target, retrieval=raw, final=final, alternative=ctrl, gain_only=gain,
            target_to_raw_loss=target and not raw, raw_to_blend_loss=raw and not blend,
            attenuation_rescue=not gain and blend, attenuation_harm=gain and not blend,
            raw_sufficient=d["raw_sufficient"], blend_sufficient=d["blend_sufficient"],
            raw_sufficient_native_miss=d["raw_sufficient"] and not raw,
            blend_sufficient_native_miss=d["blend_sufficient"] and not blend,
            **{k:d[k] for k in ("gamma","c","error_norm","cosine","direction_margin","alpha","background")},
            retrieval_rank=d["retrieval"]["rank"], retrieval_margin=d["retrieval"]["margin"]))
    results = {}
    for cell,rows_here in cells.items():
        stats = {}
        for k,value in rows_here[0].items():
            numbers = [row[k] for row in rows_here]
            stats[k] = sum(numbers) if isinstance(value,bool) else np.quantile(numbers,[0,.25,.5,.75,1]).tolist()
        results[cell] = {"n":len(rows_here),**stats}
    require(len(cells)==280 and sum(map(len,cells.values()))==20160, "Incomplete diagnostic grid")
    return dict(trials=20160, cells=results, scope="Counts and [min,Q1,median,Q3,max]. A blend denotes the secondary direct read. Scalar replay uses recorded inner products and native score receipts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--panels",type=Path,default=Path(__file__).resolve().parent/"panels")
    parser.add_argument("--out",type=Path,required=True)
    opts = parser.parse_args()
    report = replay(opts.archive,opts.panels)
    with opts.out.open("x",encoding="utf8",newline="\n") as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write("\n")
    print(json.dumps({"trials":report["trials"],"cells":len(report["cells"])}))
