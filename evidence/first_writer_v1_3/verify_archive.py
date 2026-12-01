"""Verify the complete v1.3 numeric archive without importing model or analysis code."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean

import numpy as np


FILES = {"panels.json", "calibration.json", "writer_predictions.jsonl", "positive_predictions.jsonl",
         "resource.json", "execution.json", "timings.jsonl", "summary.json"}
PANEL_DIGEST = "ff5849eafcf5fc701f0b86bc92540d7fa005b291eebd935b5acd1d72f9caa6c1"
NUMERIC_INDEX = "dbc8782b3d2f2102b29d3541e4c1c9d37764e35084cbaa4725b844d310a037e3"
DOMAINS = ("familiar", "unseen")
REPS = ("A", "B")
ARMS = ("own", "swapped", "zero")
STAGES = ("input", "value", "address", "mask", "weights", "routed", "deposit",
          "bank1", "commit", "unit_value", "pooled_direction")
WIDTH = {s:(64 if s in ("address","mask","weights") else 131072 if s in
            ("routed","deposit","bank1","commit") else 2048) for s in STAGES}
PATHS = {"value": ("input","value","routed","deposit","bank1","commit"),
         "address_weights": ("input","address","weights","routed","deposit","bank1","commit"),
         "address_mask": ("input","address","mask")}
EDGES = {e for path in PATHS.values() for e in zip(path, path[1:])}
ANCHOR = ("input", "deposit")
CONTRASTS = EDGES | {ANCHOR, ("mask","weights"), ("pooled_direction","deposit"), ("unit_value","pooled_direction")}
FIELDS = ("M", "two", "c")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_close(actual, target, message, *, atol=1e-10, rtol=1e-12):
    require(math.isfinite(actual) and math.isfinite(target) and math.isclose(actual, target, abs_tol=atol, rel_tol=rtol),
            f"{message}: {actual} versus {target}")


def load_archive(folder):
    pins = json.loads((folder / "archive_sha256.json").read_bytes())
    require(FILES <= pins.keys(), "Missing numeric checksum")
    numbers = {k:pins[k] for k in FILES}
    index = json.dumps(numbers, sort_keys=True, separators=(",",":")).encode("ascii")
    require(sha256(index).hexdigest() == NUMERIC_INDEX, "Changed numeric checksum collection")
    require((folder / "panels.sha256").read_text().strip() == pins["panels.json"] == PANEL_DIGEST, "Panel checksum")
    data = {}
    for name, digest in pins.items():
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and ".." not in name, "Unexpected checksum path")
        raw = (folder / name).read_bytes()
        if name.endswith(".md"):
            raw = raw.replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == digest, f"Wrong bytes for {name}")
        if name in FILES:
            data[name] = ([json.loads(line) for line in raw.splitlines()] if name.endswith(".jsonl") else json.loads(raw))
    return numbers, data


def check_receipts(data, pins):
    cal, summary = data["calibration.json"], data["summary.json"]
    events = data["timings.jsonl"]
    timing = [item["stage"] for item in events]
    require(timing == ["frozen_assets_verified"] + ["writer_reference_group"]*4 + ["writer_calibration_sealed"]
            + ["writer_and_flush"]*4 + ["positive_and_flush"]*2, "Unexpected receipt order or completeness")
    require(cal["reference_streams"]==384 and cal["committed_equals_fifth_bank"] and cal["panel_sha256"]==PANEL_DIGEST,
            "Calibration provenance")
    require(all(e["committed_bank_exact"] for e in events if e["stage"]=="writer_and_flush"), "Commit identity receipt")
    refids = {rep:list(range(i*3,i*3+3)) for i,rep in enumerate(REPS)}
    expected = {(r,d,s) for r in REPS for d in DOMAINS for s in STAGES}
    observed = set()
    for read in cal["readers"]:
        rep,domain,stage = read["replicate"],read["domain"],read["stage"]
        observed.add((rep,domain,stage))
        require(read["feature_width"] == WIDTH[stage] and read["scale"] == max(cal["scale_floor"],read["rms_before_floor"])
                and math.isfinite(read["scale"]) and read["scale"]>0, "Calibration width or scale")
        refs = read["references"]
        require([r["ref_id"] for r in refs]==refids[rep] and [r["role"] for r in refs]==["prototype","prototype","calibration"],
                "Reference order")
        digests = [read[k] for k in ("center_sha256","unit_prototypes_sha256","calibration_cosines_sha256")]
        require(all(re.fullmatch(r"[a-f0-9]{64}", k) for k in digests+[r["feature_sha256"] for r in refs]), "Reference digest")
    require(observed==expected and len(cal["readers"])==len(expected), "Reader completeness")
    checks = cal["checks"]
    require(len(checks)==12 and {(r["replicate"],r["domain"],r["ref_id"]) for r in checks}
            == {(rep,dom,ref) for rep in REPS for dom in DOMAINS for ref in refids[rep]}, "Reference capture coverage")
    for row in checks:
        require(row["min_pooled_norm"]>0 and row["min_value_norm"]>0 and 0<=row["max_direction_error"]<1e-5
                and 0<=row["max_recurrence_error"]<2e-6,"Reference integrity bounds")
    guard = data["resource.json"]
    require(guard["status"]=="complete" and guard["scorer_exit"]==0 and 0<guard["wall_seconds"]<=1800 and
            guard["limits"]==dict(seconds=1800,working_set_bytes=48*1024**3,new_output_bytes=1024**3)
            and guard["peak_process_working_set_bytes"]<=48*1024**3 and guard["log_and_prediction_bytes"]<1024**3
            and 0<guard["compute_affinity_logical_cpus"]<=8 and (guard["torch_threads"],guard["interop_threads"])==(8,1),
            "Run completion or resource bound")
    require(guard["completed_rows"]=={"writer_predictions.jsonl":128,"positive_predictions.jsonl":64},
            "Guard row counts")
    require(data["execution.json"]=={"panel_sha256":PANEL_DIGEST,"suites":{"writer":"complete","positive":"complete"}},
            "Incomplete scorer")
    require(summary["status"]=="complete" and not summary["unavailable"] and summary["seed"]==130311
            and summary["draws"]==20000 and summary["version"]=="1.3.0","Analysis receipt")
    require(summary["sha256"]=={k:pins[k] for k in ("panels.json","writer_predictions.jsonl","positive_predictions.jsonl")},
            "Different analysis input")


def check_write(row):
    c = row["checks"]
    scores = np.asarray(c["address_scores"])
    ids = c["selected_ids"]
    require(scores.shape==(64,) and np.isfinite(scores).all() and len(ids)==len(set(ids))==4
            and all(type(i) is int and 0<=i<64 for i in ids),"Address layout")
    chosen = scores[ids]
    require(np.array_equal(np.sort(scores)[-4:][::-1],chosen),"Top-four raw addresses")
    mass = np.exp((chosen-chosen[0])/5)
    mass /= mass.sum()
    np.testing.assert_allclose(mass,c["selected_weights"],atol=2e-7,rtol=2e-6)
    weights = np.array(c["selected_weights"])
    raw_norms = weights*c["value_norm"]
    norms = np.array(c["selected_pre_cap_norms"])
    clip = np.maximum(1,norms)
    np.testing.assert_allclose(raw_norms,norms,atol=2e-5,rtol=1e-5)
    np.testing.assert_allclose(clip,c["selected_cap_divisors"],atol=1e-8)
    require(c["saturated_slots"]==int(np.count_nonzero(norms>1)), "Saturation count")
    require(c["pooled_norm"]>0 and c["value_norm"]>0 and 0<=c["recurrence_max_abs"]<2e-6,
            "Undefined direction or inconsistent recurrence receipt")
    check_close(float(np.sum(weights/clip))*c["value_norm"],c["pooled_norm"],"Pooled norm",atol=2e-5,rtol=1e-5)
    check_close(c["direction_cosine"],1.0,"Value vs pooled cosine",atol=1e-8)
    require(0<=c["direction_max_abs"]<1e-5, "Direction discrepancy")
    result = {"address":scores}
    for key, vector in (("mask",np.ones(4)), ("weights",weights), ("capped",weights/clip)):
        s = np.zeros(64)
        s[ids] = vector
        result[key] = s
    return result


def check_twin_geometry(x, y, stages):
    xs, ys = check_write(x), check_write(y)
    for stage in ("address","mask","weights"):
        check_close(float(np.linalg.norm(xs[stage]-ys[stage])),stages[stage]["D"],stage+" distance",atol=2e-5,rtol=2e-5)
    # Each occupied row is a positive multiple of the same value. The norm of
    # the two vectors and their observed distance suffice to recover the Gram
    # terms and independently predict the twin distance of routed slot maps.
    nx,ny = x["checks"]["value_norm"],y["checks"]["value_norm"]
    dv = stages["value"]["D"]
    for label,coeff in (("routed","weights"),("deposit","capped")):
        a,b = xs[coeff],ys[coeff]
        norm2 = np.linalg.norm(a*nx - b*ny)**2 + np.dot(a,b)*(dv*dv-(nx-ny)**2)
        check_close(math.sqrt(max(0,norm2)),stages[label]["D"],label+" distance",atol=2e-4,rtol=3e-4)
    check_close(stages["deposit"]["D"]*.1, stages["bank1"]["D"],"First bank twin distance",atol=2e-5,rtol=2e-4)


def pair_scores(records, labels, allowed):
    x,y = records
    require(x["own"]==y["swapped"] and y["own"]==x["swapped"] and x["zero"]==y["zero"],"Reciprocal/zero controls")
    outcomes = {}
    for arm in ARMS:
        left,right = x[arm],y[arm]
        for p in (left,right):
            require(set(p)=={"a","b","c"} and math.isfinite(p["a"]) and math.isfinite(p["b"])
                    and type(p["c"]) is int and p["c"] in allowed,"Score record or candidate")
            local_winner = min(zip(labels,(p["a"],p["b"])),key=lambda pair:(-pair[1],pair[0]))[0]
            require(p["c"] not in labels or local_winner==p["c"],"32-way winner contradicts twin scores")
        signed = (left["a"]-left["b"],right["b"]-right["a"])
        outcomes[arm] = dict(M=fmean(signed),two=fmean(1 if s>0 else .5 if s==0 else 0 for s in signed),
                             c=fmean(r["c"]==t for r,t in zip((left,right),labels)))
    for arm in ("zero","swapped"):
        outcomes["own-"+arm] = {k:outcomes["own"][k]-outcomes[arm][k] for k in FIELDS}
    return {arm+"/"+k:val for arm,values in outcomes.items() for k,val in values.items()}


def construct_units(rows, inputs, positive):
    index = {row["trial_id"]:row for row in rows}
    require(len(index)==len(inputs)==len(rows) and len(rows)==(64 if positive else 128), "Trial counts")
    groups = {}
    for ref in inputs:
        x = index[ref["trial_id"]]
        require(all(x[k]==v for k,v in ref.items()),"Mismatch with sealed input")
        if x["lane"]!=0:
            continue
        rep,dom,cid=x["replicate"],x["domain"],x["context_id"]
        start = 0 if dom=="familiar" else 16384 if rep=="A" else 16416
        allowed = range(start,start+32)
        y = index[x["donor_trial_id"]]
        labels = (x["cue_id"],y["cue_id"])
        unit = groups.setdefault((rep,cid),{})
        if positive:
            unit.update({"ridge/"+k:v for k,v in pair_scores((x["scores"],y["scores"]),labels,allowed).items()})
            continue
        sx,sy=x["stages"],y["stages"]
        require(set(sx)==set(sy)==set(STAGES), "Writer stage completeness")
        check_twin_geometry(x,y,sx)
        for s in STAGES:
            unit[f"{dom}/{s}/D"] = sx[s]["D"]
            require(sx[s]["D"]==sy[s]["D"]>=0 and math.isfinite(sx[s]["D"]), "Symmetric distance")
            for part in (sx[s],sy[s]):
                require(set(part)=={"D",*ARMS},"Writer stage fields")
            values = pair_scores((sx[s],sy[s]),labels,allowed)
            unit.update({f"{dom}/{s}/"+k:v for k,v in values.items()})
        for a,b in CONTRASTS:
            for k in FIELDS:
                unit[f"{dom}/{a}-{b}/{k}"] = unit[f"{dom}/{a}/own/{k}"]-unit[f"{dom}/{b}/own/{k}"]
        du = f"{dom}/unit_value-pooled_direction/"
        unit[du+"abs_two"] = abs(unit[du+"two"])
    if not positive:
        for unit in groups.values():
            for s in STAGES:
                for k in FIELDS:
                    unit[f"familiar-unseen/{s}/{k}"] = unit[f"familiar/{s}/own/{k}"] - unit[f"unseen/{s}/own/{k}"]
    return groups


def resample(units, official):
    tallies = {}
    count = 0
    for group,blocks in (("A",("A",)),("B",("B",)),("pooled",REPS)):
        rng = np.random.default_rng(130311)
        rows, draws = [], []
        for rep in blocks:
            subset = [row for (r,_),row in sorted(units.items()) if r==rep]
            require(len(subset)==16, "Replica size")
            draws.append(rng.integers(16,size=(20000,16))+len(rows))
            rows.extend(subset)
        joined = np.concatenate(draws,axis=1)
        metrics = official[group]["metrics"]
        require(official[group]["units"]==len(rows) and all(m.keys()==metrics.keys() for m in rows),"Metric coverage")
        cache = {}
        observations = tallies[group] = {}
        for name,est in metrics.items():
            vector = tuple(row[name] for row in rows)
            if vector not in cache:
                v = np.asarray(vector)
                quantiles = np.quantile(v[joined].mean(axis=1),[.025,.975])
                cache[vector] = [fmean(v),*quantiles,*np.quantile(v,[0,.25,.5,.75,1])]
            measured = cache[vector]
            for a,b in zip(measured,[est["mean"],*est["ci95"],*est["five_number"]],strict=True):
                check_close(a,b,name)
            observations[name] = measured
            count += 1
    return tallies, count


def recount_gates(writer, positive):
    gates, paths = {}, {}
    def add(key, rows, rule):
        reps = {r:bool(rule(rows[r])) for r in REPS}
        gates[key] = dict(status="PASS" if all(reps.values()) else "FAIL",replications=reps)
    def above(measure,floor,lower):
        return measure[0]>=floor and measure[1]>lower
    def strong(metrics,prefix):
        return above(metrics[prefix+"/own/two"],.65,.50) and metrics[prefix+"/own/M"][1]>0
    def depends(name, required):
        missing = [x for x in required if gates[x]["status"]!="PASS"]
        gates[name] = dict(status="BLOCKED" if missing else "PASS",unmet=missing)
    add("original_grammar",positive,lambda m:above(m["ridge/own/c"],.40,1/32) and
        all(above(m["ridge/own-"+a+"/c"],.20,0) for a in ("swapped","zero")))
    for dom in DOMAINS:
        for s in STAGES:
            add(f"strong/{dom}/{s}",writer,lambda m:strong(m,dom+"/"+s))
        for a,b in EDGES | {ANCHOR}:
            add(f"drop/{dom}/{a}-{b}",writer, lambda m:strong(m,dom+"/"+a) and above(m[f"{dom}/{a}-{b}/two"],.10,0))
        add("assay_rescue/"+dom,writer,lambda m:strong(m,dom+"/pooled_direction") and
            above(m[f"{dom}/pooled_direction-deposit/two"],.10,0))
        du = dom+"/unit_value-pooled_direction/"
        add("directional_agreement/"+dom,writer,lambda m:strong(m,dom+"/unit_value") and strong(m,dom+"/pooled_direction")
            and m[du+"abs_two"][-1]==0 and abs(m[du+"M"][0])<=.001)
        dependent = ["original_grammar",f"drop/{dom}/input-deposit"]
        depends(f"replicated_anchor/{dom}",dependent)
        depends(f"measurement_sensitivity/{dom}",[*dependent,"assay_rescue/"+dom])
        depends(f"preserved_value_discrimination/{dom}",[*dependent,"assay_rescue/"+dom,"directional_agreement/"+dom])
        details = {}
        for name, stages in PATHS.items():
            passed = [f"{a}-{b}" for a,b in zip(stages,stages[1:]) if gates[f"drop/{dom}/{a}-{b}"]["status"]=="PASS"]
            weak = next((s for s in stages if gates[f"strong/{dom}/{s}"]["status"]!="PASS"),None)
            details[name]=dict(first_unqualified_stage=weak,first_qualified_drop=passed[0] if passed else None,qualified_drops=passed)
        paths[dom]=dict(anchor_status=gates[f"replicated_anchor/{dom}"]["status"],paths=details)
    return gates, paths


def verify(folder):
    pins, data = load_archive(folder)
    check_receipts(data,pins)
    panel, summary = data["panels.json"],data["summary.json"]
    results,count = {},0
    for label,key in (("writer","keyed"),("positive","positive")):
        units = construct_units(data[label+"_predictions.jsonl"], panel[key], label=="positive")
        results[label], n = resample(units,summary["families"][label])
        count += n
    gates,paths = recount_gates(**results)
    require(gates==summary["gates"] and paths==summary["diagnosis"],"Decision or diagnosis disagreement")
    return dict(status="verified",numeric_files=len(pins),keyed_lanes=len(panel["keyed"]),
                positive_lanes=len(panel["positive"]),calibrated_readers=len(data["calibration.json"]["readers"]),
                means=count,interval_endpoints=2*count,distribution_quantiles=5*count,
                decision_count=len(gates),decision_statuses=dict(Counter(v["status"] for v in gates.values())))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder",type=Path,default=Path(__file__).resolve().parent)
    print(json.dumps(verify(ap.parse_args().folder),indent=2))
