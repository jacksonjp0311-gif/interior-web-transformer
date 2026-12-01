"""Independently replay qualification v1.2.0 from its published, scored archive.

Run with Python and NumPy. This post-scoring verifier checks the frozen panel,
archived observations, cluster-resampled metrics and decision rules. Its input
is the recorded model output; replaying the model itself requires local assets.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean

REPS = ("A", "B")
STAGES = [f"s{site}_{kind}" for site in range(1, 6) for kind in ("input", "deposit", "bank")]
NUMERIC_FILES = {
    "panels.json", "calibration.json", "writer_predictions.jsonl", "positive_predictions.jsonl",
    "mqar_predictions.jsonl", "utility_predictions.jsonl", "utility_timings.jsonl",
    "execution.json", "resource.json", "timings.jsonl", "summary.json",
}
# Hash of the compact, sorted JSON mapping of these eleven filenames to their SHA-256 digests.
NUMERIC_INDEX_SHA256 = "655967f0df32b8a573db4818f13c44607dacc16b74a0c9df5ac7d60437935045"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_archive(folder):
    manifest = json.loads((folder / "archive_sha256.json").read_bytes())
    require(NUMERIC_FILES <= manifest.keys(), "Missing archived numeric file")
    pins = {name:manifest[name] for name in NUMERIC_FILES}
    encoded = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode("ascii")
    require(sha256(encoded) == NUMERIC_INDEX_SHA256, "Changed numeric archive checksum index")
    data = {}
    for name, expected in manifest.items():
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and ".." not in name, "Invalid archive filename")
        raw = (folder / name).read_bytes()
        # Markdown can acquire CRLF on checkout. Numeric files preserve the archived bytes.
        canonical = raw.replace(b"\r\n", b"\n") if name.endswith(".md") else raw
        require(sha256(canonical) == expected, f"SHA-256 mismatch for {name}")
        if name in NUMERIC_FILES:
            data[name] = ([json.loads(line) for line in raw.splitlines()] if name.endswith(".jsonl")
                          else json.loads(raw))
    require((folder / "panels.sha256").read_text().strip() == pins["panels.json"], "Panel checksum file")
    return data, pins


def close(a, b, context):
    require(math.isfinite(float(a)) and math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12),
            f"Numerical disagreement {context}: {a!r} != {b!r}")


def indexed(rows, field="trial_id"):
    out = {r[field]:r for r in rows}
    require(len(rows) == len(out), "Duplicate trial")
    return out


def checked_rows(predictions, inputs):
    saved, original = indexed(predictions), indexed(inputs)
    require(saved.keys() == original.keys(), "Prediction coverage mismatch")
    for k, row in saved.items():
        require(all(row[label] == value for label, value in original[k].items()), "Observed input identity changed")
    return saved


def pair_statistics(pair, true_ids):
    # Signed truth-versus-foil margin for each recipient. Average the two margins;
    # a tie counts as half of one two-alternative decision.
    margins = [p[t] - p[f] for p,t,f in zip(pair, ("a","b"), ("b","a"))]
    out = dict(M=fmean(margins), two=fmean(0.5 if n==0 else float(n>0) for n in margins))
    for field in ("c", "v"):
        if field in pair[0]:
            out[field] = fmean(r[field] == label for r,label in zip(pair,true_ids))
    return out


def pair_block(out, prefix, lane0, lane1, labels):
    arms = [k for k in lane0 if k != "D"]
    require(lane0["own"] == lane1["swapped"] and lane1["own"] == lane0["swapped"]
            and lane0["zero"] == lane1["zero"], "Swap or zero mirror mismatch")
    if "reset" in arms:
        require(lane0["reset"] == lane1["reset"], "Query-only twins disagree")
    all_metrics = {a:pair_statistics((lane0[a],lane1[a]), labels) for a in arms}
    for arm, scores in all_metrics.items():
        for k,v in scores.items():
            out[f"{prefix}/{arm}/{k}"] = v
    for ctrl in set(arms) & {"zero","swapped","reset"}:
        for k,v in all_metrics["own"].items():
            out[f"{prefix}/own-{ctrl}/{k}"] = v - all_metrics[ctrl][k]
    if "intact" in arms:
        for k,v in all_metrics["intact"].items():
            out[f"{prefix}/intact-own/{k}"] = v - all_metrics["own"][k]


def writer_units(pred, inputs, positive):
    by_input = checked_rows(pred, inputs)
    groups = defaultdict(dict)
    for row in inputs:
        if row["lane"] != 0:
            continue
        x, y = by_input[row["trial_id"]], by_input[row["donor_trial_id"]]
        labels = (x["cue_id"], y["cue_id"])
        metrics = groups[x["replicate"], x["context_id"]]
        if positive:
            pair_block(metrics, "ridge", x["scores"], y["scores"], labels)
            continue
        domain = row["domain"]
        require(set(x["stages"]) == set(y["stages"]) == set(STAGES), "Unexpected stage set")
        for stage in STAGES:
            prefix = domain+"/"+stage
            left, right = x["stages"][stage], y["stages"][stage]
            require(left["D"] == right["D"] >= 0, "Invalid or asymmetric twin distance")
            metrics[prefix+"/D"] = left["D"]
            pair_block(metrics, prefix, left, right, labels)
        for readout in ("native","transfer"):
            pair_block(metrics, domain+"/"+readout, x[readout], y[readout], labels)
        for a,b in zip(STAGES,STAGES[1:]):
            metrics[f"{domain}/{a}-{b}/two"] = metrics[f"{domain}/{a}/own/two"] - metrics[f"{domain}/{b}/own/two"]
    if not positive:
        for values in groups.values():
            for stage in [*STAGES,"native","transfer"]:
                for metric in ("two","c"):
                    values[f"familiar-unseen/{stage}/{metric}"] = (
                        values[f"familiar/{stage}/own/{metric}"] - values[f"unseen/{stage}/own/{metric}"])
    return groups


def capacity_units(raw, cases, facts):
    cases = [r for r in cases if r["fact_count"] == facts]
    raw = [r for r in raw if r["facts"] == facts]
    index = {(r["replicate"], r["context_id"], r["position"], r["delay"]):r for r in raw}
    require(len(index) == len(raw) == 2*facts*len(cases), "Capacity denominator")
    gs = {}
    for case in cases:
        key = case["replicate"], case["context_id"]
        targets = {i:t for i,t in enumerate(case["labels"]) if t != -100}
        require(len(targets) == facts, "Wrong number of official labels")
        metrics = gs[key] = {}
        for d in (0,1):
            observations = [index[(*key,p,d)] for p in targets]
            require([r["target"] for r in observations] == list(targets.values()), "Official MQAR target alignment")
            for r in observations:
                b = r["boundary_bytes"]
                require((b["web16"],b["web64"],b["intact"]) == (131072,524288,(2*facts+2*d)*8),
                        "Capacity boundary bytes")
            for arm in ("web16","web64","dictionary","reset","intact"):
                for field in ("c","v"):
                    metrics[f"d{d}/{arm}/{field}"] = fmean(r["arms"][arm][field] == r["target"] for r in observations)
            for a,b in (("web16","reset"), ("web64","reset"), ("web16","intact"), ("web64","intact"), ("web64","web16")):
                for field in ("c","v"):
                    metrics[f"d{d}/{a}-{b}/{field}"] = metrics[f"d{d}/{a}/{field}"] - metrics[f"d{d}/{b}/{field}"]
        for arm in ("web16","web64","dictionary","reset","intact"):
            for field in ("c","v"):
                metrics[f"d0-d1/{arm}/{field}"] = metrics[f"d0/{arm}/{field}"] - metrics[f"d1/{arm}/{field}"]
    return gs


def language_units(raw, clocks, cases):
    inputs = {(r["replicate"],r["trial_id"]):r for r in cases}
    require(len(raw) == len(inputs) == len({(r["replicate"],r["id"]) for r in raw}), "Language denominator")
    times = {(r["replicate"],r["batch_id"],r["arm"]):r for r in clocks}
    require(len(times) == len(clocks) == 24, "Language timing denominator")
    grouped = defaultdict(list)
    for r in raw:
        original = inputs[r["replicate"],r["id"]]
        positions = list(range(original["split"] + 1,len(original["tokens"])))
        require(r["positions"] == positions and r["token_ids"] == original["tokens"] and
                r["targets"] == [original["tokens"][p] for p in positions], "Language targets shifted")
        grouped[r["replicate"],r["batch_id"]].append(r)
    metrics = {}
    for key, rows in grouped.items():
        require(len(rows) == 2, "Incomplete timing cluster")
        m = metrics[key] = {}
        for arm in ("web","reset","intact"):
            t = times[(*key,arm)]
            require(sorted(t["sentence_ids"]) == sorted(r["id"] for r in rows), "Latency batch identity")
            nll, hits = [], []
            for r in rows:
                require(len(r["targets"]) == len(r["arms"][arm]["nll"]) == len(r["arms"][arm]["v"]),
                        "Missing language score")
                nll.extend(r["arms"][arm]["nll"])
                hits.extend(actual == target for actual,target in zip(r["arms"][arm]["v"],r["targets"]))
            require(all(math.isfinite(x) and x >= 0 for x in nll), "Invalid target NLL")
            m[arm+"/nll"], m[arm+"/acc"] = fmean(nll),fmean(hits)
            m[arm+"/seconds"] = t["seconds"]
            m[arm+"/boundary_bytes"] = t["boundary_bytes"]
            m[arm+"/sampled_rss_bytes"] = t["sampled_peak_rss"]
        for ctrl in ("reset","intact"):
            m["web/"+ctrl+"/log_time_ratio"] = math.log(m["web/seconds"]) - math.log(m[ctrl+"/seconds"])
            for metric in ("nll","acc"):
                m["web-"+ctrl+"/"+metric] = m["web/"+metric] - m[ctrl+"/"+metric]
    return metrics


def independent_families(units, official):
    """Sample complete observed units by indexing, independent of the published count-matrix estimator."""
    import numpy as np

    verified = {}
    checked = 0
    for rep, reps in (("A",("A",)),("B",("B",)),("pooled",REPS)):
        subsets = [[row for (r,_),row in sorted(units.items()) if r == s] for s in reps]
        flat = [r for group in subsets for r in group]
        reference = official[rep]
        require(len(flat) == reference["units"] and flat, "Cluster count")
        names = set(flat[0])
        require(names == set(reference["metrics"]) and all(set(row) == names for row in flat), "Metric coverage")
        rng = np.random.default_rng(120211)
        blocks, offset = [], 0
        for group in subsets:
            blocks.append(rng.integers(len(group), size=(20000,len(group))) + offset)
            offset += len(group)
        resample = np.concatenate(blocks,axis=1)
        memo, summaries = {}, {}
        for name in sorted(names):
            vector = tuple(row[name] for row in flat)
            if vector not in memo:
                arr = np.asarray(vector,dtype=np.float64)
                require(np.isfinite(arr).all(), "Nonfinite archived metric")
                means = arr[resample].mean(axis=1)
                memo[vector] = (fmean(vector), *np.quantile(means, [.025,.975]),
                                *np.quantile(arr,[0,.25,.5,.75,1]))
            values = memo[vector]
            published = reference["metrics"][name]
            for x,y in zip(values,(published["mean"],*published["ci95"],*published["five_number"]),strict=True):
                close(x,y,rep+"/"+name)
            summaries[name] = values[:3]  # point, lower, upper
            checked += 1
        verified[rep] = summaries
    return verified, checked


def gate_recount(families, official):
    """Derive the prespecified decisions using independently resampled intervals."""
    gates = {}
    def gate(name, family, test):
        if family in families:
            per = {r:bool(test(families[family][r])) for r in REPS}
            expected = official[name]
            require(expected["replications"] == per, "Gate replication flags: "+name)
            verdict = "PASS" if all(per.values()) else "FAIL"
        else:
            verdict = "BLOCKED"
        require(official[name]["status"] == verdict, "Gate status: "+name)
        gates[name] = verdict

    def positive_margin(m, name):
        est, low, _ = m[name+"/own/two"]
        return est >= .65 and low > .5 and m[name+"/own/M"][1] > 0

    def identity_gate(m,name,field,level,lift):
        base = 1/32 if field == "c" else 0
        mean, lo, _ = m[f"{name}/own/{field}"]
        return mean >= level and lo > base and all(
            m[f"{name}/own-{control}/{field}"][0] >= lift and m[f"{name}/own-{control}/{field}"][1] > 0
            for control in ("swapped","zero"))
    gate("original_grammar","positive",lambda m:identity_gate(m,"ridge","c",.4,.2))
    for domain in ("familiar","unseen"):
        for s in STAGES:
            gate("writer/"+domain+"/"+s,"writer",lambda m:positive_margin(m,domain+"/"+s))
        for a,b in zip(STAGES,STAGES[1:]):
            path=f"{domain}/{a}-{b}/two"
            gate(f"drop/{domain}/{a}-{b}","writer",
                 lambda m:positive_margin(m,domain+"/"+a) and m[path][0] >= .10 and m[path][1] > 0)
        for group, stage in (("enrolled","s5_bank"),("no_enrollment","transfer")):
            path=f"{domain}/{stage}"
            gate(group+"/"+domain,"writer",lambda m:positive_margin(m,path) and identity_gate(m,path,"c",.2,.1))
        for field,chance in (("c",1/32),("v",0)):
            gate(f"native/{domain}/{field}","writer",lambda m:identity_gate(m,domain+"/native",field,.2,.1))
            k=f"{domain}/native/intact/{field}"
            gate(f"intact/{domain}/{field}","writer",lambda m:m[k][0] >= .2 and m[k][1] > chance)
    for s in STAGES:
        k=f"familiar-unseen/{s}/two"
        gate("familiar_advantage/"+s,"writer",lambda m:m[k][0] >= .1 and m[k][1] > 0)
    capacity = []
    for num in (2,4):
        family=f"mqar{num}"
        gate("dictionary/"+family,family,lambda m:all(m[f"d{x}/dictionary/v"][0] == 1 for x in (0,1)))
        for delay in (0,1):
            for slots in (16,64):
                arm=f"d{delay}/web{slots}"
                for field in ("c","v"):
                    name=f"capacity/{num}/{arm}/{field}"
                    capacity.append(name)
                    gate(name,family,lambda m:m[f"{arm}/{field}"][0] >= .25 and
                         m[f"{arm}-reset/{field}"][0] >= .1 and m[f"{arm}-reset/{field}"][1] > 0)
    for ctrl in ("reset","intact"):
        gate("language_quality/"+ctrl,"utility",lambda m:m[f"web-{ctrl}/nll"][2] <= .25 and
             m[f"web-{ctrl}/acc"][1] >= -.10)
        gate("language_latency/"+ctrl,"utility",lambda m:m[f"web/{ctrl}/log_time_ratio"][2] <= math.log(1.25))
    gate("language_carry_bytes","utility",lambda m:m["web/boundary_bytes"][0] <= m["intact/boundary_bytes"][0])
    def dependent(name, children):
        unmet = [c for c in children if gates[c] != "PASS"]
        state = "BLOCKED" if unmet else "PASS"
        require(official[name]["status"] == state and set(official[name]["unmet"]) == set(unmet),
                "Dependent claim: "+name)
        gates[name] = state
    dependent("transferable_packet_recall",["original_grammar","no_enrollment/familiar","no_enrollment/unseen"])
    dependent("native_transfer",["transferable_packet_recall",
              *[f"native/{d}/{field}" for d in ("familiar","unseen") for field in ("c","v")]])
    dependent("capacity_across_grid",["dictionary/mqar2","dictionary/mqar4",*capacity])
    dependent("practical_utility",["native_transfer","capacity_across_grid","language_quality/reset",
              "language_quality/intact","language_latency/reset","language_latency/intact","language_carry_bytes"])
    require(set(gates)==set(official),"Extra gate(s) in published outcomes")
    return gates


def verify_calibration(cal):
    require(len(cal["readers"]) == 60 and cal["reference_streams"] == 384 and cal["committed_stage"] == "s5_bank",
            "Reference count or commit boundary")
    cells = {(r["replicate"],r["domain"],r["stage"]) for r in cal["readers"]}
    require(cells == {(r,d,s) for r in REPS for d in ("familiar","unseen") for s in STAGES},
            "Reference site coverage")
    for r in cal["readers"]:
        require([a["role"] for a in r["references"]] == ["prototype","prototype","calibration"], "Calibration separation")
        require(len({a["ref_id"] for a in r["references"]}) == 3 and math.isfinite(r["rms_before_floor"]) and
                r["scale"] == max(r["rms_before_floor"],1e-8), "Reference calibration scale")
        require(all(re.fullmatch(r"[0-9a-f]{64}",x) for x in
                    [r[k] for k in ("center_sha256","unit_prototypes_sha256","calibration_cosines_sha256")]
                    +[a["feature_sha256"] for a in r["references"]]),"Calibration hash format")


def verify(folder):
    data, pins = load_archive(folder)
    panels = data["panels.json"]
    summary = data["summary.json"]
    guard = data["resource.json"]
    execution = data["execution.json"]
    require(summary["status"] == "complete" and not summary["unavailable"], "Incomplete published measurements")
    require(summary["draws"] == 20000 and summary["seed"] == 120211, "Wrong bootstrap specification")
    require(all(pins[k] == v for k,v in summary["sha256"].items()), "Mismatched summary input hash")
    require(execution == {"panel_sha256": pins["panels.json"],
                          "suites": {"writer": "complete", "capacity": "complete", "utility": "complete"}},
            "Campaign completion receipt")
    observed_counts = {name:len(data[name]) for name in sorted(NUMERIC_FILES) if name.endswith("_predictions.jsonl")}
    require(observed_counts == guard["completed_rows"] and guard["status"] == "complete" and
            guard["scorer_exit"] == 0, "Guard counts or completion status")
    require(0 < guard["wall_seconds"] <= 1800 and 0 < guard["peak_process_working_set_bytes"] <= 48*1024**3 and
            0 < guard["log_and_prediction_bytes"] < 1024**3 and 0 < guard["compute_affinity_logical_cpus"] <= 8,
            "Guard resource envelope")
    require((guard["torch_threads"],guard["interop_threads"]) == (8,1), "Guard thread counts")
    verify_calibration(data["calibration.json"])
    stages = [event["stage"] for event in data["timings.jsonl"]]
    require(stages.count("writer_calibration_sealed") == 1 and
            stages.index("writer_calibration_sealed") < stages.index("writer_capture"), "Calibration chronology")

    units = {
        "writer": writer_units(data["writer_predictions.jsonl"], panels["keyed"], False),
        "positive": writer_units(data["positive_predictions.jsonl"], panels["positive"], True),
        "mqar2": capacity_units(data["mqar_predictions.jsonl"], panels["mqar"], 2),
        "mqar4": capacity_units(data["mqar_predictions.jsonl"], panels["mqar"], 4),
        "utility": language_units(data["utility_predictions.jsonl"], data["utility_timings.jsonl"], panels["language"]),
    }
    require(units.keys() == summary["families"].keys(), "Measurement families")
    families = {}
    checked = 0
    for name, clustered in units.items():
        families[name], count = independent_families(clustered, summary["families"][name])
        checked += count
    decisions = gate_recount(families, summary["gates"])
    for domain in ("familiar","unseen"):
        first = next((s for s in STAGES if decisions[f"writer/{domain}/{s}"] != "PASS"), None)
        require(first == summary["first_unqualified_stage"][domain], "First unqualified stage")
    return {
        "status": "verified", "numeric_files": len(pins), "observed_rows": observed_counts,
        "utility_arm_timing_records": len(data["utility_timings.jsonl"]),
        "family_count": len(families), "replications": list(REPS), "pooled_intervals": "stratified by replication",
        "metric_means": checked, "interval_endpoints": 2*checked, "distribution_quantiles": 5*checked,
        "checked_decisions": len(decisions), "decision_counts": dict(Counter(decisions.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory containing the archived numeric files and checksum index")
    print(json.dumps(verify(parser.parse_args().folder), indent=2))


if __name__ == "__main__":
    main()
