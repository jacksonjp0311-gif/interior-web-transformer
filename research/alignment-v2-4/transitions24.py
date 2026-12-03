"""Descriptive paired contrasts on closed, independently checked native receipts only."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(root):
    path = root / "seal/qualification.jsonl.gz"
    with path.open("rb") as f:
        h = hashlib.file_digest(f,"sha256").hexdigest()
    recount = json.loads((root/"seal_recount.json").read_bytes())
    if h != recount["raw_sha256"] or recount["native_rows"] != 20160:
        raise ValueError("Expected a full, recounted seal")
    lanes = defaultdict(dict)
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["type"] != "trial":
                continue
            name,seed = row["model"].split(".")
            k = (row["split"], seed, row["group"], row["assignment"], row["query"],
                 row["facts"], row["delay"], row["interference"])
            if name in lanes[k]:
                raise ValueError("Duplicate observation")
            lanes[k][name] = row
    if len(lanes) != 4032:
        raise ValueError("Incomplete paired grid")
    return lanes, recount["selected_arm"]


def aligned(lanes):
    for key,arms in lanes.items():
        if len(arms) != 5 or len({v["target"] for v in arms.values()}) != 1:
            raise ValueError("Unmatched treatment")
        y = arms["A"]["target"]
        values = {}
        for arm,row in arms.items():
            scores = row["scores"]["correct"]
            d = row["alignment"]
            values[arm] = int(scores["winner"]==y)
            values[arm+"_restricted"] = int(scores["restricted_winner"]==y)
            values[arm+"_gain"] = int(d["gain_only"]["winner"]==y)
            values[arm+"_bound"] = int(d["blend_sufficient"])
            if arm.endswith("gate"):
                continue
            p = arm[0]+"_"
            values[p+"stored"] = int(d["direction_margin"]>0 and d["direction_winner"]==y)
            values[p+"raw"] = int(d["retrieval"]["winner"]==y)
            values[p+"raw_bound"] = int(d["raw_sufficient"])
            values[p+"direct" if arm=="A" else p+"inherited"] = int(d["control"]["winner"]==y)
            for name in ("gamma","c","error_norm","cosine","direction_margin"):
                values[p+name] = d[name]
            for name in ("rank","margin"):
                values[p+name] = d["retrieval"][name]
        yield key, values


def ci(records,left,right):
    # Both seeds, both assignments, queries and all applicable conditions remain
    # in the context cluster. This is a descriptive average across fitted seeds.
    grouped = defaultdict(list)
    for k,d in records:
        grouped[k[0],k[2]].append(d[left]-d[right])
    rng = np.random.default_rng(210901)
    parts = []
    for panel in ("A","B"):
        scores = np.array([np.mean(grouped[panel,i]) for i in range(24)])
        parts.append(rng.choice(scores,(10000,len(scores)),replace=True).mean(1))
    lo,hi = np.percentile(np.mean(parts,axis=0),[2.5,97.5])
    return f"{100*np.mean([d[left]-d[right] for _,d in records]):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def describe(rows,selection):
    lines = ["# Matched native transitions", "",
        "This supplementary analysis follows the registered interventions. It pools the same 48 twin groups across fitted seeds for description. The [decision](QUALIFICATION.md) still uses separate panel and seed gates.",
        "", "A is the inherited system. Its direct expression is a counterfactual. B and C use the simple row and the robust direction. Their inherited control applies the old controller to the new bank. Each column counts the same questions. STORE counts strict wins on isolated normalized target directions. Raw counts top-1 on the addressed vector alone. Direct, gate and inherited count native top-1 with the corresponding readout. The last column shows the selected system's diagnostic candidate score.",
        "", "A raw miss following a strict STORE win occurs before query blending. Direct misses after raw wins isolate competition introduced by the blend. Gate versus direct changes both gain and background. Gate versus gain alone changes only attenuation while holding the effective read coefficient fixed. Counts in either direction concern specific paired interventions. They cannot prove that all information was erased or that a gate is optimal.",
        "", "The intervals below are supplementary, pointwise 95% percentile intervals in percentage points. They use 10,000 twin-cluster resamples stratified by panel with seed 210901, keeping both trained seeds and repeated trials together. They condition on these fits and use question weighting. For delays with two facts, each twin contributes twice as many questions as for one fact. These pooled summaries do not replace any registration threshold."]
    for label,choose in [("Immediate",lambda k:k[6]==0),("All delays",lambda k:k[6]>0),
                         ("32 competing writes",lambda k:k[6:]==(32,"competing"))]:
        subset = [(k,v) for k,v in rows if choose(k)]
        def count(name):
            return sum(d[name] for _,d in subset)
        lines += ["",f"## {label} · {len(subset):,} questions per arm","",
                  "| Encoder | STORE | Raw | Inherited | Direct | Gate | Selected 32-way |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for a in "ABC":
            p = a+"_"
            names = [p+"stored",p+"raw","A" if a=="A" else p+"inherited",p+"direct",
                     p+"gate" if a!="A" else None,selection+"_restricted" if selection[0]==a else None]
            lines.append("| "+a+" | "+" | ".join(str(count(n)) if n else "—" for n in names)+" |")
        lines += ["","| Transition | Gains | Losses | Net pp [95% interval] |",
                  "|---|---:|---:|---:|"]
        edges = [(a+"_stored",a+"_raw") for a in "ABC"]+[(a+"_raw",a+"_direct") for a in "ABC"]
        edges += [("A","A_direct"),("A","B_inherited"),("A","C_inherited"),
                  ("A_direct","B_direct"),("B_direct","C_direct"),("B_gate","C_gate")]
        for a in "BC":
            edges += [(a+"_direct",a+"_gate"),(a+"_gate_gain",a+"_gate")]
        if ("A",selection) not in edges and selection!="A":
            edges.append(("A",selection))
        for before,after in edges:
            gain = sum(d[after]>d[before] for _,d in subset)
            loss = sum(d[after]<d[before] for _,d in subset)
            lines.append(f"| {before} → {after} | {gain} | {loss} | {ci(subset,after,before)} |")
        lines += ["","Medians use the original compatible value scale for c and error, unit directions for gamma, and native logits for margins. Bound columns count sufficient inequalities. A's blend bound concerns A_direct.",
                  "", "| Encoder | γ | c | ‖e‖ | cosine | STORE margin | Raw rank | Raw margin | Raw bound | Direct bound | Gate bound |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in "ABC":
            p = a+"_"
            nums = [f"{np.median([d[p+key] for _,d in subset]):.5g}" for key in
                    ("gamma","c","error_norm","cosine","direction_margin","rank","margin")]
            nums += [str(count(p+"raw_bound")),str(count("A_bound" if a=="A" else p+"direct_bound")),
                     str(count(p+"gate_bound")) if a!="A" else "—"]
            lines.append("| "+a+" | "+" | ".join(nums)+" |")
    lines += ["","[Full per-cell counts and quantiles](results/alignment_recount.json) · [Raw native evidence](results/seal/qualification.jsonl.gz) · [Replay](REPLAY.md)"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, winner = read(args.results)
    with args.output.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(describe(list(aligned(data)),winner))
