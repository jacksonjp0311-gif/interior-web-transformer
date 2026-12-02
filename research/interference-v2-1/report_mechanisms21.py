"""Postscore v2.1 geometry, output competition and budget reports. Standard library only."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROLES = ("selected", "warm", "selected_init", "v20", "v20_init")
ROLE_NAMES = dict(zip(ROLES, ("Selected fit", "Selected warm start", "Selected initialization",
                             "v2.0 fit", "v2.0 initialization")))
SEEDS = (201, 202)
BANKS = ("correct", "swapped", "zero", "none")
GIB = 2**30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(data)


def pretty(x, digits=3):
    return "—" if x is None else f"{x:,.{digits}f}"


def quantiles(v):
    """Exact type-seven empirical order statistics, as in the registered scorer."""
    if not v:
        return [None]*5
    v = sorted(v)
    def get(p):
        x = (len(v)-1)*p
        i = int(x)
        return v[i]+(x-i)*(v[min(i+1,len(v)-1)]-v[i])
    return [get(p) for p in (0,.25,.5,.75,1)]


def iqr(v, precision=2):
    _, l, m, h, _ = quantiles(v)
    return "—" if m is None else f"{m:.{precision}f} [{l:.{precision}f}, {h:.{precision}f}]"


def table(labels, rows):
    return "\n".join(["| "+" | ".join(labels)+" |", "|"+"|".join(["---"]*len(labels))+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def parse_trial(row):
    d = row["storage"]
    scores = row["scores"]
    y = row["target"]
    n, delay = row["facts"], row["delay"]
    t = d["fact_step"]
    nsteps = n+delay
    alpha, local = d["alphas"], d["local_scales"]
    require(len(alpha)==len(local)==len(d["abs_overlap_query"])==nsteps and 0<=t<n,"Wrong trace length")
    require(len(d["later_abs_overlap_target_key"])==nsteps-t-1, "Wrong overlap alignment")
    product = math.prod(alpha[t+1:])
    require(math.isclose(d["cap_product"],product,rel_tol=1e-10,abs_tol=1e-12), "Global cap product")
    require(math.isclose(d["later_log_cap_product"],sum(math.log(a) for a in alpha[t+1:]),abs_tol=1e-10),
            "Log cap product")
    require(row["state_bytes"]<=524288 and row["zero_matches_disabled_residual"],"Persistent state/reset")
    out = {"cap":product if d["cap_product_applicable"] else None,
           "clip":min(local) if row["writer"]=="selective62" else None,
           "mean_distractor_overlap":mean(d["later_abs_overlap_target_key"][-delay:]) if delay else None,
           "self_query_overlap":d["abs_overlap_query"][t], "cos":d["read_anchor_cosine"],
           "read_norm":d["read_norm"], "state_norm":d["state_norm"],
           "writer":row["writer"], "readout":row["readout"], "bytes":row["state_bytes"]}
    require(out["cap"] is None or row["writer"].startswith("additive"),"Inapplicable global cap")
    if "ridge" in d:
        r = d["ridge"]
        require(row["writer"]=="ridge62" and len(r["denominators"])==nsteps, "Ridge covariance scope")
        out.update(mineig=r["min_eigenvalue"],maxeig=r["max_eigenvalue"],skew=r["max_asymmetry"],
                   denom=min(r["denominators"]))
    s = scores["correct"]
    v = s["vocab_size"]
    for b in BANKS:
        z = scores[b]
        require(z["vocab_size"]==v and (z["rank"]==1)==(z["winner"]==y), "Native rank")
        require(z["full_margin"]==z["target_logit"]-z["rival_logit"] and z["rival"]!=y,"Rival margin")
        require((z["rank"]==1 and z["full_margin"]>=0) or (z["rank"]>1 and z["full_margin"]<=0),"Margin and rank")
        out["hit_"+b] = int(z["winner"]==y)
    out.update(full=out["hit_correct"],restricted=int(s["restricted_winner"]==y),
               rival=s["rival"], rank=s["rank"], margin=s["full_margin"], nll=s["log_partition"]-s["target_logit"],
               cue_gap=s["target_logit"]-s["candidate_logits"][row["candidates"].index(row["foil"])],
               swapped_gap=s["full_margin"]-scores["swapped"]["full_margin"],
               zero_gap=s["full_margin"]-scores["zero"]["full_margin"])
    return out


def aggregate(records):
    require(records,"Missing records")
    vector = lambda k:[r[k] for r in records if r.get(k) is not None]
    metrics=("rank","margin","cue_gap","nll","swapped_gap","zero_gap","cap","clip","cos",
             "mean_distractor_overlap","self_query_overlap","read_norm","state_norm","mineig","maxeig","skew","denom")
    counts=Counter(r["rival"] for r in records if not r["full"])
    return {"n":len(records),"hits":{k:sum(vector(k)) for k in ("full","restricted","hit_swapped","hit_zero","hit_none")},
            "summary":{k:{"n":len(v),"mean":mean(v) if v else None,"q0_25_50_75_100":quantiles(v)}
                       for k in metrics for v in [vector(k)]},
            "top_rivals_on_misses":counts.most_common(5),
            "worst_condition_min_P_eigenvalue":min(vector("mineig"),default=None),
            "smallest_update_denominator":min(vector("denom"),default=None),
            "maximum_P_skew":max(vector("skew"),default=None),
            "trials_global_cap_attenuated":sum(x<1 for x in vector("cap")),
            "trials_local_clip_ever":sum(x<1 for x in vector("clip")),
            "writer_readouts":sorted({(r["writer"],r["readout"],r["bytes"]) for r in records})}


def measurements(root):
    seal = root/"seal"
    summary=read(seal/"summary.json")
    raw=seal/"qualification.jsonl.gz"
    require(digest(raw)==summary["raw_sha256"], "Unmatched sealed raw data")
    cells=defaultdict(dict)
    count=Counter()
    aliases=Counter()
    with gzip.open(raw, "rt", encoding="utf8") as f:
        for line in f:
            r=json.loads(line); count[r["type"]]+=1
            if r["type"]!="trial": continue
            role,seed=r["model"].split(".")
            require(r["tag"]=="sealed" and role in ROLES and int(seed) in SEEDS, "Nonsealed trial")
            key=(r["split"],r["facts"],r["delay"],r["interference"],int(seed),role)
            case=(r["group"],r["assignment"],r["query"])
            require(case not in cells[key],"Duplicate trial")
            cells[key][case]=parse_trial(r)
            if "identical_model_source" in r:
                aliases[(r["model"],r["identical_model_source"])]+=1
    complete={}
    partial={}
    for key,rows in sorted(cells.items()):
        panel,n,delay,noise,seed,role=key
        ident=f"{n}/{delay}/{noise}"
        cell=summary["panels"][panel]["cells"].get(ident,{}).get(f"{role}.{seed}")
        if cell is None:
            partial[key]=len(rows)
            continue
        require(len(rows)==len(cell["groups"])*2*n==cell["trials"],"Trial count")
        for group,i in zip(cell["groups"],range(len(cell["groups"])),strict=True):
            group_rows=[rows[group,a,q] for a in (0,1) for q in range(n)]
            for metric,column in (("full","group_full"),("margin","group_margin"),("nll","group_nll")):
                require(math.isclose(mean(r[metric] for r in group_rows),cell[column][i],abs_tol=1e-8),"Group summary")
        complete[key]=rows
    for panel,data in summary["panels"].items():
        for ident,models in data["cells"].items():
            f,d,i=ident.split("/")
            for label in models:
                role,seed=label.split(".")
                require((panel,int(f),int(d),i,int(seed),role) in complete,"Missing completed raw cell")
    return summary,complete,partial,count,aliases


def mechanism_report(summary,cells,partial,count,aliases):
    pooled=defaultdict(list)
    numeric={}
    for key,vals in sorted(cells.items()):
        split,n,d,noise,seed,role=key
        rows=list(vals.values())
        pooled[n,d,noise,role].extend(rows)
        numeric["/".join(map(str,key))]=aggregate(rows)
    experiments=sorted({k[:3] for k in pooled},key=lambda k:(k[1],k[0],k[2]))
    primary=[k for k in experiments if k[1] in (0,32)]
    selected_arch=sorted({(r["writer"],r["readout"]) for k,rows in pooled.items() if k[-1]=="selected" for r in rows})
    ridges=[r for rows in pooled.values() for r in rows if "mineig" in r]
    if ridges:
        ridge_note=(f"Across {len(ridges):,} queried observations with a ridge state, including repeated measurements of the same "
                    f"bank, the smallest terminal inverse-covariance eigenvalue was {min(r['mineig'] for r in ridges):.6g}, "
                    f"the largest asymmetry was {max(r['skew'] for r in ridges):.6g}, and the smallest observed "
                    f"write denominator was {min(r['denom'] for r in ridges):.6g}.")
    else:
        ridge_note="The sealed comparison produced no ridge eigenvalue trajectories. The independent ridge algebra checks are reported in the mathematical fixtures."
    if not any(r["writer"]=="selective62" for rows in pooled.values() for r in rows):
        ridge_note+=" The sealed comparison also contains no selective local-clipping trajectories."
    result=["# v2.1 read geometry and output competition",
            f"The sealed scorer returned **{summary['status']}**. The report reconciles {sum(map(len,cells.values())):,} rows from completed panel, condition, seed and role cells against the archived per-group unrestricted accuracy, margin and NLL. {sum(partial.values()):,} additional rows belonged to incomplete cells. Both seeds used the same panel contexts. The tables pool their observations descriptively; matched uncertainty is reported per panel and seed. [Sealed observations](results/seal/qualification.jsonl.gz) · [Panel and seed-level summary](results/seal/summary.json)",
            "The selected fit received v2.1 training. Its warm start uses the same writer and readout with inherited trained v2.0 weights. Its initialization uses the seeded v2.0 initializer in that architecture. The v2.0 fit and initialization use the original 64-dimensional additive writer and readout. Inherited v2.0 training and v2.1 training can therefore be compared separately. Exactly identical models shared a native evaluation; their logical rows were retained. [Scorer and model fingerprints](qualification21.py)",
            "## Native competition at immediate and 32-write endpoints",
            "Margin is the true logit minus the strongest distinct token over the full vocabulary. A rank of one is a native hit. Distributions report the median and interquartile range among all completed decisions. The frequent rival counts cover misses only. Candidate accuracy uses the registered 32 words."]
    core=[]; geo=[]; differences=[]
    if all((2,d,noise,role) in pooled for d,noise in ((0,"immediate"),(32,"competing"))
           for role in ("selected","warm","v20")):
        def hits(d,noise,role):
            rr=pooled[2,d,noise,role]
            return f"{sum(r['full'] for r in rr)}/{len(rr)}"
        delayed=pooled[2,32,"competing","selected"]
        original=pooled[2,32,"competing","v20"]
        select_wins=sum(r["restricted"] for r in delayed)
        overview=(f"On crossed assignments the selected fit scored **{hits(0,'immediate','selected')}** unrestricted immediately and "
                  f"**{hits(32,'competing','selected')}** after 32 competing writes. Its same-architecture warm start scored "
                  f"{hits(0,'immediate','warm')} and {hits(32,'competing','warm')}, respectively. The old fitted writer and readout "
                  f"scored {hits(0,'immediate','v20')} and {hits(32,'competing','v20')} on these same requests. After 32 competing "
                  f"writes the selected fit ranked the target first among 32 candidates on {select_wins}/{len(delayed)} requests. "
                  f"Its median full-vocabulary target margin was {quantiles([r['margin'] for r in delayed])[2]:.2f} logits, "
                  f"compared with {quantiles([r['margin'] for r in original])[2]:.2f} for the old fit. The paired training contrasts "
                  f"and query-level rank distributions below quantify how much was inherited, added by training, and still lost to "
                  f"native vocabulary competition.")
        result.insert(2,overview)
    for n,d,noise in primary:
        condition=f"{n} / {d} / {noise}"
        for role in ROLES:
            rows=pooled.get((n,d,noise,role),[])
            if not rows: continue
            def vec(k):return [r[k] for r in rows if r.get(k) is not None]
            rival=Counter(r["rival"] for r in rows if not r["full"])
            rival_text=", ".join(f"{i} ({c})" for i,c in rival.most_common(2)) or "—"
            core.append([condition,ROLE_NAMES[role],f"{sum(vec('full'))}/{len(rows)}",f"{sum(vec('restricted'))}/{len(rows)}",
                         iqr(vec("rank"),1),iqr(vec("margin")),iqr(vec("nll")),rival_text])
            geo.append([condition,ROLE_NAMES[role],pretty(mean(vec("cap")) if vec("cap") else None),
                        f"{sum(x<1 for x in vec('clip'))}/{len(vec('clip'))}" if vec("clip") else "—",
                        pretty(mean(vec("mean_distractor_overlap")) if vec("mean_distractor_overlap") else None),
                        pretty(mean(vec("self_query_overlap"))),pretty(mean(vec("cos"))),
                        pretty(min(vec("mineig"),default=None),5)])
        for split in ("A","B"):
            for seed in SEEDS:
                k=(split,n,d,noise,seed)
                if not all((*k,role) in cells for role in ROLES): continue
                r={role:cells[(*k,role)] for role in ROLES}
                require(len({tuple(sorted(x)) for x in r.values()})==1,"Comparison support")
                ranks=lambda role:sum(v["full"] for v in r[role].values())
                c=summary["panels"][split]["training_contrasts"][f"{n}/{d}/{noise}"][str(seed)]["warm"]
                def show(metric,mul=1):
                    v=c[metric]
                    return f"{mul*v['mean']:.2f} [{mul*v['ci95'][0]:.2f}, {mul*v['ci95'][1]:.2f}]"
                differences.append([condition,split,seed,show("full",100),show("full_margin"),
                                    ranks("warm")-ranks("v20"),ranks("v20")-ranks("v20_init"),len(r["selected"])])
    result+=[table(["Facts / delay / writes","Role","Full","32-way","Target rank","Full margin (logits)","NLL (nats)","Top rival IDs (misses)"],core),
             "## Storage and alignment on the same requests",
             ("The selected writer/readout in completed sealed cells was "+", ".join(f"`{w}` / `{rd}`" for w,rd in selected_arch)+". "
              if selected_arch else "No complete selected-model cell was available. ")+ridge_note+
             " The development factorial and the sealed selected-family comparison have different coverage. [Numerical fixtures](fixtures.json)",
             "Cap is the product of all global scales strictly after the queried fact's storage, including any later original fact. Local clipping counts trials with any addressed slice clipped. Distractor overlap is the mean absolute address dot product between the target key and distractor writes only. Own query overlap is the absolute dot product with the queried fact's write address. Anchor cosine compares the raw read vector with the contextual value feature of the queried fact. It precedes the trained residual projection and frozen vocabulary head. The ridge minimum is the smallest measured eigenvalue of the final symmetrized inverse covariance. An empty field means the writer or endpoint lacks the relevant measurement.",
             table(["Facts / delay / writes","Role","Mean cap","Locally clipped","Distractor overlap","Own query overlap","Anchor cosine","Ridge min eigenvalue"],geo),
             "## Trained and inherited differences",
             "Selected minus warm compares added v2.1 training with identical architecture. The intervals below come from the registered whole-context bootstrap paired within each panel and seed. The last two contrasts are signed changes in full-vocabulary hit counts on identical cases. Warm minus v2.0 fit compares architectures with inherited parameters. V2.0 fit minus v2.0 initialization measures the earlier training contribution on these fresh contexts.",
             table(["Facts / delay / writes","Panel","Seed","Selected − warm (pp), 95% CI","Selected − warm margin, 95% CI","Warm − v2.0 fit hits","v2.0 fit − init hits","Trials per role"],differences),
             "Matched bank interventions identify the effect of supplying the correct numerical state for that fixed query. Cap products, address overlaps, eigenvalues and cosines describe the computed trajectory. A correlation with lower native margin does not isolate which operation caused a miss. Changed writer features, read weights and language competition can change together. Stronger causal localization would need separate interventions. Each role's raw correct, swapped, zero and disabled decisions, including the target and rival logits, remain available for per-case inspection. [Method derivations](MATH.md) · [Native controls](STATS.md)"]
    return "\n\n".join(result)+"\n",{"status":summary["status"],"quantiles":[0,.25,.5,.75,1],"raw_types":dict(count),
                "alias_rows":{"/".join(k):v for k,v in aliases.items()},
                "incomplete_rows":{"/".join(map(str,k)):v for k,v in partial.items()},"complete_cells":numeric}

def development_mechanisms(root):
    """Nonselected writers were measured on development. Retain their distinct evidential scope."""
    path=root/"fit"/"development.jsonl.gz"
    selection=read(root/"fit"/"selection.json")
    target_readout=selection["selected_readout"]
    observations=defaultdict(list)
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for line in stream:
            r=json.loads(line)
            if r["type"]!="trial" or not r["tag"].startswith("selection-step"):
                continue
            if r["facts"]==2 and r["delay"]==32 and r["readout"]==target_readout:
                observations[r["interference"],r["writer"]].append(parse_trial(r))
    rows=[]; numeric={}
    for (noise,writer),group in sorted(observations.items()):
        s=aggregate(group)
        numeric[f"{noise}/{writer}"]=s
        metrics=s["summary"]
        rows.append([noise,writer,len(group),sum(r["full"] for r in group),
                     pretty(metrics["cap"]["mean"]),s["trials_local_clip_ever"] if writer=="selective62" else "—",
                     pretty(metrics["mean_distractor_overlap"]["mean"]),pretty(metrics["cos"]["mean"]),
                     pretty(s["worst_condition_min_P_eigenvalue"],5)])
    text="\n\n".join(["## Development writer comparison",
           f"The final selection split also tested writers outside the winning architecture. These rows hold two facts across 32 writes, use the same {target_readout} readout design and include both fitted seeds on shared stimuli. Each family learned its own parameters. Earlier development selection used this same evidence. [Development observations](results/fit/development.jsonl.gz)",
           table(["Writes","Writer","Trials","Full hits","Mean cap","Locally clipped trials","Distractor overlap","Anchor cosine","Ridge min eigenvalue"],rows)])
    return text,numeric


def cost_report(root,stages):
    guards={s:read(root/s/"resource.json") for s in stages}
    runtimes={s:read(root/s/"runtime_resource.json") for s in stages if (root/s/"runtime_resource.json").exists()}
    environments={s:read(root/s/"environment.json") for s in stages if (root/s/"environment.json").exists()}
    labels={"fit":"Development","seal":"Qualification"}
    duration=cpu=0.; highest=0
    rows=[]
    for stage,g in guards.items():
        require(g["stage"]==stage and g["limits"]["memory_bytes"]==48*GIB and g["limits"]["campaign_bytes"]==GIB and
                g["limits"]["aggregate_seconds"]==18000 and g["limits"]["logical_cpus"]==8, "Guard budget mismatch")
        duration+=g["wall_seconds"]; cpu+=g["cpu_seconds"]; highest=max(highest,g["peak_bytes"])
        require(math.isclose(g["aggregate_wall_seconds"],duration,abs_tol=1e-4), "Guard cumulative time")
        rows.append([labels[stage],g["status"],g["logical_cpus"],pretty(g["wall_seconds"]),pretty(g["cpu_seconds"]),
                     f'{g["peak_bytes"]:,}',f'{g["campaign_bytes_before_receipt"]:,}'])
    result=["# v2.1 runtime and storage costs",
            f"The supervised stages used {duration:,.3f} wall seconds ({duration/60:.2f} minutes) and {cpu:,.3f} process-tree CPU seconds including the supervisor. Peak measured memory reached {highest:,} bytes ({highest/GIB:.3f} GiB). The fixed budget allowed 9,000 wall seconds per stage, 18,000 total, eight logical CPUs, 48 GiB memory and 1 GiB combined output. Measurements include loading and preparation. [Guard](guard21.py)",
            table(["Stage","Guard status","Logical CPUs","Wall s","CPU s","Peak bytes","Cumulative output bytes before receipt"],rows),
            "The guard samples combined resident working sets and tracks individual process peaks where provided. It can miss shorter peaks between samples. The recorded campaign size includes private checkpoints, training outputs and logs. " +
            " · ".join(f"[{labels[s]} guard receipt](results/{s}/resource.json)" for s in stages)]
    rr=[]
    for stage,rt in runtimes.items():
        require(rt["frozen_parameters_requiring_grad"]==0 and rt["frozen_head_bytes"]==2034237440, "Native head/freeze evidence")
        for k,v in rt["paths"].items():
            rr.append([labels[stage],k,v["calls"],f'{v["lanes"]:,}',f'{v["token_positions"]:,}',pretty(v["seconds"])])
    if rr:
        result+=["## Native work by path",table(["Stage","Path","Calls","Lanes or head vectors","Token positions or head vectors","Wall s"],rr),
                 "One reusable fp32 native vocabulary matrix occupied 2,034,237,440 bytes in each process. The pinned GGUF occupied 20,419,565,568 bytes on disk. These differ from the per-stream numerical state and from peak physical memory. Every available runtime receipt reports zero native parameters requiring gradients. The training optimizer received only the new memory module parameters. "
                 +" · ".join(f"[{labels[s]} runtime](results/{s}/runtime_resource.json)" for s in runtimes),
                 "The first-layer STORE and full decoder paths have different numbers of operations per position. Native-head counts use the number of residual vectors scored. Runtime instrumentation excludes time outside each named method. Private teacher and current-chunk feature caches facilitate preparation and evaluation. Their allocations and autograd intermediates count toward the guard peak. Runtime-method times and optimizer-step times can overlap."]
    training=root/"fit"/"training.jsonl.gz"
    if training.exists():
        steps=Counter(); joint_seconds=0.; pairs=0; train_rows=0
        with gzip.open(training,"rt",encoding="utf8") as stream:
            for line in stream:
                entry=json.loads(line)
                joint_seconds+=entry["joint_seconds"];pairs+=1
                for model in entry["models"]:
                    steps[model["model"]]+=1
                    train_rows+=len(model["observations"])
        if pairs:
            result+=["## Matched optimization",
                     f"The fit receipt records {sum(steps.values()):,} per-arm optimizer updates across {len(steps)} writer, readout and seed combinations. It contains {pairs:,} grouped optimizer calls and {train_rows:,} synthetic target observations summed across arms. Each arm completed between {min(steps.values())} and {max(steps.values())} updates. Measured grouped update intervals sum to {joint_seconds:,.3f} seconds. Joint intervals include multiple arms sharing a frozen native-head batch. They overlap runtime path measurements. [Training receipt](results/fit/training.jsonl.gz)"]
    result+=["The persistent fp32 payload allowance is 524,288 bytes per stream. The original additive arm allocates 524,288 bytes. Additive 62 and selective 62 allocate 507,904 bytes. Ridge 62 allocates 523,280 bytes including the inverse covariance. Input histories, checkpoints, fixed model weights, allocator overhead and training activations have different storage lifetimes. [State layout and measured fixture](MATH.md)"]
    times=root/"seal"/"live_costs.json"
    if "seal" not in stages or not times.is_file():
        result+=["## Single-stream timing","No closed single-stream timing receipt is available in this archive."]
    else:
        live=read(times)
        result+=["## Single-stream timing",
                 f"The live benchmark returned **{live['status']}**, with {len(live['rows'])} completed method/case observations. It used the selected fit for seed 201 and group zero in each panel. For one- and two-fact inputs, five methods received the same assignment-zero history and query. Each method ran once per case in a single lane. The frozen weights were already resident; there were no extra timed-benchmark warmups. No cross-request history cache was used by the fitted associative methods. [Live receipt](results/seal/live_costs.json) · [Timing implementation](secondary21.py)"]
        arms=defaultdict(list); records=[]; support=defaultdict(dict)
        for x in live["rows"]:
            arms[x["method"]].append(x)
            require(math.isclose(x["store_seconds"]+x["recall_seconds"],x["total_seconds"],abs_tol=1e-7),"Time accounting")
            cohort=x["split"],x["facts"]
            require(x["method"] not in support[cohort],"Duplicate timed event")
            support[cohort][x["method"]]=(x["assignment"],x["query"],x["target"])
            records.append([x["split"],x["facts"],x["method"],pretty(x["store_seconds"]*1000),
                            pretty(x["recall_seconds"]*1000),pretty(x["total_seconds"]*1000),
                            f'{x["retained_payload_bytes"]:,}',"yes" if x["unrestricted_winner"]==x["target"] else "no"])
        for members in support.values():
            require(len(set(members.values()))==1,"Unmatched timed targets")
            if live["status"]=="complete":
                require(len(members)==5,"Incomplete nominal timing cohort")
        if live["status"]=="complete":require(len(support)==4,"Missing live panel/task")
        result+= [table(["Panel","Facts","Method","STORE ms","READ ms","Total ms","Retained bytes","Native hit"],records),
                  "The raw-intact comparator saves a uint32 token vector and reprocesses its entire history. The equal-byte replay comparator allocates a token ring matching the selected state size, including its eight-byte header. V2.0 uses a 524,288-byte associative matrix. Live timings measure the two ordinary-context arms separately. Their token inputs can be identical for these short histories. Method order reverses on the second task. These few observations do not estimate production latency or offer an accuracy-matched speedup."]
    if environments:
        env=next(iter(environments.values()))
        result+=["## Reproduction",f"The archived environment was {env['platform']} {env['arch']}, Python {env['python']}, PyTorch {env['torch']} and NumPy {env['numpy']}. PyTorch used {env['torch_intraop']} intra-op threads and {env['torch_interop']} inter-op thread. Deterministic algorithms were enabled: {env['seeded_deterministic_algorithms']}. "
                 +" · ".join(f"[{labels[s]} environment](results/{s}/environment.json)" for s in environments)]
    return "\n\n".join(result)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--mechanisms",type=Path)
    p.add_argument("--numeric",type=Path)
    p.add_argument("--costs",type=Path,required=True)
    p.add_argument("--fit-only",action="store_true",help="Render final fit costs before, or without, a completed seal")
    a=p.parse_args()
    stages=("fit",) if a.fit_only else ("fit","seal")
    dest=[x for x in (a.costs,a.mechanisms,a.numeric) if x is not None]
    require(len(set(x.resolve() for x in dest))==len(dest) and not any(x.exists() for x in dest),
            "All output destinations must be distinct unused files")
    require((not a.fit_only and a.mechanisms) or (a.fit_only and not a.mechanisms and not a.numeric),
            "Use --mechanisms with closed seal; for a fit-only report, supply only --costs")
    costs=cost_report(a.archive,stages)
    if not a.fit_only:
        summary, cells, partial, count, aliases=measurements(a.archive)
        mechanisms,numeric=mechanism_report(summary,cells,partial,count,aliases)
        if (a.archive/"fit"/"selection.json").is_file() and (a.archive/"fit"/"development.jsonl.gz").is_file():
            devtext,devdata=development_mechanisms(a.archive)
            mechanisms+="\n"+devtext+"\n"
            numeric["development_selected_readout"]=devdata
        if a.numeric:
            save(a.numeric,json.dumps(numeric,indent=2,sort_keys=True,allow_nan=False)+"\n")
        save(a.mechanisms,mechanisms)
    save(a.costs,costs)


if __name__=="__main__":
    main()
