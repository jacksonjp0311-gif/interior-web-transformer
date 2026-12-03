"""Render guarded resources and distinguish persistent from active costs."""
from pathlib import Path
import json
import sys


def report(r):
    read = lambda f:json.loads((r/f).read_bytes())
    stages = {s:read(s+"/resource.json") for s in ("fit","seal")}
    assert all(x["status"]=="complete" for x in stages.values())
    wall = sum(x["wall_seconds"] for x in stages.values())
    mem = max(x["peak_bytes"] for x in stages.values())/2**30
    cpu = sum(x["cpu_seconds"] for x in stages.values())
    env = read("seal/environment.json")
    text = ["# Resource accounting","",
        f"The single guarded CPU campaign used **{wall:,.1f} wall seconds** ({wall/60:.2f} minutes) and {cpu:,.1f} CPU seconds. Peak sampled resident memory was {mem:.3f} GiB. The budget was eight logical CPUs, 25,200 total seconds, 48 GiB of working memory and 1 GiB of campaign files. [Development](results/fit/resource.json) · [Qualification](results/seal/resource.json)","",
        "| Stage | Wall s | Ceiling s | CPU s | Peak GiB | Cumulative output bytes |",
        "|---|---:|---:|---:|---:|---:|"]
    for stage,x in stages.items():
        text.append(f"| {stage} | {x['wall_seconds']:.3f} | {x['limits']['wall_seconds']} | {x['cpu_seconds']:.3f} | {x['peak_bytes']/2**30:.3f} | {x['campaign_bytes_before_receipt']:,} |")
    text += ["","Counts cover the guarded runs through the last sample before each closing receipt. Brief peaks may fall between samples. Offline evidence replay, tokenization, publication and regression tests are separate.","",
             "## What crosses a reset","",
             "Both ordinal designs carry 515,964 bytes. The 2,048 value rows cost 507,904 bytes, the signed end row 248 bytes, and the packed inverse 7,812 bytes. The query-local uint8 cursor and terminal bit share **one additional transient byte**. No cursor persists across queries. The old v2.4 bank carries 523,280 bytes. In repeated-query measurements its four-step horizon is the evaluation loop. The prefix and output buffers used for free generation are temporary. Neither system stores token history between chunks.","",
             "The selected role model has 1,024 fitted scalars, plus fixed folding parameters, 28,672 bytes shared across streams. Ordinal projections, masks and triangle indices occupy a further 2,571,016 shared bytes per core. Both exclude the original model, reader and native head. A packed state is expanded transiently during computation. [Mathematics](MATH.md) · [Selector](SELECTOR.md)","",
             "## Uncached requests","",
             "One group per panel, seed 201, two stores followed by three queries in order 0, 1, 0. Resident weights. The equality checks compare the first and last answer and the complete bank across the three queries. Timing includes the bank comparison snapshot before the reads. This sample cannot identify a population latency advantage.","",
             "| Panel | Two STOREs s | Three READs s | Same repeated answer |",
             "|---|---:|---:|---|"]
    resource = read("seal/resources.json")
    for split in ("A","B"):
        row = resource[split]["uncached"]
        text.append(f"| {split} | {row['store_seconds']:.3f} | {row['three_query_seconds']:.3f} | {row['cursor_reset']} |")
    sizes = [json.loads(x)["history_bytes"] for x in (r/"seal/references.jsonl").read_text().splitlines()]
    text += ["",f"The intact matched histories occupy {min(sizes):,}–{max(sizes):,} bytes as uint32 IDs. Replay reserved 515,964 bytes including an eight-byte header. All histories fit. The two reference controls shared identical frozen forwards after checking token equality. The combined reference passes took {sum(resource[s]['references']['seconds'] for s in ('A','B')):.1f} s. No independent replay speedup or compression is measured.","",
             "## Batching and environment","",
             f"{env['platform']} {env['architecture']}, Python {env['python']}, PyTorch {env['torch']}, NumPy {env['numpy']}, deterministic algorithms with {env['torch_threads']} Torch threads. [Environment](results/seal/environment.json) · [Runtime](results/seal/runtime_resource.json)","",
             "| Stage | Frozen path | Calls | Lanes | Input positions or head rows | Seconds |",
             "|---|---|---:|---:|---:|---:|"]
    for stage in stages:
        for path,v in read(stage+"/runtime_resource.json")["paths"].items():
            text.append(f"| {stage} | {path} | {v['calls']:,} | {v['lanes']:,} | {v['token_positions']:,} | {v['seconds']:.3f} |")
    text += ["","The experiment reuses the frozen representation only for identical current chunks and identical actually generated prefixes within the same split. It computes each stored direction from the incoming fact. Because arms share some forwards, elapsed worker time per arm depends on evaluation order and is unsuitable as a deployment benchmark. The separate uncached requests bypass these tables. [Timing receipts](results/seal/resources.json)"]
    return "\n".join(text)+"\n"


if __name__=="__main__":
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as out:
        out.write(report(Path(sys.argv[1])))
