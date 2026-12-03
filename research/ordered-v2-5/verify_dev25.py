"""Development selection replay from recorded greedy emissions. No model imports."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import re

from audit_selector25 import recount as recount_roles
from verify25 import estimates, lines, number, require, sha, token, validate_steps


SEEDS = (201,202)
CANDIDATES = ("shared","partitioned")
LIVE = CANDIDATES + ("v24",)
ARMS = LIVE + tuple(mode+"_"+a for mode in ("fixed","oracle") for a in CANDIDATES)
CONDITIONS = tuple(itertools.product((1,2),(0,32)))


def read(path):
    return json.loads(path.read_bytes())


def development(panels):
    path = panels/"dev.json"
    require(sha(path)==read(panels/"sha256.json")["dev.json"],"Incorrect dev hash")
    book = read(path)
    groups = book["groups"]
    require(book["split"]=="dev" and len(groups)==16 and len(book["language"])==32,
            "Unexpected development panel")
    require(Counter(g["length"] for g in groups)=={1:4,2:4,3:4,4:4},"Wrong dev lengths")
    for i,g in enumerate(groups):
        require(g["group"]==i and len(g["variants"])==8 and len(g["values"])==2 and
                g["values"][0]!=g["values"][1] and
                all(len(y)==g["length"] and all(map(token,y)) for y in g["values"]),
                "Invalid development twin")
        v = g["variants"][i%8]
        for q,a in itertools.product(range(2),repeat=2):
            fact, prompt = v["facts"][str(a)][q],v["questions"][q]
            require([fact["ids"][j] for j in fact["value"]]==g["values"][q^a] and
                    all(fact["ids"][fact[field]]==prompt["ids"][prompt[field]]
                        for field in ("key","relation")), "Incorrect source or bank swap")
    return groups


def _arm(row, allowed):
    seed, arm = row["seed"], row["arm"]
    require(row["split"]=="dev" and type(seed) is int and seed in SEEDS and arm in allowed,
            "Unexpected record in development")
    return seed,arm


def native(path, groups):
    unique, cells = {}, defaultdict(dict)
    for r in lines(path):
        seed, arm = _arm(r,ARMS)
        g,v,n,d,a,q = (r[k] for k in ("group","variant","facts","delay","a","q"))
        require(all(type(x) is int for x in (g,v,n,d,a,q)) and 0<=g<len(groups) and v==g%8 and
                (n,d) in CONDITIONS and a in (0,1) and 0<=q<n,"Invalid development cell")
        group = groups[g]
        true = group["values"][q^a]
        require(all(map(token,r["target"])) and true==r["target"],"Incorrect target")
        gen, empty, raw = validate_steps(r)
        prompt = tuple(group["variants"][v]["questions"][q]["ids"])
        require(unique.setdefault(prompt,empty)==empty,"Inconsistent zero-bank output")
        for step in r["steps"]:
            c = step["alignment"]
            require(c is None or (number(c) and abs(c)<=1.00001),"Invalid address alignment")
        cell = cells[seed,arm,n,d]
        require((g,a,q) not in cell,"Repeated development lane")
        cell[g,a,q] = (true, gen, empty, raw)
    require(len(cells)==len(SEEDS)*len(ARMS)*len(CONDITIONS),"Missing development cell")
    for (_,_,n,_),cell in cells.items():
        require(len(cell)==len(groups)*2*n,"Missing reciprocal lane")
    return cells,unique


def ordinary(path):
    data = defaultdict(dict)
    baseline = {}
    for row in lines(path):
        key = _arm(row,LIVE)
        j = row["index"]
        require(type(j) is int and 0<=j<32 and j not in data[key],"Invalid ordinary index")
        b,f,y,d0,d1 = (row[k] for k in ("base","fresh","full","zero","carried"))
        require(all(number(x) for x in (b,f,y,d0,d1)) and min(b,f,y)>=0 and
                b==f and d0==0 and d1==y-b and type(row["routed"]) is bool,
                "Invalid language receipt")
        require(baseline.setdefault(j,b)==b,"Inconsistent ordinary baseline")
        data[key][j]=(d0,d1)
    require(len(data)==len(SEEDS)*len(LIVE) and all(len(x)==32 for x in data.values()),
            "Incomplete language panels")
    return {key:estimates({name:[rows[i][j] for i in range(32)]
                           for j,name in enumerate(("zero","carried"))}) for key,rows in data.items()}


def summarize(cell, n):
    columns = defaultdict(list)
    counts = Counter()
    for i in range(16):
        joint = []
        local = Counter()
        for a in (0,1):
            hits = []
            for q in range(n):
                y, pred, empty, raw = cell[i,a,q]
                other, donor, _, _ = cell[i,1-a,q]
                require(y!=other and len(y)==len(other),"Invalid donor")
                hit = pred==y
                hits.append(hit)
                local.update(exact=int(hit),swapped=int(donor==y),zero=int(empty==y))
                counts.update(questions=1, exact=int(hit), native_tokens=sum(x==z for x,z in zip(y,pred)),
                              raw_tokens=sum(x==z for x,z in zip(y,raw)), target_tokens=len(y),
                              short=int(len(pred)<len(y)), long=int(len(pred)>len(y)))
            joint.append(all(hits))
        counts.update(joint=sum(joint),assignments=2)
        for k in ("exact","swapped","zero"):
            columns[k].append(local[k]/(2*n))
        columns["joint"].append(sum(joint)/2)
        columns["swap_gain"].append((local["exact"]-local["swapped"])/(2*n))
        columns["zero_gain"].append((local["exact"]-local["zero"])/(2*n))
    return dict(counts=dict(counts),clusters=16,estimates=estimates(columns))


def choose(reports, language):
    ranking = {}
    for arm in CANDIDATES:
        preserved = all(language[seed,arm][mode]["ci95"][1]<=.25
                        for seed in SEEDS for mode in ("zero","carried"))
        worst = min(reports[seed,arm,2,32]["estimates"]["joint"]["mean"] for seed in SEEDS)
        byarm = [r["counts"] for k,r in reports.items() if k[1]==arm]
        weighted = sum(c["exact"] for c in byarm)/sum(c["questions"] for c in byarm)
        ranking[arm] = [preserved,worst,weighted,arm=="shared"]
    winner = "partitioned" if ranking["partitioned"]>ranking["shared"] else "shared"
    return winner,ranking


def reset_predictions(path,unique):
    seen = {}
    for r in lines(path):
        key = tuple(r["query"])
        require(r["split"]=="dev" and key not in seen and len(r["steps"])==4 and
                len(r["generated"])==4, "Invalid or duplicate disabled sequence")
        for y,step in zip(r["generated"],r["steps"],strict=True):
            other,delta = step["runner"],step["lead"]
            require(token(y) and y==step["winner"] and token(other) and other!=y and
                    number(delta) and (delta>0 or (delta==0 and y<other)) and
                    step["active"] is False and all(step[k] is None for k in ("stop","confidence","raw")),
                    "Invalid disabled native score")
        seen[key] = r["generated"]
    require(seen==unique,"Disabled predictions do not match zero controls")


def timing(archive, unique):
    resources = read(archive/"resources.json")
    jobs = {f"dev/{s}/{arm}" for s in SEEDS for arm in ARMS}
    require(set(resources)==jobs|{"dev"},"Incomplete timing receipts")
    remaining = []
    seen = set()
    for r in lines(archive/"progress.jsonl"):
        k = r["key"]
        t = r["remaining_seconds"]
        require(k in jobs and k not in seen and r["rows"]==192 and number(t) and
                t>0 and (not remaining or t<=remaining[-1]),"Unexpected progress receipt")
        remaining.append(t)
        seen.add(k)
        info = resources[k]
        old = k.endswith("/v24")
        size = 523280 if old else 4*((2048+1)*62+62*63//2)
        require(info["rows"]==192 and info["state_bytes"]==size and
                info["cursor_bytes"]==int(not old) and info["zero_prefixes"]==4*len(unique)
                and number(info["seconds"]) and info["seconds"]>0,"Invalid development resource receipt")
    require(seen==jobs,"Missing timing checkpoint")
    return len(jobs)


def verify_selection(selection,winner,ranking,language,archive):
    require(selection["decision"]=="freeze_only" and selection["ready_for_seal"] is True and
            selection["selected_arm"]==winner and selection["ranking"]==ranking,
            "Incorrect development nomination")
    for arm in CANDIDATES:
        row = selection["ranking"][arm]
        require(type(row[0]) is bool and type(row[3]) is bool and all(map(number,row[1:3])),
                "Invalid quality ranking")
    require(set(selection["language"])=={f"dev/{s}/{arm}" for s in SEEDS for arm in LIVE},
            "Language receipt coverage")
    for (seed,arm),result in language.items():
        original = selection["language"][f"dev/{seed}/{arm}"]
        for k,stats in result.items():
            require(len(original[k]["ci95"])==2 and
                    all(number(x) and abs(x-y)<1e-10 for x,y in zip(
                        [original[k]["mean"],*original[k]["ci95"]],[stats["mean"],*stats["ci95"]],strict=True)),
                    "Incorrect language interval")
    ck = selection["checkpoints"]
    require(ck==selection["all_checkpoints"] and set(ck)=={"201","202"},
            "Incomplete selector checkpoint references")
    for seed,rec in ck.items():
        require(rec["file"]==f"selector.{seed}.pt" and re.fullmatch("[0-9a-f]{64}",rec["sha256"]),
                "Invalid selector checkpoint")
        path = archive/rec["file"]
        if path.is_file():
            require(sha(path)==rec["sha256"],"Changed private selector")


def audit(archive,panels):
    groups = development(panels)
    raw = archive/"predictions.jsonl.gz"
    cells,unique = native(raw,groups)
    reset_predictions(archive/"disabled.jsonl",unique)
    jobs = timing(archive,unique)
    reports = {k:summarize(cell,k[2]) for k,cell in cells.items()}
    language = ordinary(archive/"language.jsonl")
    winner,ranking = choose(reports,language)
    selection = read(archive/"selection.json")
    verify_selection(selection,winner,ranking,language,archive)
    structural = recount_roles(archive,panels)["structural"]
    require(selection["structural"]==structural,"Incorrect structural result")
    return dict(status="reproduced",selected_arm=winner,ranking=ranking,
                native_rows=sum(map(len,cells.values())), language_rows=32*len(language),
                predictions_sha256=sha(raw),selection_sha256=sha(archive/"selection.json"),
                checkpoint_references=selection["checkpoints"],structural=structural,
                disabled_queries=len(unique),timed_jobs=jobs,
                language={f"{s}/{a}":v for (s,a),v in language.items()},
                cells={"/".join(map(str,k)):r for k,r in reports.items()},
                scope="Per-seed development statistics resample all 16 whole twins. Each group uses "
                      "only variant group modulo eight. A variant comparison would confound group, "
                      "length and syntax. Pointwise 95% paired intervals condition on the fitted "
                      "model and omit selection uncertainty. Recorded winners, rivals, physical "
                      "resets and timings require original native assets for regeneration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","panels","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    result = audit(args.archive,args.panels)
    with args.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("cells","language","scope")}))
