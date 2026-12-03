"""Greedy conditional extension and uncached native request timings."""
import json
import time

import torch
import paths24
from deploy20 import _run_one
from qualification21 import SEEDS, check_time, paired, save
from reader24 import ARMS
from store24 import Stream
from memory20 import features


@torch.no_grad()
def extension(rt, models, selected, books, dest, geometry, deadline):
    # Two assignments per group, each with correct, actual reciprocal and fresh banks.
    results = {}
    with (dest/"extended_predictions.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for task in ("position","two_token"):
            for split,book in books.items():
                for seed in SEEDS:
                    model = models[f"{selected}.{seed}"]
                    cases, states = [], []
                    for g in book["groups"][:8]:
                        check_time(deadline)
                        spec = g["extension"][task]
                        pair = [Stream(rt,model,geometry) for _ in (0,1)]
                        for a,stream in enumerate(pair):
                            stream.store(spec["facts"][str(a)])
                        for a in (0,1):
                            for bank,state in (("correct",pair[a].state),("swapped",pair[1-a].state),
                                               ("zero",model.initial(1))):
                                states.append(state)
                                cases.append((g["group"],a,bank,spec,[]))
                    state = torch.cat(states)
                    for _ in range(2 if task=="two_token" else 1):
                        check_time(deadline)
                        prompts = [tuple(spec["query"]+gen) for _,_,_,spec,gen in cases]
                        unique = list(dict.fromkeys(prompts))
                        f = features(rt,unique)
                        index = [unique.index(seq) for seq in prompts]
                        z = model.query(state,f.key[index],f.context[index])
                        for case,token in zip(cases,rt.head(z).argmax(1).tolist(),strict=True):
                            case[-1].append(token)
                    for gid,a,bank,spec,gen in cases:
                        expected = spec["targets"][a]
                        hit = gen==expected
                        row = dict(split=split,seed=seed,group=gid,assignment=a,task=task,bank=bank,
                                   generated=gen,target=expected,exact=hit)
                        out.write(json.dumps(row)+"\n")
                        key = f"{split}/{seed}/{task}"
                        results.setdefault(key,{}).setdefault(bank,[]).append(int(hit))
                    out.flush()
    hits, contrasts = {}, {}
    passed = True
    for key, arms in results.items():
        for name,values in arms.items():
            hits[key+"/"+name] = sum(values)
        passed &= sum(arms["correct"]) >= .80*len(arms["correct"])
        contrasts[key] = {}
        for name in ("swapped","zero"):
            delta = [a-b for a,b in zip(arms["correct"],arms[name],strict=True)]
            ci = paired([(x+y)/2 for x,y in zip(delta[::2],delta[1::2],strict=True)])
            contrasts[key][name] = ci
            passed &= ci["ci95"][0] > 0
    return dict(status="complete", trials=sum(len(v) for arms in results.values() for v in arms.values()),
                hits=hits, contrasts=contrasts, qualified=bool(passed))


@torch.no_grad()
def live(rt, models, books, geometry, deadline):
    methods = (*ARMS,"intact","replay")
    rows = []
    for split,book in books.items():
        g = book["groups"][0]
        for n in (1,2):
            order = [q for q in g["order"] if q<n]
            chunks = [g["facts"]["0"][k] for k in order]
            q = order[0]
            query = g["questions"][q]
            for label in methods if n==1 else reversed(methods):
                check_time(deadline)
                if label in ARMS:
                    model = models[f"{label}.201"]
                    start = time.perf_counter()
                    stream = Stream(rt,model,geometry)
                    for chunk in chunks:
                        stream.store(chunk)
                    ready = time.perf_counter()
                    z = stream.recall(query)
                    end = time.perf_counter()
                    timing = dict(store_seconds=ready-start, recall_seconds=end-ready, total_seconds=end-start,
                                  retained_payload_bytes=stream.state.numel()*stream.state.element_size())
                else:
                    z,timing = _run_one(rt,models["A.201"],label,chunks,query,523280)
                rows.append(dict(split=split,seed=201,group=0,assignment=0,facts=n,query=q,method=label,
                                 winner=int(z.argmax()), target=g["values"][q], **timing))
    return dict(status="complete",rows=rows)


def secondary(rt, books, models, selected, dest, summary, geometry, deadline):
    extra = dict(status="blocked", trials=0, primary_status=summary["status"])
    if summary["status"] == "FULL":
        try:
            extra = extension(rt,models,selected,books,dest,geometry,deadline)
        except TimeoutError:
            extra = dict(status="time_limit")
    save(dest/"extension.json",extra)
    try:
        timing = live(rt,models,books,geometry,deadline)
    except TimeoutError:
        timing = dict(status="time_limit")
    save(dest/"live_costs.json",timing)
