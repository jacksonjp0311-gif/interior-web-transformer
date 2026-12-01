"""One-shot closed-loop two-fact qualification through the actual native model."""
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch

import adapter
import retention as rt


WRITES = ("ordinary", "gated", "frozen_before_second", "frozen_after_both")
READS = ("original", "selected")


def compact(vector, row, twin, fact):
    """Keep exact native winners and natural-log partition for the recipient's labels."""
    ids = row["candidates"][fact]
    scores = vector[ids]
    target = row["cues"][fact]
    return dict(scores=scores.tolist(), c=ids[int(scores.argmax())], v=int(vector.argmax()),
                logsumexp=float(torch.logsumexp(vector.float(), 0)), true_logit=float(vector[target]),
                donor_logit=float(vector[twin["cues"][fact]]), other_logit=float(vector[row["cues"][1-fact]]))


def meta(row, fact, delay, condition):
    return dict(replicate=row["replicate"], trial_id=row["trial_id"], donor_trial_id=row["donor_trial_id"],
                context_id=row["context_id"], lane=row["lane"], fact=fact, query=row["queries"][fact],
                cue=row["cues"][fact], other_cue=row["cues"][1-fact], candidates=row["candidates"][fact],
                delay=delay, condition=condition)


def predictors(selected):
    return [None] if selected is None else [None, selected]


def native_outputs(web, selected, banks, ids):
    """Split oversized packs; each lane has its own bank and fresh ordinary state."""
    models = predictors(selected)
    limit = 96 // len(models)
    parts = [[] for _ in models]
    for begin in range(0, len(banks), limit):
        end = min(len(banks), begin + limit)
        outputs = adapter.native_ensemble(web, models, banks[begin:end], ids[begin:end])
        for store, scores in zip(parts, outputs, strict=True):
            store.append(scores)
    result = [torch.cat(x) for x in parts]
    return dict(original=result[0], selected=result[-1])


def native_constants(web, selected, rows):
    unique = sorted({tuple(q) for r in rows for q in r["queries"]})
    where = {q:i for i,q in enumerate(unique)}
    tok = torch.tensor(unique, dtype=torch.long)
    n = len(tok)
    seed = web.initial_packets.expand(n, -1, -1)
    combined = native_outputs(web, selected, torch.cat([torch.zeros_like(seed), seed]), tok.repeat(2, 1))
    constants = {}
    for name, vectors in combined.items():
        for f in (0, 1):
            for i, r in enumerate(rows):
                j = where[tuple(r["queries"][f])]
                constants[name, f, i] = {a:compact(vectors[j + off], r, rows[i ^ 1], f)
                                         for a, off in (("zero", 0), ("reset", n))}
    return constants


def bank_scores(web, selected, banks, rows, constants):
    n = len(rows)
    ids = torch.tensor([r["queries"][f] for f in (0,1) for r in rows], dtype=torch.long)
    all_scores = native_outputs(web, selected, banks.repeat(2, 1, 1), ids)
    arms = {}
    for name, raw in all_scores.items():
        for f in (0, 1):
            vectors = raw[f*n:(f+1)*n]
            for i, r in enumerate(rows):
                twin = rows[i^1]
                arms[name, f, i] = dict(own=compact(vectors[i], r, twin, f),
                                        swapped=compact(vectors[i ^ 1], r, twin, f), **constants[name,f,i])
    return arms


def plain_last(base, tokens, batch_size=4):
    rt.require(tokens and batch_size > 0, "Invalid intact/reset head request")
    result = []
    with rt.last_position_head(base):
        for start in range(0,len(tokens),batch_size):
            inputs = torch.tensor(tokens[start:start+batch_size], dtype=torch.long)
            scores = base(input_ids=inputs, use_cache=False).logits
            rt.require(scores.ndim==3 and scores.size(1)==1 and torch.isfinite(scores).all(),
                       "Unexpected final-position-only head output")
            result.append(scores[:,0].clone())
    return torch.cat(result)


def intact_prompt(row, fact, delay, condition):
    context = row["histories"][0] + row["histories"][1]
    for i in range(delay):
        chunk = row["competing"][str(delay)] if condition == "competing" and i == delay-1 else row["unrelated"][i]
        context += chunk
    return context + row["queries"][fact]


def untouched_controls(base, rows, resets, delay, condition):
    groups = {}
    for r in rows:
        groups.setdefault(r["replicate"], r["context_id"])
    jobs = [(i, f) for f in (0,1) for i,r in enumerate(rows)
            if delay==0 or r["context_id"]==groups[r["replicate"]]]
    prompts = [intact_prompt(rows[i], f, delay, condition) for i,f in jobs]
    # Plain reset always covers every row. Delayed intact histories cover
    # exactly one matched context/replicate for each delay and condition.
    vectors = plain_last(base, prompts)
    observed = {(i,f):compact(x, rows[i], rows[i^1], f) for (i,f),x in zip(jobs,vectors,strict=True)}
    return [dict(**meta(r,f,delay,condition), untouched_reset=resets[i,f],
                 intact=observed.get((i,f))) for f in (0,1) for i,r in enumerate(rows)]


def reset_baseline(base, rows):
    keys = sorted({tuple(q) for r in rows for q in r["queries"]})
    vectors = dict(zip(keys,plain_last(base,keys),strict=True))
    return {(i,f):compact(vectors[tuple(r["queries"][f])],r,rows[i^1],f)
            for i,r in enumerate(rows) for f in (0,1)}


def closure_fixture_real(base, rows):
    ids = torch.tensor([intact_prompt(rows[0],0,0,"immediate")], dtype=torch.long)
    ordinary = base(input_ids=ids, use_cache=False).logits[0,-1].clone()
    optimized = plain_last(base,ids.tolist())[0]
    peak = float((ordinary-optimized).abs().max())
    rt.require(peak<=1e-3, "Final-only output differs from the unmodified full sequence")
    return dict(max_logit_abs_difference=peak, tolerance=1e-3, exact_winner=bool(ordinary.argmax()==optimized.argmax()))


def write_cell(sink, rows, banks, constants, frozen_scores, web, selected, delay, condition):
    total = 0
    for name in WRITES:
        if name == "frozen_after_both" and delay==0:
            scores = frozen_scores["frozen_after_both"]
        elif name.startswith("frozen_") and name in frozen_scores:
            scores = frozen_scores[name]
        else:
            scores = bank_scores(web, selected, banks[name], rows, constants)
            if name == "ordinary" and delay==0:
                frozen_scores["frozen_after_both"] = scores
            if name == "frozen_before_second":
                frozen_scores[name] = scores
        rt.write_rows(sink, [dict(**meta(r,f,delay,condition), write=name, read=read, arms=scores[read,f,i])
                             for f in (0,1) for i,r in enumerate(rows) for read in READS])
        total += len(rows)*4
    return total


def real_update(web, ids, banks, traces, mask, fork=False):
    """A single 2N-lane call runs both authentic policy trajectories from their respective carries."""
    packed = torch.cat([banks["ordinary"],banks["gated"]])
    ids = torch.tensor(ids, dtype=torch.long).repeat(2,1)
    new, observed = rt.capture_chunk(web, ids, packed, mask)
    n = len(packed)//2
    next_bank, next_trace = {}, {}
    for j,name in enumerate(("ordinary","gated")):
        part = slice(j*n,(j+1)*n)
        next_bank[name] = new[part]
        trace = traces[name].fork() if fork else traces[name]
        algebra = trace.push(banks[name], (d[part] for d in observed), name)
        rt.require(torch.allclose(algebra,new[part],atol=rt.ATOL,rtol=1e-6), "Closed-loop policy differs from replay")
        next_trace[name] = trace
    for name in ("frozen_before_second","frozen_after_both"):
        next_bank[name] = banks[name]
        # No proposal is necessary or used in a frozen-state delay.
        trace = traces[name].fork() if fork else traces[name]
        trace.count += 5
        next_trace[name] = trace
    return next_bank, next_trace


def language_record(logits, target):
    row = logits.reshape(-1)
    lse = float(torch.logsumexp(row.float(),0))
    return dict(v=int(row.argmax()), target_logit=float(row[target]), logsumexp=lse, nll=lse-float(row[target]))


def language(base, web, selected, rows, sink):
    count = 0
    groups = defaultdict(list)
    for row in rows:
        split = row["split"]
        rt.require(0 < split < len(row["tokens"])-1, "Invalid language split")
        groups[split, len(row["tokens"])].append(row)
    for (split, _), group in groups.items():
        tokens = torch.tensor([row["tokens"] for row in group], dtype=torch.long)
        seed = web.initial_packets.expand(len(group), -1, -1)
        with rt.last_position_head(base):
            prior = web.packet_state
            metrics = getattr(web, "last_metrics", None)
            try:
                web.packet_state = seed
                web(tokens[:,:split])
                stored = web.packet_state.detach().clone()
            finally:
                web.packet_state = prior
                if metrics is not None:
                    web.last_metrics = metrics
        untouched = {}
        for form in ("intact","reset","carried"):
            ids = tokens[:,:-1] if form=="intact" else tokens[:,split:-1]
            if form != "carried":
                untouched[form] = plain_last(base,ids.tolist())
            plain = untouched["reset" if form == "carried" else form]
            with rt.last_position_head(base):
                observed = native_outputs(web,selected,stored if form=="carried" else seed, ids)
            for i,r in enumerate(group):
                target = r["tokens"][-1]
                rt.write_rows(sink,[dict(trial_id=r["trial_id"], replicate=r["replicate"], form=form, target=target,
                                         scored_tokens=ids.size(1), arms=dict(untouched=language_record(plain[i],target),
                                         **{name:language_record(x[i],target) for name,x in observed.items()}))])
                count += 1
    return count


@torch.inference_mode()
def run(base, web, selected, rows, language_rows, outdir):
    rt.validate_pairs(rows)
    dest = Path(outdir)
    tick = perf_counter()
    n = len(rows)
    rt.require(n<=24, "Qualification pack exceeds 24 acquisition lanes")
    selected_name = "original" if selected is None else selected.name
    receipt = dict(selected=selected_name, trials=n, cells=0, native_rows=0, control_rows=0, geometry_rows=0,
                   acquisition_model="original", final_position_check=closure_fixture_real(base,rows),
                   selected_aliases_original=selected is None, query_context="fresh_singleton_no_cache",
                   frozen_before_second_anchor="after_first_fact",frozen_after_both_anchor="ordinary_d0",
                   recurrence_atol=rt.ATOL)
    with (dest/"language_predictions.jsonl").open("x",encoding="utf-8") as lang:
        receipt["language_rows"] = language(base,web,selected,language_rows,lang)
    constants = native_constants(web,selected,rows)
    resets = reset_baseline(base,rows)
    mask = torch.arange(2*n)>=n
    first, _ = rt.capture_chunk(web,torch.tensor([r["histories"][0] for r in rows]),web.initial_packets.expand(n,-1,-1))
    second = torch.tensor([r["histories"][1] for r in rows],dtype=torch.long).repeat(2,1)
    both, _ = rt.capture_chunk(web,second,first.repeat(2,1,1),mask)
    banks = dict(ordinary=both[:n],gated=both[n:],frozen_after_both=both[:n],frozen_before_second=first)
    traces = {k:rt.TwinTrace(v) for k,v in banks.items()}
    anchor = {}
    with (dest/"qualification_predictions.jsonl").open("x",encoding="utf-8") as predictions, \
         (dest/"context_controls.jsonl").open("x",encoding="utf-8") as controls, \
         (dest/"qualification_geometry.jsonl").open("x",encoding="utf-8") as geometry:
        def observe(delay,kind,states,track):
            receipt["native_rows"] += write_cell(predictions,rows,states,constants,anchor,web,selected,delay,kind)
            for name in WRITES:
                datum = rt.geometry_rows(rows,states[name],track[name],delay,kind,name)
                rt.write_rows(geometry,datum)
                receipt["geometry_rows"] += len(datum)
            ordinary = untouched_controls(base,rows,resets,delay,kind)
            rt.write_rows(controls,ordinary)
            receipt["control_rows"] += len(ordinary)
            receipt["cells"] += 1
            print(json.dumps(dict(stage="closed_loop_cell", delay=delay,condition=kind,
                                  seconds=round(perf_counter()-tick, 3))), flush=True)
        observe(0,"immediate",banks,traces)
        for step in range(1,33):
            if step in rt.DELAYS:
                competing, fork = real_update(web,[r["competing"][str(step)] for r in rows], banks,traces,mask,fork=True)
                observe(step,"competing",competing,fork)
                del competing, fork
            banks,traces = real_update(web,[r["unrelated"][step-1] for r in rows], banks,traces,mask)
            if step in rt.DELAYS:
                observe(step,"unrelated",banks,traces)
    receipt["seconds"] = perf_counter()-tick
    rt.receipt_file(dest,"qualification_execution.json",receipt)
    return receipt
