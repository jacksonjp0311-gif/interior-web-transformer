"""Fit only confidence gates. Fixed monitoring and held-out development selection."""
import gzip
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from reader24 import ARMS, TRAINED, Reader, Reader22, V22, state_digest
from fit21 import (MONITOR, VALIDATION, SEEDS, TASKS, check_books, emit, group_batch,
                   hashfile, native_scores, scenario, write_json)
from fit22 import weakest_hinge
import qualification21 as score

STEPS = 112
LR = .03
WEIGHTS = dict(ce=1., joint=1., donor=.4, language=.5)


def batch_inputs(book, seed, step):
    n, delay, noise = TASKS[(step-1) % len(TASKS)]
    groups = group_batch(book["groups"], seed, step)
    lanes = [(g, a) for g in groups for a in (0, 1)]
    histories = [score.history(g, a, n, delay, noise) for g, a in lanes]
    cases = [(g, a, q) for g, a in lanes for q in range(n)]
    queries = [g["questions"][q] for g, _, q in cases]
    targets, foils = zip(*(score.truth(g, a, q) for g, a, q in cases), strict=True)
    donor = [(i // n ^ 1) * n + i % n for i in range(len(cases))]
    if any(queries[i] != queries[j] or targets[i] != foils[j] for i, j in enumerate(donor)):
        raise ValueError("Donor and recipient are not reciprocal")
    language_items = [(2*step + i + seed) % len(book["language"]) for i in range(len(groups))]
    prompt = [book["language"][i]["ids"] for i in language_items]
    return dict(facts=n, delay=delay, interference=noise, histories=histories, cases=cases, queries=queries,
                target=torch.tensor(targets), foil=torch.tensor(foils), donor=torch.tensor(donor),
                language_items=language_items, prompts=[s[:-1] for s in prompt],
                language_target=torch.tensor([s[-1] for s in prompt]))


def residuals(model, cache, batch):
    state = model.initial(len(batch["histories"]))
    for current in zip(*batch["histories"], strict=True):
        f = cache(list(current), storage=True)
        state = model.write(state, f.key, f.value, f.context)
    query = cache(batch["queries"])
    language = cache(batch["prompts"])
    expanded = state.repeat_interleave(batch["facts"], dim=0)
    recall = model.query(expanded, query.key, query.context)
    preservation = model.query(state[::2], language.key, language.context)
    with torch.no_grad():
        z = model.query(model.initial(len(query.key)), query.key, query.context)
        if not torch.equal(z, query.context):
            raise ValueError("Nonzero intervention on an empty bank")
    return torch.cat((recall, preservation)), language.context


def objective(b, logits, reset_logp):
    n = len(b["cases"])
    idx = torch.arange(n)
    y, foil, donors = b["target"], b["foil"], b["donor"]
    own, lang = logits[:n], logits[n:]
    margin, rival, ranks = native_scores(own, y)
    own_logp = own.log_softmax(-1)
    own_pair = own[idx, y] - own[idx, foil]
    # The opposite assignment has its own updated state, identical query and live gradients.
    donor_pair = own[donors, y] - own[donors, foil]
    lang_logp = lang.log_softmax(-1)
    items = b["language_target"]
    li = torch.arange(len(items))
    kl = F.kl_div(lang_logp, reset_logp, log_target=True, reduction="none").sum(1)
    excess = F.relu(reset_logp[li, items] - lang_logp[li, items])
    terms = {"ce": -own_logp[idx, y].mean(), "joint": weakest_hinge(margin, b["facts"]),
             "donor": F.relu(1 - own_pair + donor_pair).mean(), "language": (kl + excess).mean()}
    loss = sum(WEIGHTS[k] * v for k, v in terms.items())
    with torch.no_grad():
        factual = [{"group": g["group"], "assignment": a, "query": q, "target": int(y[i]),
                    "foil": int(foil[i]), "donor_index": int(donors[i]),
                    "target_logit": float(own[i, y[i]]), "foil_logit": float(own[i, foil[i]]),
                    "rival": int(rival[i]), "rival_logit": float(own[i, rival[i]]),
                    "rank": int(ranks[i]), "winner": int(own[i].argmax()),
                    "log_partition": float(own[i].logsumexp(0)), "native_ce": float(-own_logp[i,y[i]])}
                   for i,(g,a,q) in enumerate(b["cases"])]
        ordinary = [{"item": item, "target": int(items[i]), "kl": float(kl[i]),
                     "base_logp": float(reset_logp[i,items[i]]), "logp": float(lang_logp[i,items[i]])}
                    for i,item in enumerate(b["language_items"])]
    return loss, {k: float(t.detach()) for k, t in terms.items()}, factual, ordinary


def train_pair(runtime, models, optimizers, cache, book, seed, step):
    start = time.monotonic()
    b = batch_inputs(book, seed, step)
    names = [f"{arm}.{seed}" for arm in TRAINED]
    inputs = []
    for name in names:
        model = models[name]
        model.train()
        optimizers[name].zero_grad(set_to_none=True)
        z, empty = residuals(model, cache.for_arm(model.arm), b)
        inputs.append(z)
        if len(inputs) == 1:
            baseline = empty
        elif not torch.equal(baseline, empty):
            raise ValueError("Different language prompts between encoders")
    with torch.no_grad():
        reset_logp = runtime.head(baseline).float().log_softmax(-1)
    outputs = runtime.head(torch.cat(inputs)).float().chunk(len(names))
    records, losses = [], []
    for name, logits in zip(names, outputs, strict=True):
        loss, terms, factual, ordinary = objective(b, logits, reset_logp)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite native gate objective")
        losses.append(loss)
        records.append(dict(model=name, before=models[name].gate.detach().tolist(), loss=float(loss.detach()),
                            terms=terms, observations=factual, language=ordinary))
    torch.stack(losses).sum().backward()
    for name, rec in zip(names, records, strict=True):
        parameter = models[name].gate
        rec["gradient"] = parameter.grad.tolist()
        torch.nn.utils.clip_grad_norm_([parameter], 1., error_if_nonfinite=True)
        rec["clipped"] = parameter.grad.tolist()
        optimizers[name].step()
        rec["after"] = parameter.detach().tolist()
        if not torch.isfinite(parameter).all():
            raise FloatingPointError("Nonfinite confidence parameter")
    return dict(step=step, seed=seed, facts=b["facts"], delay=b["delay"], interference=b["interference"],
                models=records, seconds=time.monotonic()-start)


def assess(runtime, models, book, cache, dump, tag, scope, deadline, *, language=False):
    cells = {scenario(*c): {} for c in scope}
    ordinary = {}
    for arm in ARMS:
        subset = {k:m for k,m in models.items() if m.arm == arm}
        view = cache.for_arm(arm)
        for n,d,i in scope:
            cells[scenario(n,d,i)].update(score.evaluate(runtime, subset, book, dump, facts=n, delay=d,
                                          interference=i, cache=view, deadline=deadline, tag=tag))
        if language:
            ordinary.update(score.language(runtime, subset, book, dump, cache=view, deadline=deadline, tag=tag))
    return cells, ordinary


def select(cells, language):
    """Keep simpler near-ties within one joint assignment and one mean accuracy band."""
    summaries = []
    for arm in ARMS:
        accuracy, nll, joint = [], [], []
        language_pass = all(language[f"{arm}.{s}"]["pass"] for s in SEEDS)
        performance = True
        for seed in SEEDS:
            name = f"{arm}.{seed}"
            for n,d,i in VALIDATION:
                cell = cells[scenario(n,d,i)][name]
                hit = cell["own_full"]["mean"]
                accuracy.append(hit)
                nll.append(cell["own_nll"]["mean"])
                performance &= hit >= (.65 if d else .8)
                performance &= all(cell["gains"][b+"_full"]["ci95"][0] > 0 for b in ("swapped", "zero"))
                if n == 2:
                    joint.append(cell["joint"]["mean"])
                    performance &= joint[-1] >= .8 and cell["D"]["ci95"][0] > 0
                if d:
                    base = cells[scenario(n,0,"immediate")][name]
                    if base["groups"] != cell["groups"]:
                        raise ValueError("Unmatched delayed development groups")
                    gain = [x-.8*y for x,y in zip(cell["group_full"], base["group_full"], strict=True)]
                    performance &= score.paired(gain)["ci95"][0] >= -1e-12
        summaries.append(dict(arm=arm, language_pass=language_pass, dev_performance_pass=bool(performance),
                              minimum_joint=min(joint), minimum_cell_accuracy=min(accuracy),
                              mean_cell_accuracy=sum(accuracy)/len(accuracy), mean_cell_nll=sum(nll)/len(nll)))
    contenders = summaries
    for key, band in (("language_pass",0), ("dev_performance_pass",0),
                      ("minimum_joint",1/32), ("mean_cell_accuracy",1/48)):
        limit = max(r[key] for r in contenders)-band
        contenders = [r for r in contenders if r[key] >= limit-1e-12]
    for item in summaries:
        item["competitive"] = item in contenders
    return contenders[0], summaries


def fit(runtime, train, dev, old_checkpoints, dest, deadline, train_cache, dev_cache):
    check_books(train, dev)
    if len(train["groups"]) != 64 or len(dev["groups"]) != 32:
        raise ValueError("Expected 64 training, 16 monitoring, 16 selection groups")
    pins = json.loads((V22/"results/freeze.json").read_bytes())["checkpoints"]
    dest = Path(dest)
    start = time.monotonic()
    models, optimizers, digests = {}, {}, {}
    for s in SEEDS:
        if hashfile(old_checkpoints[s]) != pins[str(s)]["sha256"]:
            raise ValueError("Unregistered v2.2 checkpoint")
        old = Reader22.load(old_checkpoints[s])
        if old.seed != s or old.bytes_per_stream != 523280:
            raise ValueError("Incorrect historical checkpoint or stream allocation")
        digests[str(s)] = state_digest(old)
        for arm in ARMS:
            name = f"{arm}.{s}"
            models[name] = Reader(old, arm)
            if arm in TRAINED:
                optimizers[name] = torch.optim.AdamW([models[name].gate], lr=LR, weight_decay=0.)
    monitor = {**dev,"groups":dev["groups"][:16]}
    selection = {**dev,"groups":dev["groups"][16:]}
    write_json(dest/"optimizer_protocol.json", dict(weights=WEIGHTS, steps=STEPS, learning_rate=LR,
               source_digests=digests, parameters={name:m.parameter_counts() for name,m in models.items()},
               monitor_groups=[g["group"] for g in monitor["groups"]],
               selection_groups=[g["group"] for g in selection["groups"]]))
    status = dict(status="BLOCKED", ready_for_seal=False, checkpoints={}, all_checkpoints={},
                  common_step=0, source_checkpoints=pins)
    with gzip.open(dest/"training.jsonl.gz","xt",encoding="utf8",newline="\n",compresslevel=1) as log, \
         gzip.open(dest/"development.jsonl.gz","xt",encoding="utf8",newline="\n",compresslevel=1) as eval_log, \
         (dest/"milestones.jsonl").open("x",encoding="utf8",newline="\n") as milestones:
        def dump(row):
            if row["type"] == "trial" and not row["zero_matches_disabled_residual"]:
                raise ValueError("Empty state changed the native query")
            emit(eval_log, row)

        try:
            for step in range(STEPS+1):
                if step:
                    for s in SEEDS:
                        score.check_time(deadline)
                        emit(log, train_pair(runtime, models, optimizers, train_cache, train, s, step))
                    status["common_step"] = step
                    log.flush()
                if step in (0, STEPS):
                    metrics,_ = assess(runtime, models, monitor, dev_cache, dump, f"monitor-step{step}", MONITOR, deadline)
                    emit(milestones, dict(step=step, monitor=metrics, seconds=time.monotonic()-start))
                    milestones.flush()
                    eval_log.flush()
            cells, ordinary = assess(runtime, models, selection, dev_cache, dump, f"selection-step{STEPS}",
                                     VALIDATION, deadline, language=True)
            best, summaries = select(cells, ordinary)
            write_json(dest/"validation.json", dict(models=cells, language=ordinary, summaries=summaries, selected=best))
            for name, model in models.items():
                if state_digest(model.source) != digests[str(model.seed)]:
                    raise ValueError("Historical tensors changed during optimization")
                path = dest/f"{name}.pt"
                model.save(path)
                rec = dict(file=path.name, sha256=hashfile(path))
                status["all_checkpoints"][name] = rec
                if model.arm == best["arm"]:
                    status["checkpoints"][str(model.seed)] = rec
            status.update(status="SELECTED", ready_for_seal=True, selected_arm=best["arm"],
                          development_gates_met=best["language_pass"] and best["dev_performance_pass"])
        except TimeoutError as exc:
            status["reason"] = str(exc)
    status["seconds"] = time.monotonic() - start
    write_json(dest/"selection.json", status)
    return status
