"""Sealed evaluation. All supervision and the symbolic control live on this side."""
import time
import torch

import paths26
from bank26 import Bank, BYTES, solve
from mutable26 import Stream, generate, inject
from ordered25 import features, unpack_role
from panels26 import record
from tasks26 import cases, challenge_cases
from deploy20 import _pack_replay, _unpack_replay


def audit_roles(model, book, plans, scratch):
    seen = {}
    for case in plans:
        pairs = [(bool(x.get("delete")), x) for x in case["history"]]
        for query, x in pairs + [(True, x) for x in case["queries"]]:
            key = query, tuple(x["ids"])
            expected = unpack_role(x)
            if key in seen:
                if seen[key] != expected:
                    raise ValueError("Inconsistent annotation")
                continue
            seen[key] = expected
            got = model.locate(x["ids"], query, scratch)
            yield dict(split=book["split"], seed=model.reader.seed, query=query, ids=x["ids"],
                       expected=expected, predicted=got)


def dictionary_key(ids, loc):
    return (ids[loc[0]], ids[loc[1]]) if loc is not None else None


@torch.no_grad()
def prepare(model, prior, case, scratch):
    """Build independent banks. Frozen v2.5 has no deletion operation."""
    bank, old, symbolic = Bank(), prior.initial(1), {}
    receipts = []
    for x in case["history"]:
        ids, delete = x["ids"], bool(x.get("delete"))
        loc = prior.locate(ids, delete, scratch)
        status = model.update(bank, ids, delete, scratch)
        if loc is not None:
            key = dictionary_key(ids, loc)
            if delete:
                symbolic.pop(key, None)
            else:
                old, _ = prior.commit(old, [ids], [loc])
                symbolic[key] = [ids[j] for j in loc[2]]
        receipts.append([status, bank.n, bank.facts])
    return bank, old[0], symbolic, receipts


def index(book, model, case):
    return dict(split=book["split"], seed=model.reader.seed, group=case["group"],
                task=case["task"], a=case["a"])


def solve_times(bank):
    if not bank.n:
        return []
    times = []
    u, v, q = bank.U, bank.V, bank.U[0]
    for _ in range(21):
        t = time.perf_counter_ns()
        solve(u, v, q)
        times.append(time.perf_counter_ns()-t)
    return times[1:]


def measure(model, prior, book, plans, scratch, tick):
    meta, queries, banks, earlier, transactions = [], [], [], [], []
    start = time.monotonic()
    for case in plans:
        ident = index(book, model, case)
        bank, old, control, writes = prepare(model, prior, case, scratch)
        transaction = dict(**ident, writes=writes, geometry=bank.geometry())
        if case["task"].startswith("load"):
            transaction["solve_ns"] = solve_times(bank)
        transactions.append(transaction)
        for q, prompt in enumerate(case["queries"]):
            ids = prompt["ids"]
            key = dictionary_key(ids, prior.locate(ids, True, scratch))
            meta.append(dict(**ident, q=q, target=case["targets"][q], symbolic=control.get(key)))
            queries.append(ids)
            banks.append(bank)
            earlier.append(old)
    elapsed = dict(build_and_audit=time.monotonic()-start)
    tick("built")
    for name, interface, snapshots in (("active", model, banks), ("frozen", prior, earlier)):
        start = time.monotonic()
        out, steps = generate(model.rt, queries, interface, snapshots, scratch)
        for row, pred, log in zip(meta, out, steps, strict=True):
            row[name], row[name+"_steps"] = pred, log
        elapsed[name] = time.monotonic()-start
        tick(name)
    start = time.monotonic()
    unique = list(dict.fromkeys(map(tuple, queries)))
    empty = Bank()
    out, steps = generate(model.rt, unique, model, [empty]*len(unique), scratch)
    bare, bare_steps = generate(model.rt, unique, scratch=scratch)
    if out != bare or empty.n or any(s["active"] for log in steps for s in log):
        raise ValueError("Empty-bank mismatch")
    disabled = dict(zip(unique, zip(bare, bare_steps, strict=True), strict=True))
    for row, ids in zip(meta, queries, strict=True):
        row["zero"], row["zero_steps"] = disabled[tuple(ids)]
        row["empty_verified"] = True
    elapsed["empty_and_disabled"] = time.monotonic()-start
    tick("zero")
    return meta, transactions, elapsed


@torch.no_grad()
def language(model, prior, book, scratch):
    prompts = book["language"]
    qs = [x["ids"][:-1] for x in prompts]
    h, anchor = map(torch.stack, zip(*features(model.rt, qs, scratch)))
    def loss(z):
        logp = model.rt.head(z).log_softmax(1)
        return -logp[range(len(qs)), [x["ids"][-1] for x in prompts]].double()
    base = loss(h)
    plans = [x for x in cases(book) if x["task"] == "reverse"]
    # Shared, fixed synthetic background. The stress test explicitly routes a
    # known key at an ordinary residual. No target of the prose is used to route.
    written = [prepare(model, prior, case, scratch)[:2] for case in plans]
    schedule = [i % len(plans) for i in range(len(qs))]
    addressed = [plans[i]["queries"][0]["ids"] for i in schedule]
    for slot, (name, interface) in enumerate((("active", model), ("frozen", prior))):
        banks = [written[i][slot] for i in schedule]
        empty = [Bank()]*len(qs) if slot == 0 else list(prior.initial(len(qs)))
        roles = [interface.locate(x, True, scratch) for x in qs]
        forced = [interface.locate(x, True, scratch) for x in addressed]
        fresh = inject(interface, empty, qs, roles, 0, h, anchor)[0]
        full, _, _, _, routed, _ = inject(interface, banks, qs, roles, 0, h, anchor)
        stress, _, _, _, on, _ = inject(interface, banks, addressed, forced, 0, h, anchor)
        if not torch.equal(fresh, h):
            raise ValueError("Nontrivial empty language path")
        a, b, c = loss(fresh), loss(full), loss(stress)
        for i in range(len(qs)):
            yield dict(split=book["split"], seed=model.reader.seed, index=i, arm=name,
                       base=float(base[i]), fresh=float(a[i]), full=float(b[i]), forced=float(c[i]),
                       routed=bool(routed[i]), injected=bool(on[i]),
                       stress_delta_norm=float((stress[i]-h[i]).norm()))


@torch.no_grad()
def references(rt, book, plans):
    selected = []
    start = time.monotonic()
    for case in plans:
        j, task = case["group"], case["task"]
        if not ((task == "reverse" and j < 4) or (task == "delay32" and j == 0)):
            continue
        history = [x["ids"] for x in case["history"]]
        intact = sum(history, [])
        ring = _pack_replay(history, BYTES)
        replay = _unpack_replay(ring)
        if ring.nbytes != BYTES or replay != intact:
            raise ValueError("Replay differs from complete history")
        for q, query in enumerate(case["queries"]):
            item = dict(group=j, task=task, a=case["a"], q=q, split=book["split"],
                        history_bytes=4*len(intact), ring_bytes=BYTES, target=case["targets"][q])
            selected.append((item, intact+query["ids"], replay+query["ids"], []))
    for _ in range(4):
        if any(x+out != y+out for _, x, y, out in selected):
            raise ValueError("Unmatched prefix")
        logits = rt.native([tuple(x+out) for _, x, _, out in selected])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite native baseline")
        for row, token in zip(selected, logits.argmax(1).tolist(), strict=True):
            row[3].append(token)
    return [dict(item, intact=out, replay=out) for item, _, _, out in selected], time.monotonic()-start


def timing(model, book):
    case = next(cases(book))
    stream = Stream(model)
    start = time.monotonic()
    statuses = [stream.store(x["ids"]) for x in case["history"]]
    stored = time.monotonic()
    before = stream.bank.packed.clone()
    out = [stream.recall(case["queries"][i]["ids"]) for i in (0, 1, 0)]
    end = time.monotonic()
    if out[0] != out[2] or not torch.equal(before, stream.bank.packed):
        raise ValueError("Cursor or state leaked")
    return dict(store_seconds=stored-start, three_query_seconds=end-stored,
                generated=out, statuses=statuses, state_bytes=before.numel(), cursor_bytes=1,
                selector_bytes=model.selector.shared_bytes, address_shared_bytes=model.core.shared_bytes)


def challenge(model, prior, book, scratch):
    plans = list(challenge_cases(book))
    banks = []
    rows = []
    for case in plans:
        bank, _, _, writes = prepare(model, prior, case, scratch)
        banks.append(bank)
        rows.append(dict(**index(book, model, case), targets=case["targets"], writes=writes))
    first, steps = generate(model.rt, [c["queries"][0]["ids"] for c in plans], model, banks, scratch)
    ix, second = [], []
    for i, case in enumerate(plans):
        rows[i].update(first=first[i], first_steps=steps[i])
        if case["task"] == "compose":
            # Always use the emitted first token, even after a wrong first hop.
            ix.append(i)
            second.append(record(book, first[i][0], case["follow_relation"], (), case["follow_variant"])["ids"])
    final, logs = generate(model.rt, second, model, [banks[i] for i in ix], scratch)
    for i, out, log in zip(ix, final, logs, strict=True):
        rows[i].update(second=out, second_steps=log)
    return rows
