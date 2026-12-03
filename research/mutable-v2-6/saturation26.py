"""Full-bank stress, independent of the matched primary success denominator."""
import torch
import paths26
from bank26 import Bank, CAPACITY
from mutable26 import generate
from tasks26 import competitor
from panels26 import record


def requests(book):
    for i, c in enumerate(book["competitors"]):
        yield competitor(book, i), record(book, c["K"], c["R"], (), c["variant"]^7), c["A"]
    for g in book["groups"]:
        for name in ("K", "J", "absent"):
            key, rel, v = g[name], g["T"], g["variant"]
            yield record(book, key, rel, g["A"][:1], v), record(book, key, rel, (), v^7), g["A"][:1]


def stress(model, book, scratch):
    bank = Bank()
    events, prompts, targets = [], [], []
    for store, query, target in requests(book):
        full = bank.n == CAPACITY
        before = bank.packed.clone()
        status = model.update(bank, store["ids"], scratch=scratch)
        events.append([status, bank.n, bank.facts])
        prompts.append(query["ids"])
        targets.append(target)
        if status != "ok" and not torch.equal(before, bank.packed):
            raise ValueError("Failed STORE mutated the stream")
        if full and status == "full":
            break
    if bank.n != CAPACITY or events[-1][0] != "full":
        raise ValueError("Could not measure the registered full-bank policy")
    alternative = bank.clone()
    if model.update(alternative, store["ids"], scratch=scratch, evict=True) != "ok":
        raise ValueError("FIFO alternative rejected admissible request")
    result = dict(split=book["split"], seed=model.reader.seed, writes=events, targets=targets)
    for label, snapshot in (("reject", bank), ("fifo", alternative)):
        out, steps = generate(model.rt, prompts, model, [snapshot]*len(prompts), scratch)
        result[label] = dict(predictions=out, steps=steps, geometry=snapshot.geometry())
    return result
