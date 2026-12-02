"""Single-stream matrix memory and uncached serial inference benchmark."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from memory20 import features, write_features
from runtime20 import replay_capacity, token_tuple


class StreamMemory:
    """Only state persists per stream. Runtime and model are shared immutable inference components."""
    __slots__ = ("runtime", "memory", "state")

    def __init__(self, runtime, memory):
        self.runtime = runtime
        self.memory = memory
        self.reset()

    @property
    def state_bytes(self):
        return self.state.numel() * self.state.element_size()

    @torch.no_grad()
    def reset(self):
        self.state = self.memory.initial(1).detach()

    @torch.no_grad()
    def store(self, token_chunk):
        f = write_features(self.runtime, [token_chunk])
        self.state = self.memory.write(self.state, f.key, f.value, f.context).detach()

    @torch.no_grad()
    def recall(self, query_tokens):
        f = features(self.runtime, [query_tokens])
        enriched = self.memory.query(self.state, f.key, f.context)
        return self.runtime.head(enriched)[0].detach()


def _pack_replay(history, byte_budget):
    """Return a byte-budgeted uint32 token ring with length and next-write header words."""
    size = replay_capacity(byte_budget)
    ring = np.zeros(size + 2, dtype=np.uint32)
    if size:
        length, cursor = 0, 0
        for chunk in history:
            for token in token_tuple(chunk):
                ring[2+cursor] = token
                cursor = (cursor + 1) % size
                length = min(length + 1, size)
        ring[:2] = (length, cursor)
    return ring


def _unpack_replay(ring):
    length, cursor = map(int, ring[:2])
    data = ring[2:]
    if length < len(data):
        return data[:length].tolist()
    return data[cursor:].tolist() + data[:cursor].tolist()


def _run_one(runtime, model, name, history, query, budget):
    """Charge model calls, state creation and prompt assembly inside the measured request."""
    began = perf_counter()
    if name == "associative":
        stream = StreamMemory(runtime, model)
        for chunk in history:
            stream.store(chunk)
        ready = perf_counter()
        logits = stream.recall(query)
        state_bytes = stream.state_bytes
    elif name == "historical":
        bank = runtime._old_write([history])[0].unsqueeze(0)
        ready = perf_counter()
        scores, _ = runtime._old_call(torch.tensor([query], dtype=torch.long), bank,
                                      "historical_query")
        logits = scores[0]
        state_bytes = bank.numel() * bank.element_size()
    elif name == "replay":
        ring = _pack_replay(history, budget)
        ready = perf_counter()
        logits = runtime.native([_unpack_replay(ring) + list(query)])[0]
        state_bytes = ring.nbytes
    elif name == "intact":
        # This comparator receives all previous tokens. Store only an unbounded
        # token vector here; Qwen recomputes the joined context on the request.
        past = np.fromiter((t for chunk in history for t in chunk), dtype=np.uint32)
        ready = perf_counter()
        logits = runtime.native([past.tolist() + list(query)])[0]
        state_bytes = past.nbytes
    else:
        raise ValueError("Unknown benchmark arm")
    end = perf_counter()
    return logits, dict(store_seconds=ready-began, recall_seconds=end-ready, total_seconds=end-began,
                        retained_payload_bytes=int(state_bytes))


@torch.no_grad()
def benchmark(runtime, model, group, dest=None):
    """Measure one fixed single/crossed pair; keep warm model weights and prepare features live.

    A provided dest is an unused JSON FILE, one per panel/seed. Caller owns qualification.
    Only the benchmark scorer reads targets/candidates, after native logits are returned.
    """
    dest = None if dest is None else Path(dest)
    if dest is not None and dest.exists():
        raise FileExistsError("Live benchmark destination already exists")
    order = [j for j in group["order"] if j < 2]
    if sorted(order) != [0, 1]:
        raise ValueError("Expected two distinct crossed keys")
    budget = StreamMemory(runtime, model).state_bytes
    methods = ["associative", "historical", "intact", "replay"]
    options = [("single", [0], 0, methods), ("crossed", order, order[0], list(reversed(methods)))]
    report = dict(group=group["group"], seed=getattr(model, "seed", None), kind=getattr(model, "kind", None),
                  state_bytes=budget, status="COMPLETE", batch_lanes=1, extra_warmup_trials=0,
                  repetitions_per_case_arm=1, rows=[])
    try:
        for task, fact_order, index, sequence in options:
            history = [group["facts"]["0"][j] for j in fact_order]
            query = group["questions"][index]
            for name in sequence:
                runtime.check_deadline()
                started = perf_counter()
                try:
                    scores, metrics = _run_one(runtime, model, name, history, query, budget)
                except TimeoutError:
                    report["rows"].append(dict(task=task, arm=name, status="BLOCKED",
                                               partial_seconds=perf_counter()-started))
                    raise
                target = int(group["values"][index])
                candidates = list(group["candidates"])
                winner = int(scores.argmax())
                restricted = candidates[int(scores[candidates].argmax())]
                report["rows"].append(dict(task=task, arm=name, status="COMPLETE", assignment=0,
                    query_key=index, fact_order=fact_order, store_chunks=len(history), query_tokens=len(query),
                    history_tokens=sum(map(len,history)), true_id=target, unrestricted_winner=winner,
                    candidate_winner=restricted, unrestricted_hit=winner==target,
                    candidate_hit=restricted==target, **metrics))
    except TimeoutError:
        report["status"]="BLOCKED"
        report["reason"]="registered_time_budget"
    if dest is not None:
        with dest.open("x",encoding="utf8",newline="\n") as fp:
            json.dump(report,fp,indent=2,allow_nan=False)
            fp.write("\n")
    return report
