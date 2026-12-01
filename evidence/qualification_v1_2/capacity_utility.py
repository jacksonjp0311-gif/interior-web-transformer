"""Frozen MQAR capacity intervention and matched natural-text utility timing.

The slot intervention limits persistent interchunk storage. All variants use
the same 64-slot projections during each forward. No caches or weights are fitted.
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter

import torch
from torch.nn import functional as F


SLOTS = (16, 64)
VALUE_MIN, VALUE_END = 32, 64
UTILITY_ORDERS = {
    "A": (("web", "reset", "intact"), ("reset", "intact", "web"),
          ("intact", "web", "reset"), ("web", "intact", "reset")),
    "B": (("web", "intact", "reset"), ("intact", "reset", "web"),
          ("reset", "web", "intact"), ("reset", "intact", "web")),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def flush_rows(sink, rows):
    for row in rows:
        sink.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    sink.flush()
    os.fsync(sink.fileno())


def raw(base, ids):
    return base(input_ids=ids, use_cache=False).logits


def compact(bank, slots):
    """Give the carry its own exact-size allocation, even for a single batch lane."""
    require(bank.ndim == 3 and bank.size(1) == 64 and bank.dtype == torch.float32
            and slots in SLOTS, "Expected a 64-slot float32 source bank")
    packed = bank[:, :slots].detach().clone(memory_format=torch.contiguous_format)
    require(packed.untyped_storage().nbytes() == packed.numel() * packed.element_size(),
            "Carry still owns storage outside its declared slot budget")
    require(torch.isfinite(packed).all(), "Nonfinite carry")
    return packed


def expand_for_forward(packed):
    if packed.size(1) == 64:
        return packed
    expanded = packed.new_zeros(packed.size(0), 64, packed.size(2))
    expanded[:, :packed.size(1)].copy_(packed)
    return expanded


def snapshot(web, slices):
    try:
        return {slots:compact(web.packet_state[lanes], slots) for slots, lanes in slices.items()}
    finally:
        # Only compact tensors returned above survive to the following chunk.
        web.reset_state()


def benchmark_targets(row):
    inputs, labels = row["inputs"], row["labels"]
    facts, split = row["fact_count"], row["prefix_len"]
    require(split == 2*facts and facts in (2,4) and len(inputs) == len(labels)
            and len(row["delay"]) == 2, "Unexpected MQAR layout")
    pairs = dict(zip(inputs[:split:2], inputs[1:split:2]))
    require(len(pairs) == facts, "Duplicate key in MQAR prefix")
    targets = []
    for pos, target in enumerate(labels):
        if target == -100:
            continue
        require(split <= pos < len(inputs) and target in range(VALUE_MIN, VALUE_END)
                and pairs.get(inputs[pos]) == target, "MQAR query/dictionary mismatch")
        targets.append((pos, target, pairs[inputs[pos]]))
    require(len(targets) == facts, "Missing or extra labeled MQAR queries")
    return targets


def winners(logits, positions):
    # Read only upstream labeled query positions. The candidate range is fixed
    # for the whole benchmark; never restrict a trial to values appearing in its prefix.
    indices = [pos for _, pos in positions]
    lanes = [lane for lane, _ in positions]
    chosen = logits[lanes,indices]
    require(chosen.ndim == 2 and chosen.size(1) >= VALUE_END and torch.isfinite(chosen).all(),
            "Invalid query logits")
    c = (chosen[:, VALUE_MIN:VALUE_END].argmax(dim=-1) + VALUE_MIN).tolist()
    v = chosen.argmax(dim=-1).tolist()
    return [dict(c=x, v=y) for x,y in zip(c,v)]


@torch.inference_mode()
def capacity_batch(base, web, rows):
    n, split = len(rows), rows[0]["prefix_len"]
    inputs = torch.tensor([r["inputs"] for r in rows], dtype=torch.long)
    delay = torch.tensor([r["delay"] for r in rows], dtype=torch.long)
    suffix = inputs[:, split:]
    targets = [(i, pos, target, oracle) for i,r in enumerate(rows)
               for pos,target,oracle in benchmark_targets(r)]
    positions = [(i,pos-split) for i,pos,_,_ in targets]
    web.reset_state()
    try:
        web(inputs[:, :split])
        history = snapshot(web, {s:slice(None) for s in SLOTS})
        # Both forks consume the same two delay tokens. Immediately compact their
        # outputs again; no temporary 64-slot expansion crosses a chunk boundary.
        web.packet_state = torch.cat([expand_for_forward(history[s]) for s in SLOTS])
        web(delay.repeat(2,1))
        delayed = snapshot(web, {s:slice(j*n,(j+1)*n) for j,s in enumerate(SLOTS)})
        histories = (history,delayed)
        forks = [(delay_count,s) for delay_count in (0,1) for s in SLOTS]
        web.packet_state = torch.cat([expand_for_forward(histories[k][s]) for k,s in forks])
        combined = web(suffix.repeat(len(forks),1))
        packet_winners = {fork:winners(logits,positions)
                          for fork,logits in zip(forks,combined.split(n),strict=True)}
        del combined
        web.reset_state()
        # A reset at the suffix removes all prefix/delay information. Reuse its
        # identical result across both delay conditions. No MQAR latency claim uses this shared pass.
        reset = winners(raw(base,suffix),positions)
        reported = []
        for k in (0,1):
            uninterrupted = inputs if k == 0 else torch.cat((inputs[:,:split],delay,suffix),dim=1)
            intact = winners(raw(base,uninterrupted),[(i,p+2*k) for i,p,_,_ in targets])
            boundary = {f"web{s}":histories[k][s].untyped_storage().nbytes()//n for s in SLOTS}
            boundary.update(reset=0, intact=(split + 2*k)*inputs.element_size())
            for j,(i,pos,target,oracle) in enumerate(targets):
                r = rows[i]
                arms = {f"web{s}":packet_winners[k,s][j] for s in SLOTS}
                arms.update(reset=reset[j], intact=intact[j], dictionary=dict(c=oracle,v=oracle))
                reported.append(dict(replicate=r["replicate"], context_id=r["context_id"],
                                     trial_id=r["trial_id"], facts=r["fact_count"], delay=k,
                                     position=pos, target=target, arms=arms, boundary_bytes=boundary,
                                     prefix_len=split, input_token_bytes=inputs.element_size(),
                                     carry_boundaries=1+k))
        return reported
    finally:
        web.reset_state()


def run_capacity(base, web, panels, outdir):
    groups = defaultdict(list)
    for row in panels["mqar"]:
        groups[row["replicate"],row["fact_count"]].append(row)
    require(len(groups) == 4 and all(len(g) == 4 for g in groups.values()),
            "Expected four MQAR contexts per replication and fact count")
    path = Path(outdir)/"mqar_predictions.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as sink:
        for (rep,facts), group in sorted(groups.items()):
            start = perf_counter()
            data = capacity_batch(base,web,sorted(group,key=lambda r:r["context_id"]))
            flush_rows(sink,data)
            print(json.dumps(dict(stage="mqar",replicate=rep,facts=facts,scored_rows=len(data),
                                  seconds=round(perf_counter()-start,6))),flush=True)


def score_targets(logits, targets):
    require(logits.shape[:2] == targets.shape and torch.isfinite(logits).all(), "Invalid text logits")
    flat = logits.reshape(-1,logits.size(-1)).double()
    nll = F.cross_entropy(flat, targets.reshape(-1), reduction="none").reshape_as(targets)
    require(torch.isfinite(nll).all(), "Nonfinite text NLL")
    return [{"nll":n,"v":v} for n,v in zip(nll.tolist(),logits.argmax(-1).tolist())]


def utility_forward(base,web,ids,split,arm):
    prefix, suffix_inputs = ids[:,:split], ids[:,split:-1]
    target = ids[:,split+1:]
    require(prefix.size(1) > 0 and target.size(1) > 0, "Expected a prefix, suffix input and scored target")
    web.reset_state()
    try:
        if arm == "web":
            web(prefix)
            bank = web.packet_state
            require(bank is not None and bank.dtype == torch.float32 and bank.size(1) == 64
                    and bank.is_contiguous(), "Unexpected utility packet carry")
            boundary = bank.untyped_storage().nbytes() // ids.size(0)
            require(boundary == bank[0].numel()*bank.element_size(), "Unexpected utility carry allocation")
            logits = web(suffix_inputs)
        elif arm == "reset":
            raw(base,prefix)  # Pay for ingesting the same prefix as the web, then discard it.
            boundary = 0
            logits = raw(base,suffix_inputs)
        elif arm == "intact":
            # This local path replays a prefix as int64 token IDs in one uncached
            # forward. This byte count is an input replay baseline, not KV-cache memory.
            boundary = split*ids.element_size()
            logits = raw(base,ids[:,:-1])[:,split:]
        else:
            raise ValueError(f"Unknown utility arm {arm}")
        return score_targets(logits,target),boundary
    finally:
        web.reset_state()


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb",wintypes.DWORD), ("PageFaultCount",wintypes.DWORD)] + [
            (name,ctypes.c_size_t) for name in
            ("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage",
             "QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")]

    _get_process_memory = ctypes.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
    _get_process_memory.argtypes = [wintypes.HANDLE,ctypes.POINTER(ProcessMemoryCounters),wintypes.DWORD]
    _get_process_memory.restype = wintypes.BOOL


def rss_bytes():
    if os.name == "nt":
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not _get_process_memory(wintypes.HANDLE(-1),ctypes.byref(counters),counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.WorkingSetSize
    if sys.platform.startswith("linux"):
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages*os.sysconf("SC_PAGE_SIZE")
    return None


def timed_forward(base,web,ids,split,arm):
    # RSS includes the shared checkpoint, native allocator caches and process overhead.
    # The global resource guard independently measures the complete job's high-water mark.
    before = rss_bytes()
    peak = [before]
    done = threading.Event()
    def sample():
        while not done.wait(0.05):
            current = rss_bytes()
            if current is not None:
                peak[0] = max(peak[0],current)
    sampler = threading.Thread(target=sample,daemon=True)
    sampler.start()
    try:
        start = perf_counter()
        scores,boundary = utility_forward(base,web,ids,split,arm)
        elapsed = perf_counter()-start
    finally:
        done.set()
        sampler.join()
    after = rss_bytes()
    return scores,dict(seconds=elapsed,rss_before=before,rss_after=after,
                       sampled_peak_rss=max(peak[0],after) if after is not None else None,rss_sample_period_s=0.05,
                       boundary_bytes=boundary)


@torch.inference_mode()
def run_utility(base, web, panels, outdir):
    groups = defaultdict(list)
    for row in panels["language"]:
        groups[row["replicate"]].append(row)
    require(set(groups) == {"A","B"} and all(len(g) == 8 for g in groups.values()),
            "Expected eight sentences per replication")
    batches = []
    for rep, group in sorted(groups.items()):
        ordered = sorted(group,key=lambda r:r["trial_id"])
        for i in range(4):
            pair = ordered[2*i:2*i+2]
            require(len({(len(r["tokens"]),r["split"]) for r in pair}) == 1,
                    "Expected length-matched unpadded sentences per timed batch")
            batches.append((rep,i,pair))
    dest = Path(outdir)
    pred_path, time_path = dest/"utility_predictions.jsonl",dest/"utility_timings.jsonl"
    require(not pred_path.exists() and not time_path.exists(), "Use a new utility result directory")
    # Fixed nonpanel input warms all modes before any measured sentence.
    fixture = torch.tensor([[3,6,9,12,15,18,21,24],[4,7,10,13,16,19,22,25]])
    warm_start = perf_counter()
    for arm in ("intact","reset","web"):
        utility_forward(base,web,fixture,4,arm)
    print(json.dumps(dict(stage="utility_warmup",seconds=round(perf_counter()-warm_start,6),
                          modes=3,synthetic_streams_per_mode=2)),flush=True)
    with pred_path.open("x",encoding="utf-8",newline="\n") as ps, time_path.open(
            "x",encoding="utf-8",newline="\n") as ts:
        for rep,i,pair in batches:
            ids = torch.tensor([r["tokens"] for r in pair],dtype=torch.long)
            split = pair[0]["split"]
            require(0 < split < ids.size(1)-1, "No scorable suffix targets")
            results = [dict(replicate=rep,id=r["trial_id"],batch_id=i,token_ids=r["tokens"],split=split,
                            positions=list(range(split+1,len(r["tokens"]))),targets=r["tokens"][split+1:],
                            arms={},boundary_bytes={}) for r in pair]
            timings = []
            for order,arm in enumerate(UTILITY_ORDERS[rep][i]):
                scores,performance = timed_forward(base,web,ids,split,arm)
                bytes_per_stream = performance["boundary_bytes"]
                for row,score in zip(results,scores,strict=True):
                    row["arms"][arm] = score
                    row["boundary_bytes"][arm] = bytes_per_stream
                timings.append(dict(replicate=rep,batch_id=i,arm=arm,order=order,
                                    sentence_ids=[r["trial_id"] for r in pair],sentences=len(pair),
                                    input_tokens=ids.size(0)*(ids.size(1)-1),
                                    scored_targets=ids.size(0)*(ids.size(1)-split-1),
                                    replay_prefix_bytes_per_sentence=split*ids.element_size(),**performance))
            flush_rows(ts,timings)
            flush_rows(ps,results)
            print(json.dumps(dict(stage="utility_batch",replicate=rep,batch_id=i,
                                  seconds=round(sum(t["seconds"] for t in timings),6))),flush=True)
