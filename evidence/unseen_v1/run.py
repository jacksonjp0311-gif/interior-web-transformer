"""Single frozen panel. Only the oracle receives the answer before making a prediction.

The embedding readout maps old-class ridge scores onto fixed input embeddings. It
receives no new-ID bank examples. The template diagnostic explicitly enrolls
both keys and every new candidate. The logit-difference diagnostic ranks changes
from a literal zero incoming bank. None of these readers update parameters.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent / "matched"
# Reuse the loader pins and thread limits from the matched run at 70fb9e2.
# Normalize checkout line endings for this source check only.
archived = (MATCHED / "run_panel.py").read_bytes().replace(b"\r\n", b"\n")
if hashlib.sha256(archived).hexdigest() != "5a51b47a6fba2e9b948e52465ade1f2e8222493d2ee1eed29760779dd65894b6":
    raise ValueError("Unexpected matched-run loader source")
sys.dont_write_bytecode = True
sys.path.insert(0, str(MATCHED))
from run_panel import ADAPTER_SHA, BANK_SHAPE, DECODER_SHA, GGML_SHA, MODEL_SHA, SOURCE_SHA
from run_panel import load_ridge, require, verify_file

import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(HERE))
from prepare import audit as audit_inputs

START = {"A": 256, "B": 512}
KEYS = (100, 101)
PANEL_SHA = "0b568e1746db3e27143ca55038a9e7e55551607de17bfe6aa8fbee42f04f694c"


def report(stage, start, **values):
    print(json.dumps(dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                          seconds=round(perf_counter() - start, 6), **values), allow_nan=False), flush=True)


def batches(path, digest, limit):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest.lower() == PANEL_SHA, "Unseen-v1 input hash mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    require([r["trial_id"] for r in rows] == list(range(100)), "Expected ordered, unique input IDs")
    for rep in START:
        audit_inputs([r for r in rows if r["replicate"] == rep], rep)
    groups = defaultdict(list)
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        require(left["donor_trial_id"] == right["trial_id"] and right["donor_trial_id"] == left["trial_id"],
                "Twin order disagrees with donor mapping")
        groups[len(left["history"]), len(left["delay"])].extend((left, right))
    return [group[i:i+2*limit] for _, group in sorted(groups.items()) for i in range(0, len(group), 2*limit)]


def load_frozen(args):
    source = args.surgery_dir.resolve(strict=True)
    for name, sha in SOURCE_SHA.items():
        verify_file(source / name, sha, name)
    for path, sha, name in ((args.decoder, DECODER_SHA, "ridge"), (args.adapter, ADAPTER_SHA, "adapter"),
                            (args.ggml_lib, GGML_SHA, "ggml"), (args.model, MODEL_SHA, "GGUF")):
        verify_file(path, sha, name)
    ridge = load_ridge(args.decoder)
    sys.path.insert(0, str(source))
    from surgery import Surgery, load_local

    base = load_local(args.model.resolve(), ggml_lib=args.ggml_lib.resolve()).eval().requires_grad_(False)
    web = Surgery(base, packets=64, top_k=4, temperature=5.0)
    saved = torch.load(args.adapter, weights_only=True, map_location="cpu")
    web.splices.load_state_dict(saved["splices"], strict=True)
    require(tuple(saved["initial_packets"].shape) == BANK_SHAPE, "Initial bank shape mismatch")
    web.initial_packets.copy_(saved["initial_packets"])
    web.eval().requires_grad_(False)
    require(not any(p.requires_grad for p in web.parameters()) and not any(m.training for m in web.modules()),
            "Frozen inference requires eval mode and zero trainable parameters")
    return base, web, ridge


def vocabulary_embeddings(base):
    """Cache the normalized full input vocabulary in RAM, in ascending token-ID order."""
    spec = base.get_input_embeddings()
    table = torch.empty((spec.num_embeddings, spec.embedding_dim), dtype=torch.float64)
    for i in range(0, len(table), 4096):
        block = slice(i, min(i + 4096, len(table)))
        raw = base.store.tensor("token_embd.weight", block).double()
        require(torch.isfinite(raw).all(), "Nonfinite input embeddings")
        table[block] = normalize(raw, dim=1)
    return table


def capture(web, tokens):
    web(tokens)
    bank = web.packet_state
    require(bank is not None and tuple(bank.shape) == (len(tokens), *BANK_SHAPE) and
            bank.dtype == torch.float32 and not bank.requires_grad and torch.isfinite(bank).all(),
            "Invalid committed bank")
    return bank


def enroll_templates(web, batch_size):
    """Build exactly 128 candidate-enrolled prototypes from two-token canonical histories."""
    book = {}
    for key in KEYS:
        for rep, first in START.items():
            values = []
            for start in range(first, first + 32, batch_size):
                tokens = torch.tensor([[key, c] for c in range(start, min(first + 32, start + batch_size))])
                web.reset_state()
                values.append(capture(web, tokens).flatten(1).double())
            vectors = torch.cat(values)
            center = vectors.mean(dim=0)
            book[key, rep] = center, normalize(vectors - center, dim=1)
    web.reset_state()
    return book


def template_predictions(bank, keys, reps, book):
    flat = bank.flatten(1).double()
    output = [None] * len(bank)
    for (key, rep), (center, vectors) in book.items():
        indices = [i for i in range(len(bank)) if keys[i] == key and reps[i] == rep]
        if indices:
            scores = normalize(flat[indices] - center, dim=1) @ vectors.T
            require(torch.isfinite(scores).all(), "Invalid template scores")
            for i, position in zip(indices, scores.argmax(1).tolist(), strict=True):
                output[i] = {"c": START[rep] + position}
    require(all(x is not None for x in output), "Missing key/replicate template")
    return output


def embed_scores(banks, ridge, table):
    """Old 32-way affine scores to an embedding direction, then full-vocabulary cosine."""
    weight, bias = ridge
    flat = banks.cpu().contiguous().numpy().reshape(len(banks), -1, order="C").astype(np.float64)
    old = flat @ weight + bias
    old -= old.mean(axis=1, keepdims=True)
    direction = normalize(torch.from_numpy(old) @ table[:32], dim=1)
    # Normalization uses PyTorch's epsilon convention (zero vectors stay zero).
    return direction @ table.T


def rank(scores, candidates, vocab):
    """Increasing IDs and argmax implement lowest-token-ID tie breaking in both domains."""
    require(tuple(scores.shape) == (len(candidates), vocab) and torch.isfinite(scores).all(),
            "Invalid full-vocabulary scores")
    restricted = scores.gather(1, candidates).argmax(dim=1, keepdim=True)
    winners = candidates.gather(1, restricted).flatten().tolist()
    return [{"c": c, "v": v} for c, v in zip(winners, scores.argmax(dim=1).tolist(), strict=True)]


def swap(values):
    return [values[i ^ 1] for i in range(len(values))]


def raw_last(base, tokens):
    # A fresh contiguous context for this control. No web hooks or cache across calls.
    return base(input_ids=tokens, use_cache=False).logits[:, -1].clone()


def distances(bank, twin):
    return (bank - bank[twin]).flatten(1).norm(dim=1).tolist()


def score_batch(base, web, ridge, table, book, plain_queries, rows, batch_id):
    reps = [row["replicate"] for row in rows]
    keys = [row["query"][0] for row in rows]
    candidates = torch.tensor([list(range(START[rep], START[rep] + 32)) for rep in reps])
    history = torch.tensor([row["history"] for row in rows])
    delay = torch.tensor([row["delay"] for row in rows], dtype=torch.long)
    query = torch.tensor(keys)[:, None]
    n, vocab = len(rows), len(table)
    twin = torch.arange(n) ^ 1
    require(torch.equal(query, query[twin]) and torch.equal(candidates, candidates[twin]),
            "Twin query or candidate set mismatch")

    tick = perf_counter()
    web.reset_state()
    # Block = frozen Qwen layers. Packet = persistent state in the learned interior.
    bank = capture(web, history)
    after_history = distances(bank, twin)
    template_at_write = template_predictions(bank, keys, reps, book)
    report("history", tick, batch=batch_id, rows=n, tokens=history.shape[1])
    tick = perf_counter()
    if delay.shape[1]:
        bank = capture(web, delay)
    before_query = distances(bank, twin)
    bank_bytes = bank[0].numel() * bank.element_size()
    report("delay", tick, batch=batch_id, tokens=delay.shape[1])

    tick = perf_counter()
    scores = {}
    zero = torch.zeros_like(bank[:1])
    projected = embed_scores(torch.cat((bank, zero)), ridge, table)
    scores["embed"] = rank(projected[:n], candidates, vocab)
    scores["embed_swapped"] = swap(scores["embed"])
    scores["embed_zero"] = rank(projected[-1:].expand(n, -1), candidates, vocab)
    scores["template_at_write"] = template_at_write
    scores["template_at_write_swapped"] = swap(template_at_write)
    scores["template"] = template_predictions(bank, keys, reps, book) if delay.shape[1] else template_at_write
    scores["template_swapped"] = swap(scores["template"])
    report("external_readouts", tick, batch=batch_id)

    tick = perf_counter()
    # The zero intervention replaces the incoming bank before the query's five writes.
    web.packet_state = torch.cat((bank, bank[twin], zero.expand_as(bank)))
    packed = web(query.repeat(3, 1))[:, -1]
    own, direct_swap, direct_zero = packed.chunk(3)
    swapped = own[twin]
    # Use the donor's own logits after checking the independently packed swap. A shared
    # zero baseline per twin avoids converting rounding jitter into a delta tie-break.
    z = direct_zero[(torch.arange(n) // 2) * 2]
    require(torch.allclose(direct_swap, swapped, atol=1e-3, rtol=1e-4) and
            torch.allclose(direct_zero, z, atol=1e-3, rtol=1e-4), "Donor or zero logit mirror failed")
    mirror = (direct_swap - swapped).abs().max().item()
    scores["native"] = rank(own, candidates, vocab)
    scores["native_swapped"] = rank(swapped, candidates, vocab)
    scores["native_zero"] = rank(z, candidates, vocab)
    scores["delta"] = rank(own - z, candidates, vocab)
    scores["delta_swapped"] = rank(swapped - z, candidates, vocab)
    require(scores["native_swapped"] == swap(scores["native"]) and
            scores["delta_swapped"] == swap(scores["delta"]), "Donor winners disagree")
    web.reset_state()
    report("native_query", tick, batch=batch_id, max_packed_donor_logit_error=mirror)

    tick = perf_counter()
    full_context = torch.cat((history, delay, query), dim=1)
    scores["untouched"] = rank(plain_queries[query[:, 0] - KEYS[0]], candidates, vocab)
    scores["full"] = rank(raw_last(base, full_context), candidates, vocab)
    report("raw_full_context", tick, batch=batch_id)
    tick = perf_counter()
    # The oracle alone receives explicit answers, appended to the same full context.
    answer = torch.tensor([row["cue_id"] for row in rows])[:, None]
    oracle = torch.cat((full_context, answer, query, answer, query), dim=1)
    scores["oracle"] = rank(raw_last(base, oracle), candidates, vocab)
    report("answer_exposed_oracle", tick, batch=batch_id)

    # Post-prediction diagnostics use the answer to gather its log probability.
    own_logp = own.double().log_softmax(dim=1).gather(1, answer)
    swap_logp = swapped.double().log_softmax(dim=1).gather(1, answer)
    target_effect = (own_logp - swap_logp).flatten().tolist()
    max_effect = (own - swapped).abs().amax(dim=1).tolist()
    return [dict(row, scores={name: hits[i] for name, hits in scores.items()},
                 bank_after_history_l2=after_history[i], bank_before_query_l2=before_query[i],
                 bank_bytes=bank_bytes, target_logp_own_minus_swapped=target_effect[i],
                 max_abs_own_minus_swapped_logit=max_effect[i]) for i, row in enumerate(rows)]


@torch.inference_mode()
def run(args):
    require(not args.out.exists(), "Output already exists")
    require(1 <= args.pairs_per_batch <= 10, "Use one to ten pairs per batch")
    require(args.model.is_file() and args.model.suffix.lower() == ".gguf", "Expected a local GGUF")
    groups = batches(args.manifest, args.manifest_sha256, args.pairs_per_batch)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tick = perf_counter()
    base, web, ridge = load_frozen(args)
    report("verified_and_loaded", tick, intraop=8, interop=1)
    tick = perf_counter()
    table = vocabulary_embeddings(base)
    report("normalized_vocabulary", tick, rows=len(table), width=table.shape[1], bytes=table.numel()*8)
    tick = perf_counter()
    book = enroll_templates(web, args.pairs_per_batch * 2)
    plain = raw_last(base, torch.tensor(KEYS)[:, None])
    report("canonical_templates_and_plain_queries", tick, enrolled=128, bank_shape=list(BANK_SHAPE))
    completed = 0
    # Preserve completed batches. Never replace an existing or partially written result.
    with args.out.open("x", encoding="utf-8", newline="\n") as sink:
        for index, rows in enumerate(groups):
            tick = perf_counter()
            output = score_batch(base, web, ridge, table, book, plain, rows, index)
            sink.write("".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                               for row in output))
            sink.flush()
            os.fsync(sink.fileno())
            completed += len(output)
            report("completed_batch", tick, batch=index, complete_rows=completed, total_rows=100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("surgery-dir", "model", "ggml-lib", "adapter", "decoder", "manifest", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--pairs-per-batch", type=int, default=10)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
