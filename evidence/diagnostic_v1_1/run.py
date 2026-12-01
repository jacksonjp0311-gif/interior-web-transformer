"""Frozen diagnostic v1.1. The template reader explicitly uses candidate-labelled references."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "unseen_v1"
INPUT_SHA = "de98c1821facb2e729f07d08673cb05cbb6f1e65c1c1ecb333728de1a4d1ce31"
REFERENCE_SHA = "f8bb519679f31e3ac17dae52206d8c577b162fc9f5bc6c9e1f147b365c9c4411"
V1_RUN_SHA_LF = "4556a32661415bff2689b3225e5be672ccc6eef99642d3a51954b20e1a376590"
SCALE_FLOOR = 1e-8
sys.dont_write_bytecode = True


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_v1():
    source = V1 / "run.py"
    canonical = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(canonical).hexdigest() != V1_RUN_SHA_LF:
        raise ValueError("Frozen v1 scorer source mismatch")
    # Both panels have a prepare.py. Bind the archived scorer's absolute imports to its
    # own files, also when unittest has imported the v1.1 generator in this process.
    previous_path = sys.path.copy()
    saved = {name: sys.modules.pop(name, None) for name in ("prepare", "run_panel")}
    try:
        return module_from(source, "frozen_unseen_v1_runner")
    finally:
        sys.path[:] = previous_path
        for name, previous in saved.items():
            sys.modules.pop(name, None)
            if previous is not None:
                sys.modules[name] = previous


v1 = frozen_v1()  # Sets BLAS limits before torch/NumPy load; checks the upstream matched-run code.
from torch.nn.functional import normalize
import torch

audit_design = module_from(HERE / "prepare.py", "diagnostic_input_design").audit_design
require = v1.require


def read_rows(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "Input file SHA-256 mismatch")
    return [json.loads(line) for line in data.splitlines()]


def tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy()).hexdigest()


def first_cue(rep, domain):
    return 0 if domain == "familiar" else {"A": 768, "B": 800}[rep]


def reference_reader(first, second, calibration):
    """All three inputs are [32, features], ordered by ascending token ID."""
    require(first.shape == second.shape == calibration.shape and first.ndim == 2,
            "Reference bank shapes disagree")
    first, second, calibration = first.double(), second.double(), calibration.double()
    center1, center2 = first.mean(dim=0), second.mean(dim=0)
    center = (center1 + center2) / 2
    prototypes = normalize(((first - center1) + (second - center2)) / 2, dim=1)
    cosines = normalize(calibration - center, dim=1) @ prototypes.T
    rms = (cosines - cosines.mean(dim=1, keepdim=True)).square().mean().sqrt().item()
    require(math.isfinite(rms), "Nonfinite calibration scale")
    scale = max(rms, SCALE_FLOOR)
    return (center, prototypes, scale), dict(
        center_sha256=tensor_digest(center), unit_prototypes_sha256=tensor_digest(prototypes),
        calibration_cosines_sha256=tensor_digest(cosines), rms_before_floor=rms, scale=scale)


def calibrate(web, references, max_rows):
    by_book = defaultdict(lambda: defaultdict(list))
    for row in references:
        by_book[row["replicate"], row["domain"]][row["ref_id"]].append(row)
    readers, receipts = {}, []
    for (rep, domain), contexts in sorted(by_book.items()):
        matrices, inputs = [], []
        start = first_cue(rep, domain)
        for ref_id, cases in sorted(contexts.items()):
            cases = sorted(cases, key=lambda r: r["cue_id"])
            require([r["cue_id"] for r in cases] == list(range(start, start + 32)), "Reference candidates")
            captured = []
            for i in range(0, len(cases), max_rows):
                web.reset_state()
                history = torch.tensor([r["history"] for r in cases[i:i + max_rows]])
                captured.append(v1.capture(web, history))
            values = torch.cat(captured)
            inputs.append(dict(ref_id=ref_id, role=cases[0]["role"], bank_sha256=tensor_digest(values)))
            matrices.append(values.flatten(1))
        require([r["role"] for r in inputs] == ["prototype", "prototype", "calibration"],
                "Incomplete ordered reference contexts")
        readers[rep, domain], receipt = reference_reader(*matrices)
        receipts.append(dict(replicate=rep, domain=domain, references=inputs, **receipt))
    web.reset_state()
    return readers, dict(inputs_sha256=INPUT_SHA, references_sha256=REFERENCE_SHA, scale_floor=SCALE_FLOOR,
                         frozen_v1_runner_sha256_lf=V1_RUN_SHA_LF, reference_streams=len(references),
                         reference_bank_dtype="float32", derived_tensor_dtype="float64", readers=receipts)


def readonly_query(web, bank, query):
    """Five original query/output projections read the same incoming bank. No writes or decay."""
    require(query.ndim == 2 and query.shape == (len(bank), 1), "Read-only control requires one query token")
    require(len(web.splices) == 5 and len(web._ends) == 6, "Unexpected frozen block layout")
    initial = bank.clone()
    visited = []

    def boundary(i):
        def read_hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            memory = bank.to(hidden.device).unsqueeze(1)
            read = web.splices[i].read
            q = read["query"](hidden.float()).unsqueeze(-2)
            attention = (q @ memory.transpose(-1, -2) / math.sqrt(hidden.shape[-1])).softmax(dim=-1)
            mix = (attention @ memory).squeeze(-2)
            residual = hidden + read["output"](mix).to(hidden.dtype)
            visited.append(i)
            return (residual, *output[1:]) if isinstance(output, tuple) else residual
        return read_hook

    handles = []
    try:
        for i, layer in enumerate(web._ends[:-1]):
            handles.append(layer.register_forward_hook(boundary(i)))
        logits = v1.raw_last(web.base, query)
    finally:
        for handle in handles:
            handle.remove()
    require(visited == list(range(5)) and torch.equal(bank, initial), "Read-only state or hook failure")
    return logits, bank


class Choices:
    """Rank each fixed domain first, then extract its twin's canonically ordered two scores."""

    def __init__(self, rows):
        self.rows = rows
        self.groups = defaultdict(list)
        starts = []
        for i, row in enumerate(rows):
            self.groups[row["replicate"], row["domain"]].append(i)
            starts.append(first_cue(row["replicate"], row["domain"]))
        offsets = torch.tensor(starts)
        self.candidates = offsets[:, None] + torch.arange(32)
        # Preserve lane 0 then lane 1 for every bank, including the swapped and zero controls.
        ordered_ids = [[rows[i - i % 2]["cue_id"], rows[i - i % 2 + 1]["cue_id"]] for i in range(len(rows))]
        self.pair_indices = torch.tensor(ordered_ids) - offsets[:, None]

    def records(self, scores, full):
        n = len(self.rows)
        require(scores.ndim == 2 and scores.shape[0] == n and torch.isfinite(scores).all(), "Invalid scores")
        if full:
            restricted = scores.gather(1, self.candidates)
            unrestricted = scores.argmax(1).tolist()
        else:
            require(scores.shape[1] == 32, "Wrong candidate count")
            restricted = scores
        winners = self.candidates.gather(1, restricted.argmax(1, keepdim=True)).flatten().tolist()
        ab = restricted.gather(1, self.pair_indices).tolist()
        items = [dict(a=a, b=b, c=c) for (a, b), c in zip(ab, winners, strict=True)]
        if full:
            for item, token in zip(items, unrestricted, strict=True):
                item["v"] = token
        return items


def template_scores(bank, readers, choices):
    result = torch.empty((len(bank), 32), dtype=torch.float64)
    vectors = bank.flatten(1).double()
    for group, indices in choices.groups.items():
        center, templates, scale = readers[group]
        result[indices] = (normalize(vectors[indices] - center, dim=1) @ templates.T) / scale
    return result


def bank_snapshot(bank, readers, choices, ridge, table, zero_template, zero_embed):
    # The zero intervention at every snapshot is a literal zero tensor; the bias and
    # centering of the reader still operate. Its score records can be shared across stages.
    D = (bank[::2] - bank[1::2]).flatten(1).norm(dim=1).repeat_interleave(2).tolist()
    template = choices.records(template_scores(bank, readers, choices), full=False)
    embedding = choices.records(v1.embed_scores(bank, ridge, table), full=True)
    items = [dict(D=D[i], template=dict(own=template[i], swapped=template[i ^ 1], zero=zero_template[i]),
                  embed=dict(own=embedding[i], swapped=embedding[i ^ 1], zero=zero_embed[i]))
             for i in range(len(bank))]
    # The archived head has outputs for IDs 0..31 only. These are raw affine
    # scores on the original scale; they have no probability interpretation.
    indices = [i for i, row in enumerate(choices.rows) if row["domain"] == "familiar"]
    if indices:
        familiar = Choices([choices.rows[i] for i in indices])
        banks = torch.cat((bank[indices], torch.zeros_like(bank[:1])))
        features = banks.cpu().contiguous().numpy().reshape(len(banks), -1, order="C").astype("float64")
        weight, bias = ridge
        raw = torch.from_numpy(features @ weight + bias)
        own = familiar.records(raw[:-1], full=False)
        zero = familiar.records(raw[-1:].expand(len(indices), -1), full=False)
        for j, i in enumerate(indices):
            items[i]["ridge"] = dict(own=own[j], swapped=own[j ^ 1], zero=zero[j])
    return items


def check_mirror(own, direct, twin):
    expected = own[twin]
    require(torch.allclose(direct, expected, rtol=1e-4, atol=1e-3), "Independent donor logits disagree")
    return (direct - expected).abs().max().item()


def branch_outputs(packed, n, twin, choices):
    own, donor, zero = packed[:n], packed[n:2*n], packed[2*n:]
    require(len(zero) == 1, "Expected a single common zero-bank key query")
    error = check_mirror(own, donor, twin)
    own_predictions = choices.records(own, full=True)
    return (own_predictions, v1.swap(own_predictions), choices.records(zero.expand(n, -1), full=True), error)


def score_batch(base, web, readers, ridge, table, plain, rows, batch):
    tick = perf_counter()
    n = len(rows)
    twin = torch.arange(n) ^ 1
    require(all(r["lane"] == i % 2 and r["donor_trial_id"] == rows[i ^ 1]["trial_id"]
                for i, r in enumerate(rows)), "Twin alignment")
    choices = Choices(rows)
    history, delay1, delay2, query = (torch.tensor([r[key] for r in rows]) for key in
                                       ("history", "delay1", "delay2", "query"))
    require(torch.all(query == 100) and query.shape == (n, 1), "Fixed query mismatch")
    web.reset_state()
    bank = v1.capture(web, history)
    zero = torch.zeros_like(bank[:1])
    zero_template = choices.records(template_scores(zero.expand_as(bank), readers, choices), full=False)
    zero_embed = choices.records(v1.embed_scores(zero, ridge, table).expand(n, -1), full=True)

    def snapshot(state):
        return bank_snapshot(state, readers, choices, ridge, table, zero_template, zero_embed)

    stages = {"store": snapshot(bank)}
    for name, tokens in (("d1", delay1), ("d2", delay2)):
        bank = v1.capture(web, tokens)
        stages[name] = snapshot(bank)
    stages["pre"] = stages["d2"]
    v1.report("store_and_delay", tick, batch=batch, rows=n)

    tick = perf_counter()
    # The twin's own-bank logits are also the recipient's true swapped-bank logits:
    # both see the same one-token query. Independently pack all donor interventions
    # to check this numerically before assigning exactly mirrored records.
    banks = torch.cat((bank, bank[twin], zero))
    queries = query[:1].expand(len(banks), -1).contiguous()
    web.packet_state = banks
    written = web(queries)[:, -1]
    post = web.packet_state
    require(tuple(post.shape) == tuple(banks.shape) and torch.isfinite(post).all(), "Invalid post-write banks")
    require(torch.allclose(post[n:2*n], post[:n][twin], atol=1e-5, rtol=1e-4), "Post-write donors differ")
    stages["post_write"] = snapshot(post[:n])
    w, ws, wz, write_err = branch_outputs(written, n, twin, choices)
    del written, post
    web.reset_state()
    read, after = readonly_query(web, banks, queries)
    require(torch.equal(after[:n], bank), "Read-only post bank differs from pre-query bank")
    stages["post_readonly"] = stages["pre"]
    r, rs, rz, read_err = branch_outputs(read, n, twin, choices)
    # The pinned projections have no bias, so zero-bank reads add exactly zero.
    # The packed and raw calls may differ in their floating-point batch reductions.
    zero_error = (read[-1:] - plain).abs().max().item()
    require(torch.allclose(read[-1:], plain, atol=1e-3, rtol=1e-4), "Zero read-only differs from raw query")
    del read
    v1.report("query_interventions", tick, batch=batch, max_write_donor_logit_error=write_err,
              max_readonly_donor_logit_error=read_err, max_readonly_zero_vs_untouched_error=zero_error,
              readonly_bank_exact=True)
    tick = perf_counter()
    untouched = choices.records(plain.expand(n, -1), full=True)
    context = torch.cat((history, delay1, delay2, query), dim=1)
    intact = choices.records(v1.raw_last(base, context), full=True)
    answer = torch.tensor([r["cue_id"] for r in rows])[:, None]
    oracle_input = torch.cat((context, answer, query, answer, query), dim=1)
    oracle = choices.records(v1.raw_last(base, oracle_input), full=True)
    v1.report("intact_and_answer_exposed", tick, batch=batch)
    return [dict(row, bank={name: records[i] for name, records in stages.items()},
                 native=dict(write_own=w[i], write_swapped=ws[i], write_zero=wz[i], readonly_own=r[i],
                             readonly_swapped=rs[i], readonly_zero=rz[i], untouched=untouched[i],
                             intact=intact[i], oracle=oracle[i])) for i, row in enumerate(rows)]


@torch.inference_mode()
def run(args):
    require(args.contexts_per_batch in (4, 8), "Use four or eight whole contexts per batch")
    require(args.model.is_file() and args.model.suffix.lower() == ".gguf", "Expected the local GGUF")
    receipt_path = args.out.with_name("calibration.json")
    require(args.out != receipt_path and not args.out.exists() and not receipt_path.exists(),
            "Use a fresh output destination")
    rows = read_rows(args.manifest, INPUT_SHA)
    references = read_rows(args.references, REFERENCE_SHA)
    audit_design(rows, references)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tick = perf_counter()
    base, web, ridge = v1.load_frozen(args)
    table = v1.vocabulary_embeddings(base)
    v1.report("load_and_embedding_table", tick, intraop=8, interop=1, vocab_rows=len(table))
    tick = perf_counter()
    step = args.contexts_per_batch * 4
    readers, receipt = calibrate(web, references, step)
    with receipt_path.open("x", encoding="utf-8", newline="\n") as sink:
        json.dump(receipt, sink, indent=2, allow_nan=False)
        sink.write("\n")
        sink.flush()
        os.fsync(sink.fileno())
    v1.report("reference_calibration_sealed", tick, reference_streams=len(references), domain_readers=len(readers))
    plain = v1.raw_last(base, torch.tensor([[100]]))
    with args.out.open("x", encoding="utf-8", newline="\n") as sink:
        for i in range(0, len(rows), step):
            tick = perf_counter()
            results = score_batch(base, web, readers, ridge, table, plain, rows[i:i+step], i // step)
            sink.write("".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in results))
            sink.flush()
            os.fsync(sink.fileno())
            v1.report("completed_batch", tick, batch=i // step, complete_rows=i+len(results), total_rows=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("surgery-dir", "model", "ggml-lib", "adapter", "decoder", "manifest", "references", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--contexts-per-batch", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
