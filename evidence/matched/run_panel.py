"""Score one pinned, 100-stream matched panel with the archived frozen readouts."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

# Set vendor thread limits before loading NumPy or torch in the standalone process.
for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "8"

import numpy as np
import torch


MODEL_SHA = "671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7"
GGML_SHA = "645538131f61107314a1fb38ee43b392ce76a16d1a6811f065b693c9552d8e18"
ADAPTER_SHA = "c63c3d5aa72f6f6dc964585b8876d6024cab8b4c44eb1cb045f8b40477378cc9"
DECODER_SHA = "f04fd76bf335d734678a3a17c621665acd47a34b37dd3c87947a507b8343cf25"
SOURCE_SHA = {
    "surgery.py": "f7d106faf108452bfa85f99dea708baab9391e1154efb8c633b5a067eb0fb608",
    "qwen_gguf.py": "1b0abdfb2ea6dac48cdc2e029bf51fef648da41d7c3e0e62b1b0670c8832fc59",
    "gguf_weights.py": "2b2738bbf87f8fb646bea0cde1f764b086f4cc9e6000f3ace91710d78387239f",
}
BANK_SHAPE = (64, 2048)
CLASSES = 32
PAIRS = 50


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path, expected, name):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    require(actual == expected, f"{name} SHA-256 mismatch")


def read_manifest(path, expected_sha):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected_sha, "Manifest SHA-256 mismatch")
    rows = [json.loads(line) for line in payload.splitlines()]
    require(len(rows) == 2 * PAIRS, "Expected exactly 50 complete twin pairs")
    keys = {"pair_id", "lane_id", "trial_id", "cue_id", "donor_cue_id", "donor_trial_id", "filler_ids"}
    prefixes = set()
    for i, row in enumerate(rows):
        require(set(row) == keys and all(type(row[k]) is int for k in keys - {"filler_ids"}),
                "Invalid manifest fields")
        pair, lane = divmod(i, 2)
        require((row["pair_id"], row["lane_id"], row["trial_id"]) == (pair, lane, i),
                "Unexpected pair or row order")
        require(row["cue_id"] in range(CLASSES), "Invalid cue ID")
        fillers = row["filler_ids"]
        require(isinstance(fillers, list) and len(fillers) == 4 and
                all(type(t) is int and t in range(33, 64, 2) for t in fillers),
                "Expected four held-out odd distractor IDs")
        donor = rows[i ^ 1]
        require(row["donor_trial_id"] == (i ^ 1) and row["donor_cue_id"] == donor["cue_id"] and
                donor["cue_id"] != row["cue_id"] and fillers == donor["filler_ids"],
                "Invalid reciprocal donors or mismatched distractors")
        prefixes.add(tuple(fillers[:3]))
    require(len(prefixes) == PAIRS, "A distractor triple was reused across pairs")
    freq = Counter(row["cue_id"] for row in rows)
    counts = [freq[cue] for cue in range(CLASSES)]
    require(max(counts) - min(counts) <= 1, "Unbalanced cue panel")
    return rows


def load_ridge(path):
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == {"bank_shape", "weight", "bias"}, "Unexpected ridge archive fields")
        require(tuple(saved["bank_shape"]) == BANK_SHAPE, "Unexpected ridge bank dimensions")
        weight, bias = saved["weight"], saved["bias"]
    require(weight.shape == (BANK_SHAPE[0] * BANK_SHAPE[1], CLASSES) and bias.shape == (CLASSES,),
            "Unexpected ridge coefficient dimensions")
    for array in (weight, bias):
        require(array.dtype == np.float64 and np.isfinite(array).all(), "Invalid ridge coefficients")
        array.setflags(write=False)
    return weight, bias


def read_cues_from_banks(banks, weight, bias):
    """Predict one cue per committed bank using the archived affine readout; no labels or query."""
    require(banks.ndim == 3 and tuple(banks.shape[1:]) == BANK_SHAPE and
            banks.dtype == torch.float32 and not banks.requires_grad and torch.isfinite(banks).all(),
            "Invalid committed bank tensor")
    features = banks.detach().cpu().contiguous().numpy().reshape(len(banks), -1, order="C").astype(np.float64)
    scores = features @ weight + bias
    require(np.isfinite(scores).all(), "Nonfinite external scores")
    return scores.argmax(axis=1).tolist()  # first (lowest cue ID) on a tie


def native_predictions(logits, batch, vocab):
    require(tuple(logits.shape) == (batch, vocab) and vocab >= CLASSES and torch.isfinite(logits).all(),
            "Nonfinite or incomplete native scores")
    candidates = logits[:, :CLASSES].argmax(dim=1).tolist()
    full = logits.argmax(dim=1).tolist()
    return [{"cue_prediction": cue, "full_prediction": token} for cue, token in zip(candidates, full, strict=True)]


@torch.inference_mode()
def score_batch(base, web, mean, weight, bias, rows):
    n = len(rows)
    twin = torch.arange(n) ^ 1
    history = torch.tensor([[row["cue_id"], *row["filler_ids"][:3]] for row in rows])
    query = torch.tensor([[row["filler_ids"][3]] for row in rows])
    require(torch.equal(query[twin], query), "Twin queries must match")
    vocab = base.get_input_embeddings().num_embeddings

    # Capture both banks before presenting the query. Only the history contains the cue.
    # Block = frozen Qwen layers. Packet = state in the learned interior.
    web.reset_state()
    web(history)
    bank = web.packet_state
    require(bank is not None and bank.shape[0] == n, "Missing pre-query banks")
    donor_bank = bank.index_select(0, twin)
    external = read_cues_from_banks(bank, weight, bias)

    # The native reader sees the identical query with either recipient's or donor's bank.
    # The pinned Surgery passes use_cache=False on each forward. Its outgoing bank is discarded.
    web.packet_state = torch.cat((bank, donor_bank))
    both = web(torch.cat((query, query)))[:, -1]
    native = native_predictions(both, 2 * n, vocab)
    own, swapped = native[:n], native[n:]
    require(torch.allclose(both[:n][twin], both[n:], rtol=1e-4, atol=1e-3) and
            all(swapped[i] == own[i ^ 1] for i in range(n)), "Native donor mirror mismatch")
    web.reset_state()

    # With no history cache or packet, controls receive identical inputs within a twin.
    shared_query = query[::2]
    raw = base(input_ids=shared_query, use_cache=False).logits[:, -1]
    untouched = native_predictions(raw, len(shared_query), vocab)
    mean.reset_state()
    pooled = native_predictions(mean(shared_query)[:, -1], len(shared_query), vocab)
    return [
        dict(row, scores={
            "native_correct": own[i],
            "native_swapped": swapped[i],
            "untouched": untouched[i // 2],
            "mean": pooled[i // 2],
            "external_correct": {"cue_prediction": external[i]},
            "external_swapped": {"cue_prediction": external[i ^ 1]},
        })
        for i, row in enumerate(rows)
    ]


@torch.inference_mode()
def run(args):
    require(not args.out.exists(), "Output file already exists")
    require(1 <= args.pairs_per_batch <= 10, "Use 1 to 10 pairs per batch")
    require(args.model.suffix.lower() == ".gguf" and args.model.is_file(), "Expected a local GGUF file")
    rows = read_manifest(args.manifest, args.manifest_sha256.lower())
    directory = args.surgery_dir.resolve(strict=True)
    for name, digest in SOURCE_SHA.items():
        verify_file(directory / name, digest, name)
    for path, digest, name in ((args.decoder, DECODER_SHA, "ridge"), (args.adapter, ADAPTER_SHA, "adapter"),
                               (args.ggml_lib, GGML_SHA, "ggml"), (args.model, MODEL_SHA, "GGUF")):
        verify_file(path, digest, name)
    weight, bias = load_ridge(args.decoder)

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(directory))
    from surgery import Surgery, load_local

    # Exclusive creation also handles a competing attempt after the initial existence check.
    with args.out.open("x", encoding="utf-8", newline="\n") as sink:
        base = load_local(args.model.resolve(), ggml_lib=args.ggml_lib.resolve()).eval().requires_grad_(False)
        web = Surgery(base, packets=64, top_k=4, temperature=5.0)
        saved = torch.load(args.adapter, map_location="cpu", weights_only=True)
        web.splices.load_state_dict(saved["splices"], strict=True)
        require(tuple(saved["initial_packets"].shape) == BANK_SHAPE, "Unexpected saved bank shape")
        web.initial_packets.copy_(saved["initial_packets"])
        del saved
        web.eval().requires_grad_(False)
        mean = Surgery(base, mode="mean").eval().requires_grad_(False)
        for model in (base, web, mean):
            require(not any(p.requires_grad for p in model.parameters()) and
                    not any(m.training for m in model.modules()), "Model must be frozen and in eval mode")

        step = 2 * args.pairs_per_batch
        for start in range(0, len(rows), step):
            batch = score_batch(base, web, mean, weight, bias, rows[start:start + step])
            sink.write("".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in batch))
            sink.flush()
            os.fsync(sink.fileno())
            print(json.dumps({"complete_rows": start + len(batch), "total_rows": len(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("surgery-dir", "model", "ggml-lib", "adapter", "decoder", "manifest", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True, help="Digest of the precommitted input panel")
    parser.add_argument("--pairs-per-batch", type=int, default=10)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
