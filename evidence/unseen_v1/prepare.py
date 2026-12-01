"""Prepare the two fixed unseen-cue replicates before scoring."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random


CELLS = list(product((1, 2), (0, 2), (0, 1)))
KEY_POS = list(product((100, 101), (0, 1)))
DESIGN = {
    "A": (20261221, 256, 1024, (1, 0, 0)),
    "B": (20261222, 512, 1536, (2, 2, 1)),
}


def prior_domains(paths):
    cues, fillers, files = set(), set(), {}
    for name, path in paths.items():
        data = path.read_bytes()
        lines = data.splitlines()
        if not lines:
            raise ValueError(f"Empty prior manifest {name}.")
        for line in lines:
            row = json.loads(line)
            cues.add(row["cue_id"])
            fillers.update(row["filler_ids"])
        files[name] = {"rows": len(lines), "sha256": sha256(data).hexdigest()}
    if cues != set(range(32)) or not fillers <= set(range(32, 64)):
        raise ValueError("The earlier cue and filler domains differ from the study design.")
    return cues, fillers, files


def replicate(name, offset):
    seed, cue_start, neutral_start, extra = DESIGN[name]
    rng = random.Random(seed)
    candidates = list(range(cue_start, cue_start + 32))
    neutral = list(range(neutral_start, neutral_start + 512))
    rng.shuffle(neutral)

    # Pair within two even-length rounds to keep both twin cues distinct.
    pairs = []
    for n in (32, 18):
        order = rng.sample(candidates, n)
        pairs.extend(zip(order[::2], order[1::2]))
    rng.shuffle(pairs)

    # A three-pair cell omits one joint key/position combination. Rotating
    # which one is missing balances both marginals across the replicate.
    omissions = KEY_POS + rng.sample(KEY_POS, 3)
    rng.shuffle(omissions)
    plan = []
    for cell in CELLS:
        choices = KEY_POS.copy()
        if cell != extra:
            choices.remove(omissions.pop())
        plan.extend((cell, key, pos) for key, pos in choices)
    rng.shuffle(plan)

    rows, contexts = [], set()
    for i, ((cell, key, pos), twin_cues) in enumerate(zip(plan, pairs, strict=True)):
        facts, distractors, delay_chunks = cell
        tail = [neutral.pop() for _ in range(distractors)]
        delay = [neutral.pop() for _ in range(4 * delay_chunks)]
        replacement = [neutral.pop(), neutral.pop()] if facts == 1 else []
        others = [None] if facts == 1 else rng.sample(
            [value for value in candidates if value not in twin_cues], len(candidates) - 2)
        for other in others:
            second = replacement if facts == 1 else [201 - key, other]
            masked = ([key, None] + second if pos == 0 else second + [key, None]) + tail
            context = (key, tuple(masked), tuple(delay))
            if context not in contexts:
                break
        else:
            raise ValueError("Could not form a unique twin context.")
        contexts.add(context)
        pair = offset + i
        for lane, cue in enumerate(twin_cues):
            history = masked.copy()
            history[2 * pos + 1] = cue
            rows.append(dict(pair_id=pair, trial_id=2 * pair + lane, replicate=name,
                             cue_id=cue, donor_trial_id=2 * pair + 1 - lane,
                             fact_count=facts, distractor_count=distractors, delay_chunks=delay_chunks,
                             target_position=pos, other_cue_id=other, history=history,
                             delay=delay, query=[key]))
    return rows


def audit(rows, name):
    seed, start, neutral, extra = DESIGN[name]
    cues = Counter(r["cue_id"] for r in rows)
    if set(cues) != set(range(start, start + 32)) or Counter(cues.values()) != {1: 14, 2: 18}:
        raise ValueError("Unexpected cue balance.")
    contexts, used, cells = set(), set(), {cell: Counter() for cell in CELLS}
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        pos = left["target_position"]
        index = 2 * pos + 1
        differing = [k for k in left if left[k] != right[k]]
        if set(differing) != {"trial_id", "donor_trial_id", "cue_id", "history"}:
            raise ValueError("Twin conditions differ.")
        facts, distractors, delay_chunks = cell = tuple(left[k] for k in
            ("fact_count", "distractor_count", "delay_chunks"))
        if left["trial_id"] != right["donor_trial_id"] or right["trial_id"] != left["donor_trial_id"]:
            raise ValueError("Incorrect donor mapping.")
        key, = left["query"]
        cells[cell][(key, pos)] += 1
        for row in (left, right):
            history, cue = row["history"], row["cue_id"]
            if (len(history) != 4 + distractors or len(row["delay"]) != 4 * delay_chunks
                    or history[2 * pos:index + 1] != [key, cue] or history.count(cue) != 1
                    or any(v in cues for v in row["delay"]) or key not in (100, 101)):
                raise ValueError("Incorrect target placement or chunk size.")
            other = row["other_cue_id"]
            second = history[2 * (1-pos):2 * (1-pos)+2]
            neutral_tokens = history[4:] + row["delay"]
            if facts == 1:
                if other is not None:
                    raise ValueError("Unexpected second fact.")
                neutral_tokens += second
            elif second != [201-key, other] or other not in cues or other in (left["cue_id"], right["cue_id"]):
                raise ValueError("Incorrect distractor fact.")
            if any(v not in range(neutral, neutral + 512) for v in neutral_tokens):
                raise ValueError("Neutral token outside its replicate.")
            used.update(history + row["delay"] + row["query"])
        if [j for j, (a,b) in enumerate(zip(left["history"], right["history"])) if a != b] != [index]:
            raise ValueError("Twin histories must differ only at their target value.")
        masked = tuple(None if j == index else v for j, v in enumerate(left["history"]))
        contexts.add((masked, tuple(left["delay"]), key))
    if len(contexts) != 25:
        raise ValueError("Duplicate context.")
    cell_counts = []
    for (facts, distractors, delay), counts in cells.items():
        cell = (facts, distractors, delay)
        if sum(counts.values()) != 3 + (cell == extra) or max(counts.values()) != 1:
            raise ValueError("Unexpected cell size or joint key/position balance.")
        cell_counts.append(dict(fact_count=facts, distractor_count=distractors, delay_chunks=delay,
                                pairs=sum(counts.values()), key_position_order_counts=[counts[x] for x in KEY_POS]))
    summary = dict(seed=seed, pairs=25, streams=len(rows), unique_masked_contexts=len(contexts),
                   cue_domain=[start, start+31], neutral_domain=[neutral, neutral+511],
                   cue_counts_in_id_order=[cues[v] for v in sorted(cues)], cells=cell_counts)
    return summary, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--probe-manifest", type=Path, required=True, help="Prior train/test stream inputs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    dest, receipt = args.out / "inputs.jsonl", args.out / "inputs-receipt.json"
    if dest.exists() or receipt.exists():
        raise FileExistsError("Use an empty destination to preserve existing evidence.")
    paths = {"native_detached": args.evidence / "recall-detached.jsonl",
             "native_crossgrad": args.evidence / "recall-crossgrad.jsonl",
             "old_probe_train_test": args.probe_manifest, "matched": args.evidence / "matched" / "inputs.jsonl"}
    old_cues, old_fillers, files = prior_domains(paths)
    rows, summaries, tokens = [], {}, {}
    for name in DESIGN:
        panel = replicate(name, len(rows) // 2)
        summaries[name], tokens[name] = audit(panel, name)
        rows.extend(panel)
    overlap = tokens["A"] & tokens["B"]
    old_overlap = (tokens["A"] | tokens["B"]) & set(range(64))
    if overlap != {100, 101} or old_overlap or [r["trial_id"] for r in rows] != list(range(100)):
        raise ValueError("Input domain or row identity checks failed.")
    data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    result = dict(inputs_sha256=sha256(data).hexdigest(), replicates=summaries, total_pairs=50,
                  total_streams=len(rows), key_position_order=KEY_POS, shared_token_ids=sorted(overlap),
                  prior_files=files, prior_observed_cue_ids=sorted(old_cues), prior_observed_filler_ids=sorted(old_fillers),
                  prior_domain=[0,63], prior_domain_overlap=sorted(old_overlap),
                  audit_unit="Each pair context masks only its target value and retains its query and delay.")
    args.out.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        out.write(data)
    with receipt.open("xb") as out:
        out.write((json.dumps(result, indent=2) + "\n").encode())
    print(result["inputs_sha256"])


if __name__ == "__main__":
    main()
