"""Independently reconstruct sealed v2.4 decisions from numerical receipts (NumPy only)."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from paths24 import HERE
from verify23 import V22_HASHES, check_extension, compare_tables, old, prev, reference_comparison

ARMS = ("A", "B_direct", "C_direct", "B_gate", "C_gate")
SEEDS = (201, 202)
LABELS = {f"{arm}.{seed}" for arm in ARMS for seed in SEEDS}
FIXED = ("fact_step", "alphas", "betas", "local_scales", "later_abs_overlap_target_key",
         "abs_overlap_query", "ridge")


def provenance(folder, summary):
    selection_path = folder.parent/"fit/selection.json"
    selection = old.read(selection_path)
    chosen = selection["selected_arm"]
    old.must(selection["ready_for_seal"] and chosen == summary["selected_arm"] and chosen in ARMS,
             "Unknown or unfrozen selection")
    all_models = selection["all_checkpoints"]
    old.must(set(all_models) == set(summary["provenance"]) == LABELS, "Wrong sealed arm set")
    freeze = old.read(folder.parent/"freeze.json")
    old.must(freeze["selection_sha256"] == old.sha(selection_path) and freeze["selected_arm"] == chosen,
             "Changed public selection")
    old.same(freeze["all_checkpoints"], all_models, "Published checkpoints")
    old.same(selection["checkpoints"], {str(s): all_models[f"{chosen}.{s}"] for s in SEEDS}, "Selected pair")
    for label, receipt in summary["provenance"].items():
        seed = label.split(".")[1]
        old.must(receipt["sha256"] == all_models[label]["sha256"] and
                 receipt["source_sha256"] == V22_HASHES[seed], "Model or inherited source changed")
    return chosen


def check_storage_pair(table, complete):
    for arms in table.values():
        old.must(not complete or set(arms) == set(ARMS), "Missing paired storage lane")
        old.must(len({row[0] for row in arms.values()}) == 1, "Writer addresses or inverse covariances differ")
        for family in ("B", "C"):
            direct, gate = family+"_direct", family+"_gate"
            if direct in arms and gate in arms:
                old.must(arms[direct][1] == arms[gate][1], "Gate changed same-encoder storage")


def raw_lanes(raw, books, complete):
    cells, refs = defaultdict(dict), defaultdict(dict)
    language = defaultdict(lambda: defaultdict(dict))
    storage, baseline, timing = defaultdict(dict), {}, {}
    for row in old.iter_rows(raw):
        kind, split = row["type"], row["split"]
        book, groups = books[split]
        if kind == "language":
            label, index, bank = row["model"], row["item"], row["bank"]
            old.must(label in LABELS and row["tag"] == "sealed", "Unregistered language observation")
            prev.insert(language[split, label][bank], index, prev.language_item(row, book))
            native = tuple(row[k] for k in ("target", "base_target_logit", "base_log_partition", "base_winner"))
            old.must(baseline.setdefault((split, index, "prompt"), native) == native, "Different native references")
            continue
        ident = f"{row['facts']}/{row['delay']}/{row['interference']}"
        old.must(ident in prev.CONDITIONS, "Unregistered condition")
        if kind in ("timing", "reference_timing"):
            budget = row["state_bytes"] if kind == "timing" else row["replay_budget_bytes"]
            old.must(math.isfinite(row["seconds"]) and row["seconds"] >= 0 and budget == 523280, "Invalid timing")
            if kind == "timing":
                label = row["model"]
                old.must(label in LABELS and row["tag"] == "sealed", "Unknown read timing")
                n = len(groups)
            else:
                label = row["method"]
                old.must(label in ("intact", "replay") and 0 < row["unique_inputs"] <= row["trials"],
                         "Unknown reference timing")
                n = 4 if row["delay"] else 12
                payload = []
                for group in list(groups.values())[:n]:
                    for assignment in ("0", "1"):
                        history = group["facts"][assignment][:row["facts"]]
                        if row["delay"]:
                            history = history + group[row["interference"]][:row["delay"]]
                        size = 523280 if label == "replay" else 4*sum(map(len, history))
                        payload.extend([size]*row["facts"])
                old.must(row["per_request_payload_bytes"] == payload, "Reference payload size")
            old.must(row["trials"] == n * 2 * row["facts"], "Timing lane count")
            prev.insert(timing, (kind, split, ident, label), row["trials"])
            continue
        old.must(kind in ("trial", "reference"), "Unknown row type")
        lane = (row["group"], row["assignment"], row["query"])
        old.must(lane[0] in groups and all(x["vocab_size"] == 248320 for x in row["scores"].values()),
                 "Unknown context or vocabulary")
        observed = prev.compact(row, groups[lane[0]])
        if kind == "reference":
            restricted = {m: int(s["restricted_winner"] == row["target"]) for m, s in row["scores"].items()}
            prev.insert(refs[split, ident], lane, (observed, restricted))
            continue
        label = row["model"]
        arm, seed = label.split(".")
        old.must(label in LABELS and row["tag"] == "sealed" and row["readout"] == arm,
                 "Unknown model, reader or stage")
        old.must(isinstance(row["alignment"], dict) and row["alignment"].get("token") == row["target"],
                 "Missing or misassigned alignment measurement")
        prev.insert(cells[split, ident, label], lane, observed)
        stored = row["storage"]
        fixed = {key: stored[key] for key in FIXED}
        prev.insert(storage[split, ident, seed, lane], arm, (prev.hashed(fixed), prev.hashed(stored)))
        base = prev.hashed(row["scores"]["none"])
        old.must(baseline.setdefault((split, ident, lane), base) == base, "Different paired reset score")
    check_storage_pair(storage, complete)
    timings = Counter(k[0] for k in timing)
    if complete:
        old.must(timings == {"timing": 280, "reference_timing": 56}, "Missing timing rows")
    return cells, refs, language, dict(timings), sum(len(v) == len(ARMS) for v in storage.values())


def recount_references(folder, split, groups, panel, refs):
    matched = {}
    for ident, counts in panel["references"].items():
        n, d, _ = ident.split("/")
        limit = 4 if int(d) else 12
        observations = refs[split, ident]
        expected = {(g, a, q) for g in list(groups)[:limit] for a in (0, 1) for q in range(int(n))}
        old.must(set(observations) == expected, "Reference coverage")
        rebuilt = {method: {"n": len(expected), "hits": sum(r[0][method] for r in observations.values()),
                            "restricted_hits": sum(r[1][method] for r in observations.values())}
                   for method in ("intact", "replay")}
        old.same(counts, rebuilt, "Reference outcomes")
        old.same(old.read(folder/"cells"/(split+"_ref_"+ident.replace("/", "_")+".json")), counts, "Reference file")
        matched[ident] = {key: value[0] for key, value in observations.items()}
    return matched


def contrasts(by_label, cells, split, ident, seed):
    comparison, joint = {}, {}
    for earlier, later in combinations(ARMS, 2):
        name = f"{later}-{earlier}"
        a, b = f"{later}.{seed}", f"{earlier}.{seed}"
        left, right = by_label[a], by_label[b]
        old.must(left["groups"] == right["groups"], "Unpaired contrast")
        comparison[name] = {key: old.interval(np.subtract(left[metric], right[metric]))
                            for key, metric in (("full", "group_full"), ("nll", "group_nll"),
                                                ("full_margin", "group_margin"))}
        if ident.startswith("2/"):
            joint[name] = compare_tables(cells[split, ident, a], cells[split, ident, b])
    return comparison, joint


def replay_panel(folder, split, groups, panel, selected, cells, refs, language, complete):
    keys = set(panel["cells"])
    old.must(keys <= set(prev.CONDITIONS) and (not complete or keys == set(prev.CONDITIONS)), "Incomplete panel")
    old.must(set(panel["contrasts"]) == keys, "Missing or extra paired statistics")
    table, langs = {}, {}
    details = {"reference_counts": panel["references"], "joint_contrasts": {}, "arms": {}}
    references = recount_references(folder, split, groups, panel, refs)
    if "language" in panel:
        old.must(set(panel["language"]) == LABELS, "Missing language arms")
        for label in sorted(LABELS):
            langs[label] = prev.rebuild_language(language[split, label])
        old.same(panel["language"], langs, "Recounted language outcomes")
        old.same(old.read(folder/"cells"/(split+"_language.json")), langs, "Separate language file")
    if complete:
        old.must(set(references) == keys and set(langs) == LABELS, "Missing reference or language results")
    for ident in sorted(keys):
        recorded = panel["cells"][ident]
        old.must(set(recorded) == LABELS, "Missing reader")
        old.same(old.read(folder/"cells"/(split+"_"+ident.replace("/", "_")+".json")), recorded,
                 "Separate cell file")
        table[ident] = {}
        n = int(ident.split("/")[0])
        for label in sorted(LABELS):
            rows = cells[split, ident, label]
            cell = old.rebuild_cell(rows)
            old.must(len(rows) == len(groups)*2*n and set(cell["groups"]) == set(groups), "Missing native lanes")
            old.same(recorded[label], cell, "Independent cell "+split+"/"+ident+"/"+label)
            table[ident][label] = cell
        details["joint_contrasts"][ident] = {}
        paired = {}
        for seed in SEEDS:
            delta, joint = contrasts(table[ident], cells, split, ident, seed)
            paired[str(seed)] = delta
            details["joint_contrasts"][ident][str(seed)] = joint
        old.same(panel["contrasts"][ident], paired, "Independent paired contrasts")

    decisions = {}
    for arm in ARMS:
        decisions[arm], details["arms"][arm] = {}, {}
        for seed in SEEDS:
            label = f"{arm}.{seed}"
            flags, counts, reference = {}, {}, {}
            for ident in sorted(keys):
                own = table[ident][label]
                rows = cells[split, ident, label]
                counts[ident] = prev.joint_table(rows)
                if ident.startswith("2/"):
                    old.same(counts[ident]["correct"]["full"]["joint_interval"], own["joint"], "Both-key gate")
                if ident in references:
                    reference[ident] = reference_comparison(rows, references[ident])
                ns, ds, _ = ident.split("/")
                now = f"{ns}/0/immediate"
                if now in keys:
                    flags[ident] = prev.gate(own, table[now][label], int(ns), int(ds))
            if complete:
                passed = langs[label]["pass"] and all(v["pass"] for v in flags.values())
                decisions[arm][str(seed)] = {"cells": flags, "language_pass": langs[label]["pass"], "pass": passed}
            details["arms"][arm][str(seed)] = {"counts": counts, "matched_reference": reference,
                                                "language": langs.get(label)}
    if complete:
        old.same(panel["arm_gates"], decisions, "All-arm decisions")
        old.same(panel["gates"], decisions[selected], "Selection decision")
    return details, {s: row["pass"] for s, row in decisions[selected].items()}


def extension_replay(folder, status, books):
    """Reconstruct the conditional extension decision from grouped free-running outputs."""
    replay = check_extension(folder, status, books)
    summary = old.read(folder/"extension.json")
    if replay["status"] == "blocked":
        old.must(summary["primary_status"] == status, "Extension decision cites wrong primary result")
    if replay["status"] == "complete":
        contrasts = {case: {bank: delta["correct_minus_"+bank] for bank in ("swapped", "zero")}
                     for case, delta in replay["contrasts"].items()}
        old.same(summary["contrasts"], contrasts, "Free-running paired contrasts")
        qualified = all(replay["hits"][case+"/correct"] >= .8*16 and
                        all(delta[bank]["ci95"][0] > 0 for bank in ("swapped", "zero"))
                        for case, delta in contrasts.items())
        old.must(summary["qualified"] is qualified, "Free-running qualification mismatch")
        replay["qualified"] = qualified
    return replay


def recount(folder, panels):
    folder, panels = Path(folder), Path(panels)
    summary = old.read(folder/"summary.json")
    raw = folder/"qualification.jsonl.gz"
    checksum = old.sha(raw)
    old.must(checksum == summary["raw_sha256"], "Native archive digest")
    old.must(summary["status"] in ("FULL", "HOLD", "INCOMPLETE"), "Unknown decision")
    complete = summary["status"] != "INCOMPLETE"
    old.check_reset(summary["reset_receipt"])
    old.same(old.read(folder/"reset.json"), summary["reset_receipt"], "Separate reset receipt")
    selected = provenance(folder, summary)
    catalogue = prev.separate_books(panels, ("train", "dev", "A", "B"))
    books = {s: catalogue[s] for s in ("A", "B")}
    old.must(set(summary["panels"]) == set(books) and all(len(g) == 24 for _, g in books.values()),
             "Wrong holdout coverage")
    cells, refs, language, timings, matched = raw_lanes(raw, books, complete)
    details, passed = {}, {}
    for split, (_, groups) in books.items():
        details[split], passed[split] = replay_panel(folder, split, groups, summary["panels"][split],
                                                    selected, cells, refs, language, complete)
    if complete:
        expected = "FULL" if all(v for by_seed in passed.values() for v in by_seed.values()) else "HOLD"
        old.must(summary["status"] == expected and all(summary["cache_parity_batches"][s] > 0 for s in books),
                 "Primary decision or cache parity")
        old.must(matched == 4032 and len(refs) == 28, "Incomplete matched control coverage")
    old.must(summary["runtime_resources"]["frozen_parameters_requiring_grad"] == 0, "Unfrozen model")
    return {"decision": summary["status"], "raw_sha256": checksum, "selected_arm": selected,
            "panels": passed, "native_cells": len(cells), "native_rows": sum(map(len, cells.values())),
            "reference_rows": sum(map(len, refs.values())),
            "language_rows": sum(len(v) for banks in language.values() for v in banks.values()),
            "matched_storage_lanes": matched, "timings": timings, "details": details,
            "extension": extension_replay(folder, summary["status"], books),
            "limits": "Full-vocabulary winners, strongest rivals, ranks and partitions are forward-time receipts. "
                      "Paired intervals resample complete twin contexts separately within each panel and seed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--panels", type=Path, default=HERE/"panels")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = recount(options.archive, options.panels)
    if options.output:
        with options.output.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("details", "extension")}, allow_nan=False))
