"""Offline v1.8.1 correction. Reconstruct the v1.8 development endpoints from saved predictions."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "observability-v1-8"
SITES = tuple(f"L{n}.post_mlp" for n in (7, 14, 21, 28, 34, 40))
ORACLE = SITES[-1]
GROUPS = tuple(range(8))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_files(archive, manifest):
    entries = manifest["files"]
    actual = {p.relative_to(archive).as_posix() for folder in ("panels", "development")
              for p in (archive / folder).glob("*.json*")}
    require(actual == set(entries), "Missing or unexpected numerical input file")
    historical = read(archive / "development/sha256.json")
    panels = read(archive / "panels/panel_sha256.json")
    require(read(archive / "development/panel_hashes.json") == panels, "Run and panel digests differ")
    for name, entry in entries.items():
        raw = (archive / name).read_bytes()
        require(len(raw) == entry["bytes"] and sha(raw) == entry["sha256"], f"Canonical byte mismatch: {name}")
        if name.startswith("panels/") and Path(name).name in panels:
            require(sha(raw) == panels[Path(name).name], f"Panel mismatch: {name}")
        if name.startswith("development/") and Path(name).name in historical:
            original = historical[Path(name).name]
            require(entry["legacy_eol"] in ("LF", "CRLF"), "Missing historical byte convention")
            legacy = raw if entry["legacy_eol"] == "LF" else raw.replace(b"\n", b"\r\n")
            require((len(legacy), sha(legacy)) == (original["bytes"], original["sha256"]),
                    f"Historical byte mismatch: {name}")
    return len(actual)


def unique_index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in result, f"Duplicate observation {key}")
        result[key] = row
    return result


def fixed_outcome(row, target, foil):
    scores = row["candidate_logits"]
    require(len(scores) == 32 and len({int(token) for token in scores}) == 32, "Candidate count")
    best = max(scores, key=scores.get)
    require(int(best) == row["restricted_winner"], "Candidate winner differs from logits")
    if str(row["winner"]) in scores:
        require(scores[str(row["winner"])] == scores[best], "Global winner contradicts candidate scores")
    return (int(row["winner"] == target), int(int(best) == target),
            scores[str(target)] - scores[str(foil)])


def interval(values):
    arr = np.asarray(values, dtype=np.float64)
    require(arr.shape == (8,) and np.isfinite(arr).all(), "Expected eight finite context means")
    draws = np.random.default_rng(180001).integers(0, 8, size=(10000, 8))
    return {"mean": float(arr.mean()), "ci95": np.quantile(arr[draws].mean(axis=1), [.025, .975]).tolist()}


def bound_target(ctx, form_name, query):
    form = ctx["form"][form_name]
    order = form["key_order"]
    require(sorted(order) == [0, 1] and query in (0, 1), "Invalid crossed assignment")
    target = dict(zip(order, form["answers"], strict=True))[query]
    require(ctx["key_ids"][query] in ctx["queries"][query], "Queried key missing from question")
    position = order.index(query)
    history = form["histories"][position]
    require(target == history[form["value_positions"][position]] and ctx["key_ids"][query] in history,
            "Answer and key disagree with the actual stored sentence")
    return target


def crossed(ctxs, rows):
    index = unique_index(rows, ("group", "form", "query"))
    require(set(index) == set(itertools.product(GROUPS, ("A", "C"), (0, 1))), "Crossed design incomplete")
    data = []
    for group, ctx in sorted(ctxs.items()):
        hits = restricted = old_hits = wrong = 0
        gaps = []
        for form, query in itertools.product(("A", "C"), (0, 1)):
            row = index[group, form, query]
            target = bound_target(ctx, form, query)
            foil, = (v for v in ctx["values"] if v != target)
            u, r, m = fixed_outcome(row, target, foil)
            hits += u
            restricted += r
            gaps.append(m)
            old_hits += int(row["winner"] == row["true_id"])
            wrong += int(row["true_id"] != target)
        data.append({"group": group, "unrestricted_hits": hits, "restricted_hits": restricted,
                     "legacy_hits": old_hits, "mislabels": wrong, "D": sum(gaps)/4})
    result = {"groups": data, "observations": len(index), "mislabels": sum(x["mislabels"] for x in data),
              "D": interval([x["D"] for x in data])}
    for key in ("restricted_hits", "unrestricted_hits", "legacy_hits"):
        result[key] = {"count": sum(x[key] for x in data), **interval([x[key]/4 for x in data])}
    return result


def packet(ctxs, rows):
    index = unique_index(rows, ("group", "arm"))
    require(set(index) == set(itertools.product(GROUPS, ("own", "swapped", "zero"))), "Packet design incomplete")
    arms = {}
    by_group = {}
    for arm in ("own", "swapped", "zero"):
        outcomes = [fixed_outcome(index[g, arm]["prediction"], *ctxs[g]["values"]) for g in GROUPS]
        by_group[arm] = outcomes
        arms[arm] = {"full_hits": sum(x[0] for x in outcomes), "restricted_hits": sum(x[1] for x in outcomes),
                     "recipient_margin": interval([x[2] for x in outcomes])}
    contrasts = {}
    for control in ("swapped", "zero"):
        contrasts["own_minus_" + control] = {name: interval([a[i]-b[i] for a,b in
            zip(by_group["own"], by_group[control], strict=True)])
            for i,name in enumerate(("unrestricted", "restricted", "recipient_margin"))}
    return {"observations": len(index), "arms": arms, "paired": contrasts}


def causal(ctxs, raw, receipts):
    patches = unique_index((r for r in raw if r["stage"] == "patch"), ("site", "group", "arm"))
    resets = unique_index((r for r in raw if r["stage"] == "reset"), ("site", "group"))
    intact = unique_index((r for r in raw if r["stage"] == "intact"), ("group", "arm"))
    controls = unique_index(receipts, ("site", "group"))
    keys = set(itertools.product(SITES, GROUPS))
    arms = ("full", "random", "same", "wrong", "zero")
    require(set(resets) == set(controls) == keys and set(patches) == {(*k,a) for k in keys for a in arms},
            "Missing or unexpected causal observation")
    require(set(intact) == set(itertools.product(GROUPS, ("primary", "donor"))), "Intact design incomplete")
    result = {}
    for site in SITES:
        good = []
        for group in GROUPS:
            target, foil = ctxs[group]["values"]
            donor, reset = intact[group,"primary"], resets[site,group]
            rec = controls[site,group]["record"]
            def m(row):
                return fixed_outcome(row, target, foil)[2]
            full, random, same, wrong, zero = [patches[site,group,arm] for arm in arms]
            denominator = m(donor) - m(reset)
            require(rec["aligned"] and rec["denom_ok"] == (denominator > .5), "Alignment or denominator mismatch")
            if denominator <= .5:
                continue
            restore = (m(full)-m(reset))/denominator
            random_restore = (m(random)-m(reset))/denominator
            require(math.isclose(restore, rec["R"], abs_tol=1e-6) and
                    math.isclose(random_restore, rec["random_R"], abs_tol=1e-6), "Restoration disagrees with raw logits")
            flags = {"donor_match": full["winner"] == donor["winner"],
                     "random_donor_match": random["winner"] == donor["winner"],
                     "zero_donor_match": zero["winner"] == target,
                     "wrong_history_true_match": wrong["winner"] == target}
            require(all(rec[k] == v for k,v in flags.items()), "Control winner mismatch")
            # The all-vocabulary max difference is archived only as a flag. Test the available columns and winner too.
            same_changed = same["winner"] != reset["winner"] or any(abs(score-reset["candidate_logits"][key]) > .001
                                                                    for key,score in same["candidate_logits"].items())
            require(not same_changed or rec["same_history_changed"], "Same-history flag contradicts candidate logits")
            good.append((restore >= .5, flags["donor_match"], random_restore, flags["random_donor_match"],
                         rec["same_history_changed"], flags["zero_donor_match"], flags["wrong_history_true_match"]))
        n = len(good)
        totals = [sum(x) for x in zip(*good)] if n else [0]*7
        passed = n >= 6 and totals[0] >= n*.5 and totals[1] >= n*.5 and totals[2] < n*.25 and totals[3] < totals[1] and totals[4] == 0 and totals[5] <= n*.25 and totals[6] <= n*.25
        status = "PASS" if passed else "FAIL"
        if n < 6:
            status = "BLOCKED"
        elif totals[4]:
            status = "INVALID_PATCH"
        elif passed and site == ORACLE:
            status = "ORACLE_ONLY"
        result[site] = {"status": status, "scored": n, "restored": totals[0], "donor_hits": totals[1],
                        "random_mean_R": totals[2]/n if n else None, "random_donor_hits": totals[3]}
    return result


def work_counts(ctxs, raw):
    row_count = Counter(r["stage"] for r in raw)
    require(row_count == {"intact":16, "wiring":8, "reset":48, "patch":240, "crossed_intact":32, "packet":16},
            "Unexpected prediction coverage")
    counted, positions = 0, 0
    for row in raw:
        stage = row["stage"]
        ctx = ctxs[row["group"]]
        if stage == "packet":
            continue
        if stage == "intact":
            tag = "single" if row["arm"] == "primary" else "single_donor"
            length = len(ctx["form"][tag]["histories"][0]) + len(ctx["queries"][0])
        elif stage == "crossed_intact":
            length = sum(map(len,ctx["form"][row["form"]]["histories"])) + len(ctx["queries"][row["query"]])
        else:
            length = len(ctx["position_prefix"]) + len(ctx["queries"][0])
        counted += 1
        positions += length
    packet_positions = sum(sum(len(ctx["form"][t]["histories"][0]) for t in ("single","single_donor"))
                           + 3*len(ctx["queries"][0]) for ctx in ctxs.values())
    return {"native_forwards":counted, "native_positions":positions, "packet_forwards":len(ctxs)*5,
            "packet_positions":packet_positions, "total_forwards":counted+len(ctxs)*5,
            "total_positions":positions+packet_positions}


def derive_decision(intact_rate, wiring, sites):
    if intact_rate < .8:
        return {"status":"HOLD","failure":"intact_single_fact_below_80"}
    if not wiring:
        return {"status":"HOLD","failure":"final_norm_wiring"}
    if not any(sites[key]["status"] == "PASS" for key in SITES if key != ORACLE):
        return {"status":"HOLD","failure":"no_qualifying_causal_site"}
    # This verifier covers an archive with no bridge observations.
    return {"status":"BLOCKED","failure":"bridge_evidence_required"}


def recount(archive=ARCHIVE):
    manifest = read(HERE/"canonical_sha256.json")
    files = verify_files(archive, manifest)
    p = read(archive/"panels/dev.json")
    ctxs = {c["context_id"]:c for c in p["contexts"]}
    require(set(ctxs) == set(GROUPS) and len(p["contexts"]) == 8, "Wrong context identities")
    folder = archive/"development"
    raw = lines(folder/"predictions.jsonl")
    primary = [r for r in raw if r["stage"] == "intact"]
    competence = [fixed_outcome(r, *ctxs[r["group"]]["values"][::1 if r["arm"]=="primary" else -1])[0] for r in primary]
    require(all(r["head_agree"] for r in primary), "Failed recorded head agreement")
    wiring = unique_index((r for r in raw if r["stage"] == "wiring"), ("group",))
    require(set(wiring) == {(i,) for i in GROUPS}, "Wiring observations incomplete")
    wiring_ok = all(x["ok"] for x in wiring.values())
    sites = causal(ctxs, raw, lines(folder/"causal.jsonl"))
    decision = derive_decision(sum(competence)/len(competence), wiring_ok, sites)
    legacy = read(folder/"decision.json")
    require(decision == {k:legacy[k] for k in decision}, "Decision derived from observations disagrees with archive")
    c = crossed(ctxs, [r for r in raw if r["stage"] == "crossed_intact"])
    crossed_old = read(folder/"crossed.json")
    require(c["legacy_hits"]["mean"] == crossed_old["accuracy"]["mean"] and
            np.allclose([c["D"]["mean"], *c["D"]["ci95"]], [crossed_old["D"]["mean"],*crossed_old["D"]["ci95"]]),
            "Historical crossed statistic mismatch")
    counts = work_counts(ctxs,raw)
    require(counts["native_forwards"] == legacy["work"]["forwards"] and counts["native_positions"] == legacy["work"]["prompt_token_positions"], "Historical counter mismatch")
    return {"decision":decision,"intact_single":{"hits":sum(competence),"trials":len(competence)},
            "recorded_wiring_passes":sum(x["ok"] for x in wiring.values()),"causal_sites":sites,
            "crossed_intact":c,"packet_fixed_recipient":packet(ctxs,lines(folder/"packet.jsonl")),
            "resources":{**counts,"reported_wall_seconds":legacy["wall_seconds"],"peak_memory_bytes":None},
            "verified_canonical_files":files}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,help="Optional, fresh JSON destination")
    args = ap.parse_args()
    report = recount()
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(report,handle,indent=2,allow_nan=False)
            handle.write("\n")
    else:
        require(report == read(HERE/"corrected_summary.json"), "Corrected summary differs from independent recount")
        print(f"Verified {report['verified_canonical_files']} canonical files. {report['decision']['status']}: {report['decision']['failure']}")


if __name__ == "__main__":
    main()
