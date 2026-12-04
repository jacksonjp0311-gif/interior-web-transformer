"""Recount v3.3 from public receipts with Python and NumPy, without Qwen or PyTorch."""
import argparse
import hashlib
import json
import math
import re
import subprocess

import books33
import historical33
from paths33 import HERE, V21, V22, V24, V25, V26, V30
from audit26 import lines, require
from verify33 import ARMS, audit, check_force, read

BASE = "4709b4d"
ROOT = HERE.parents[1]
PKG = HERE.relative_to(ROOT).as_posix()
RESULTS = HERE / "results"
D = RESULTS / "seal"
SEEDS = (201, 202)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode().strip()


def check_history(reg):
    """Only --history needs a complete checkout. All other checks work offline."""
    require(git("rev-parse", reg+"^") == git("rev-parse", BASE+"^{commit}"), "Changed study parent")
    git("merge-base", "--is-ancestor", reg, "HEAD")
    fixed = git("ls-tree", "-r", "--name-only", reg, "--", PKG).splitlines()
    require(PKG+"/PREREGISTRATION.md" in fixed and PKG+"/run33.py" in fixed
            and not git("diff", "--name-only", reg, "--", *fixed), "Changed preregistration")
    require(all(name.startswith(PKG+"/") or name in ("README.md", "STUDY_REVIEW.md", "WHITEPAPER.md")
                for name in git("diff", "--name-only", BASE, "--").splitlines()), "Changed historical file")


def check_books(freeze):
    panels = HERE / "panels"
    expected = {s+".json": sha(panels/(s+".json")) for s in books33.SEEDS}
    require(expected == read(panels/"sha256.json") == freeze["panel_hashes"], "Panel hash drift")
    # Verify the inherited material used to fit and select, independently of the
    # new evaluation panel manifest. The historical replay checks older results.
    inherited = read(V30/"panels/sha256.json")
    for split in ("train", "dev"):
        name = split+".json"
        require(sha(V30/"panels"/name) == inherited[name], "Fit or development book drift")
    known = {tuple(row["ids"][:-1]) for book in books33.earlier() for row in book.get("language", [])}
    books = [read(panels/(s+".json")) for s in books33.SEEDS]
    prose = [row["ids"] for book in books for row in book["language"]]
    prefixes = {tuple(ids[:-1]) for ids in prose}
    require(len(prefixes) == len(prose) == 64 and prefixes.isdisjoint(known), "Repeated prose prefix")
    seen = books33.excluded() | {token for ids in prose for token in ids}
    markers = read(V30/"panels/train.json")["markers"]
    for split, book in zip(books33.SEEDS, books, strict=True):
        require(book["split"] == split and book["seed"] == books33.SEEDS[split]
                and book["markers"] == markers
                and [r["text"] for r in book["language"]] == books33.LANG[split], "Book drift")
        keys, values = books33.old.identities(book)
        require(seen.isdisjoint(keys+values) and set(keys).isdisjoint(values), "Identity overlap")
        seen.update(keys+values)


def schedule(stage1):
    """Return the ordered progress and exact 24 arm/panel/seed cost keys."""
    keys = ["frozen"]
    for split in ("train", "dev"):
        for fmt, n in (("literal", 4), ("canonical", 5)):
            keys.extend(f"intact/{split}/{fmt}/step-{i}" for i in range(1, n+1))
    keys.extend(["development/201", "development/202", "selection/locked"])
    jobs = []
    for split in ("A", "B"):
        for seed in SEEDS:
            for arm in ARMS:
                name = f"{arm}/{split}/{seed}"
                jobs.append(name)
                phases = ["built", "active"]
                if arm in ("v26", "v30"):
                    phases.append("frozen")
                keys.extend(name+"/"+step for step in (*phases, "zero", "complete"))
    keys.append("primary/closed")
    if stage1:
        keys.extend(f"{s}/{seed}/complete" for s in ("naturalA", "naturalB") for seed in SEEDS)
    return keys+["closed"], jobs


def integrity(history=False):
    expected = read(HERE/"evidence_sha256.json")
    actual = {p.relative_to(HERE).as_posix(): sha(p) for p in RESULTS.rglob("*") if p.is_file()}
    require(expected == actual, "Archive content or inventory changed")
    freeze = read(RESULTS/"freeze.json")
    reg = freeze["protocol_commit"]
    require(re.fullmatch("[0-9a-f]{40}", reg) and freeze == read(D/"freeze.json"), "Invalid study freeze")
    if history:
        check_history(reg)
    env = read(D/"environment.json")
    require(env["stage_commit"] == reg and env["stage"] == "seal" and env["deterministic"]
            and 0 < env["torch_threads"] <= 8, "Wrong worker revision or environment")
    for version, parent in ((21, V21), (22, V22), (24, V24), (25, V25)):
        require(env[f"v{version}_checkpoints"] == read(parent/"results/freeze.json")["checkpoints"],
                "Inherited checkpoint drift")
    native = read(D/"runtime_resource.json")
    require(native["provenance"] == read(V26/"results/seal/runtime_resource.json")["provenance"]
            and native["frozen_parameters_requiring_grad"] == 0, "Backbone mismatch")
    reset = read(D/"reset.json")
    require(reset["status"] == "PASS" and reset["reference_frames_valid"]
            and 0 <= reset["between_histories_max_logit_difference"] <= .001
            and reset["full_vocabulary_size"] == 248320, "Reset evidence mismatch")
    guard = read(D/"resource.json")
    require(guard["exit_code"] == 0 and guard["status"] == "complete" and guard["stage"] == "seal"
            and 0 < guard["cpu_seconds"] and 0 < guard["wall_seconds"] <= guard["aggregate_wall_seconds"] <= 16200
            and 0 < guard["peak_bytes"] < 48*1024**3 and 0 < guard["logical_cpus"] <= 8
            and 0 < guard["campaign_bytes_before_receipt"] < 1024**3, "Budget mismatch")
    require(freeze["inherited_sha256"] == sha(V30/"results/freeze.json")
            and freeze["controller_files"] == {k: v["checkpoint_sha256"] for k, v in
                                                read(V30/"results/freeze.json")["controllers"].items()}
            and freeze["bank_payload"] == 515636+16+32 and freeze["cursor_bytes"] == 1,
            "State or controller drift")
    check_books(freeze)
    steps, jobs = schedule(read(D/"summary.json")["stage1"])
    require([r["key"] for r in lines(D/"progress.jsonl")] == steps, "Incomplete or out-of-order work")
    costs = read(D/"costs.json")
    require(len(jobs) == 24 and set(costs) == set(jobs), "Incomplete cost schedule")
    for job in jobs:
        seconds = costs[job]["costs"]
        require(seconds["total_with_stress_s"] > 0 and
                all(math.isfinite(t) and t >= 0 for t in seconds.values()), "Invalid timing receipt")
    factor = read(D/"metric.json")
    require(factor["bytes"] == 2048*2048*4 and re.fullmatch("[0-9a-f]{64}", factor["sha256"]),
            "Wrong metric")


def natural():
    from generalize30 import decide
    from independent30 import language_summary
    rows = lines(D/"natural.jsonl")
    score = decide(rows)
    lang = lines(D/"natural_language.jsonl")
    scores = {}
    for split in ("naturalA", "naturalB"):
        path = V30/"panels"/(split+".json")
        require(sha(path) == read(V30/"panels/sha256.json")[path.name], "Broader panel drift")
        for seed in SEEDS:
            data = [r for r in lang if (r["split"], r["seed"]) == (split, seed)]
            positive = {(x["group"], x["a"]): x for x in rows if (x["split"], x["seed"]) == (split, seed)
                        and x["task"] == "latest" and x["variant"] == x["delay"] == 0}
            for rec in data:
                check_force(rec, positive[rec["donor_group"], rec["donor_a"]]["active_steps"][0])
            scores[f"{split}/{seed}"] = language_summary(read(path), data, positive)
    score["language"] = scores
    score["pass"] &= all(x["pass"] and x["forced_pass"] for x in scores.values())
    require(score == read(D/"natural.json"), "Stage 2 drift")
    return score["pass"]


def same_numbers(x, y):
    """Allow only roundoff in descriptive geometry across NumPy/BLAS builds."""
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same_numbers(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(same_numbers(a, b) for a, b in zip(x, y))
    if type(x) is float:
        return math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12)
    return x == y


def recount():
    from summary33 import summarize
    require(historical33.recount() == read(RESULTS/"historical.json"), "Archived v2.6/v3.2 recount drift")
    # audit also reconstructs intact prompts, prefix eligibility, calibration
    # assignment, held-out geometry, ordered stops, intervention and control gates.
    primary = json.loads(json.dumps(audit(D, HERE/"panels"), allow_nan=False))
    saved = read(D/"primary.json")
    require(same_numbers(primary.pop("geometry"), saved.pop("geometry")), "Alignment geometry drift")
    require(primary == saved, "Decision changed")
    computed = json.loads(json.dumps(summarize(D), allow_nan=False))
    require(same_numbers(computed, read(RESULTS/"descriptive.json")), "Descriptive summary changed")
    status = dict(stage1=primary["stage1"], stage2="blocked", stage3="blocked", release="HOLD")
    if primary["stage1"]:
        status["stage2"] = natural()
        if status["stage2"]:
            status["stage3"] = "eligible"
    else:
        require(not any(D.glob("natural*")), "Unqualified continuation")
    require(status == read(D/"summary.json"), "Stage or release decision drift")
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", action="store_true", help="also verify Git ancestry and frozen files")
    args = ap.parse_args()
    integrity(args.history)
    status = recount()
    fixtures = sum(sum(read(RESULTS/name).values()) for name in ("fixture_totals.json", "older.json"))
    print(json.dumps(dict(verified=True, **status, selected=read(D/"selection.json")["selected"],
                          fixtures=fixtures)))
