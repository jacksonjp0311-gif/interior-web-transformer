"""Portable receipt checks and release decision. No model dependencies."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from statistics import median

from audit26 import audit, lines, require
from additional26 import supplemental
from paths26 import HERE, V21, V22, V24, V25
from tasks26 import cases

ROOT = HERE.parents[1]
PKG = HERE.relative_to(ROOT).as_posix()
BASE = "38247729ae37322312b99140ac77177cbe1a5490"
REG = "81963504eb2af36985c11a2ed7b75311bfccc12b"
RESULTS = HERE / "results"
RAW = RESULTS / "seal"
PANELS = HERE / "panels"


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode().strip()


def validate(history, manifest):
    if manifest:
        expected = read(HERE / "evidence_sha256.json")
        actual = {p.relative_to(HERE).as_posix(): digest(p) for p in RESULTS.rglob("*") if p.is_file()}
        require(actual == expected, "Result files missing, added or modified")
    require(read(RESULTS / "freeze.json")["protocol_commit"] == REG, "Wrong registration")
    for name, h in read(PANELS / "sha256.json").items():
        require(digest(PANELS / name) == h, "Wrong panel")
    if history:
        require(git("rev-parse", REG+"^") == BASE, "Incorrect parent")
        git("merge-base", "--is-ancestor", REG, "HEAD")
        files = git("ls-tree", "-r", "--name-only", REG, "--", PKG).splitlines()
        require(not git("diff", "--name-only", REG, "--", *files), "Changed frozen source")
        require(all(p.startswith(PKG+"/") or p in ("README.md", "STUDY_REVIEW.md", "WHITEPAPER.md")
                    for p in git("diff", "--name-only", BASE, "--").splitlines()), "Historical edit")
    env = read(RAW / "environment.json")
    require(env["stage_commit"] == REG and env["deterministic"], "Worker mismatch")
    for version, parent in ((21,V21), (22,V22), (24,V24), (25,V25)):
        require(env[f"v{version}_checkpoints"] == read(parent / "results/freeze.json")["checkpoints"],
                "Changed inherited checkpoint")
    runtime = read(RAW / "runtime_resource.json")
    require(runtime["provenance"] == read(V25 / "results/seal/runtime_resource.json")["provenance"]
            and runtime["frozen_parameters_requiring_grad"] == 0, "Change to model or loader")
    reset = read(RAW / "reset.json")
    require(reset["status"] == "PASS" and reset["between_histories_max_logit_difference"] <= .001
            and reset["full_vocabulary_size"] == 248320 and reset["reference_frames_valid"], "Bad reset")
    guard = read(RAW / "resource.json")
    require(guard["stage"] == "seal" and guard["status"] == "complete" and guard["exit_code"] == 0
            and 0 < guard["wall_seconds"] <= 21600 and guard["aggregate_wall_seconds"] <= 21600
            and 0 < guard["peak_bytes"] < 48*1024**3 and guard["logical_cpus"] <= 8
            and guard["campaign_bytes_before_receipt"] < 1024**3, "Resource breach")
    for key, r in read(RAW / "resources.json").items():
        if "/" in key:
            t = r["uncached"]
            require(t["state_bytes"] == 515636 and t["cursor_bytes"] == 1
                    and t["generated"][0] == t["generated"][2], "Deployment mismatch")


def transactions():
    receipts = lines(RAW / "transactions.jsonl")
    results = {}
    for split in ("A", "B"):
        book = read(PANELS / (split+".json"))
        plan = [*cases(book), *cases(book, True)]
        for seed in (201, 202):
            observed = [r for r in receipts if (r["split"], r["seed"]) == (split, seed)]
            groups = defaultdict(list)
            for c, rec in zip(plan, observed, strict=True):
                require(all(c[k] == rec[k] for k in ("group", "a", "task")), "Wrong transaction")
                last = (0, 0)
                for x, (status, n, facts) in zip(c["history"], rec["writes"], strict=True):
                    require(0 <= facts <= n <= 61 and n <= 4*facts, "Slot count")
                    require(status == "ok" or last == (n, facts), "Mutated size after rejection")
                    if status == "ok":
                        require(facts-last[1] in ((-1,) if x.get("delete") else (0,1)), "Binding count")
                    last = n, facts
                geom = rec["geometry"]
                require(last == (geom["n"], geom["facts"]) and geom["bytes"] == 515636,
                        "State accounting")
                require(1 <= geom["condition"] <= 1+4*n*(1+1e-4)**2+1e-8 and
                        0 <= geom["effective_rank"] <= n+1e-8 and geom["rank"] <= n and
                        geom["max_abs_cosine"] < .999999 and geom["exact_collisions"] == 0,
                        "Inconsistent geometry")
                groups[rec["task"]].append(rec)
            result = {}
            for task, records in groups.items():
                geometries = [r["geometry"] for r in records]
                table = {}
                for metric in ("n", "facts", "rank", "effective_rank", "condition", "max_abs_cosine", "collisions"):
                    seq = [x[metric] for x in geometries]
                    table[metric] = dict(min=min(seq), max=max(seq), mean=sum(seq)/len(seq))
                table["status"] = dict(Counter(w[0] for r in records for w in r["writes"]))
                if task.startswith("load"):
                    times = [ns for r in records for ns in r["solve_ns"]]
                    require(len(times) == 40 and min(times) >= 0, "Solve timing receipt")
                    table["median_solve_us"] = median(times)/1000
                result[task] = table
            results[f"{split}/{seed}"] = result
    require(len(receipts) == 4*252, "Incomplete transaction ledger")
    return results


def recount():
    summary = read(RAW / "summary.json")
    a = audit(RAW, PANELS)
    require(a == read(RAW / "independent.json") and a["primary"] == summary["primary"]
            and summary["predictions_sha256"] == digest(RAW / "predictions.jsonl.gz"), "Audit mismatch")
    require(summary["challenge_rows"] == (128 if a["primary"] else 0), "Challenge count")
    extra = supplemental(RAW, PANELS, a["primary"])
    overall = a["primary"] and a["capacity"] and a["forced"] and extra["challenge_pass"]
    return dict(decision="PASS" if overall else "HOLD", gates=a, supplemental=extra, geometry=transactions())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--export", type=Path, help="Write a new recount before assembling a release")
    args = parser.parse_args()
    validate(args.history, not args.export)
    report = recount()
    if args.export:
        with args.export.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, allow_nan=False, indent=2)
            f.write("\n")
    else:
        require(report == read(RESULTS / "recount.json"), "Recount differs")
    print(json.dumps(dict(**report["gates"], overall=report["decision"])))
