"""Execute a precommitted development or one-shot qualification stage locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args])

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

def read_panel(split):
    directory = HERE / "panels"
    path = directory / (split + ".json")
    hashes = json.loads((directory / "sha256.json").read_bytes())
    if digest(path) != hashes[path.name]:
        raise ValueError("Sealed panel integrity failed")
    data = json.loads(path.read_bytes())
    if data["split"] != split:
        raise ValueError("Mislabeled panel")
    return data

def selections(stage, freeze):
    # The public receipt contains only names and hashes of newly trained local state.
    local = stage / "selection.json"
    rel = "research/associative-v2/results/freeze.json"
    pub = json.loads(git("show", freeze + ":" + rel))
    if pub["selection_sha256"] != digest(local):
        raise ValueError("Selection differs from the versioned freeze")
    if pub["reset_sha256"] != digest(stage / "reset.json"):
        raise ValueError("Reset validation differs from its frozen receipt")
    ck = {}
    for s in (201,202):
        record = pub["checkpoints"][str(s)]
        expected = json.loads(local.read_bytes())["selected_kind"] + "." + str(s) + ".pt"
        if record["file"] != expected:
            raise ValueError("Unexpected selected tensor name")
        path = stage / expected
        if digest(path) != record["sha256"]:
            raise ValueError("Local checkpoint differs from the versioned freeze")
        ck[s] = path
    return ck

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("fit","seal"), required=True)
    for arg in ("model","surgery-dir","ggml-lib","adapter","dest"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--published-commit", required=True)
    args = p.parse_args()
    if git("status","--porcelain").strip() or git("rev-parse","HEAD").decode().strip() != args.published_commit:
        raise ValueError("Study worker must run exactly its published revision")
    if args.stage == "seal":
        checkpoints = selections(args.dest.parent / "fit", args.published_commit)
    from runtime20 import Runtime
    deadline = time.monotonic() + int(os.environ["V19_SOFT_SECONDS"]) - 10
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print("Loading pinned local model for", args.stage, flush=True)
    rt = Runtime.load(args, deadline)
    try:
        if args.stage == "fit":
            from fit20 import fit
            train, dev = read_panel("train"), read_panel("dev")
            g = train["groups"][0]
            reset = rt.reset_check(g["facts"]["0"][0], g["facts"]["1"][0], g["questions"][0])
            write(args.dest / "reset.json", reset)
            if reset["status"] != "PASS":
                raise RuntimeError("Native runtime failed registered reset/equivalence test")
            print("Reset verified; beginning development", flush=True)
            fit(rt, train, dev, args.dest, deadline)
        else:
            from qualify20 import run_qualification
            panels = {s:read_panel(s) for s in ("A","B")}
            fit_dir = args.dest.parent / "fit"
            reset = json.loads((fit_dir/"reset.json").read_bytes())
            eligible = json.loads((fit_dir/"selection.json").read_bytes())["initial_eligible"]
            run_qualification(rt, checkpoints, panels, {s:b["language"] for s,b in panels.items()}, args.dest,
                              deadline=deadline, reset_receipt=reset, development_eligible=eligible)
            from deploy20 import benchmark
            from memory20 import Memory
            selected = Memory.load(checkpoints[201])
            for s, book in panels.items():
                try:
                    rt.check_deadline()
                    report = benchmark(rt, selected, book["groups"][0])
                except TimeoutError:
                    report = {"status":"registered_time_limit"}
                write(args.dest / ("deployment_" + s + ".json"), report)
    finally:
        write(args.dest / "runtime_resource.json", rt.resources())

if __name__ == "__main__":
    main()
