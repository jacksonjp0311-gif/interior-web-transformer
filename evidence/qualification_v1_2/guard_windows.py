"""Monitor a single Windows scoring process and its launcher, with inherited CPU affinity."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil


def stop(proc):
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for p in reversed(children):
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.runner_args or args.runner_args[0] != "--":
        parser.error("Expected -- followed by a runner and its arguments.")
    out = args.run_dir.resolve()
    out.mkdir(exist_ok=False)
    flags = {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1",
             "NUMEXPR_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
             "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "HF_HUB_OFFLINE": "1",
             "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    self_process = psutil.Process()
    eligible = sorted(self_process.cpu_affinity())
    cpus = (eligible[::2] if len(eligible) >= 16 else eligible)[:8]
    self_process.cpu_affinity(cpus)
    start = time.monotonic()
    peak = 0
    output_bytes = 0
    reason = "complete"
    cpu_by_pid = {}
    last_rows = {}
    with (out / "run.log").open("xb") as log:
        proc = subprocess.Popen([str(args.python), "-B", "-u", *args.runner_args[1:],
                                 "--outdir", str(out)],
                                stdout=log, stderr=subprocess.STDOUT, env=os.environ | flags)
        try:
            root = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    active = [root, *root.children(recursive=True)]
                except psutil.NoSuchProcess:
                    active = []
                for p in active:
                    try:
                        times = p.cpu_times()
                        cpu_by_pid[p.pid] = max(cpu_by_pid.get(p.pid, 0), times.user + times.system)
                        m = p.memory_info()
                        peak = max(peak, m.rss, getattr(m, "peak_wset", 0))
                    except psutil.NoSuchProcess:
                        pass
                output_bytes = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
                if time.monotonic() - start >= 1800:
                    reason = "wall-clock limit"
                elif peak >= 48 * 1024**3:
                    reason = "working set limit"
                elif output_bytes + 65536 >= 1024**3:
                    reason = "output limit"
                if reason != "complete":
                    stop(proc)
                    break
                for prediction in sorted(out.glob("*predictions.jsonl")):
                    count = prediction.read_bytes().count(b"\n")
                    if count != last_rows.get(prediction.name, 0):
                        print(f"{prediction.stem} {count} rows; elapsed {time.monotonic()-start:.0f} s", flush=True)
                        last_rows[prediction.name] = count
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                stop(proc)
    if proc.returncode != 0 and reason == "complete":
        reason = "scorer failed"
    size = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    receipt = dict(status=reason, scorer_exit=proc.returncode,
                   completed_rows={p.name:p.read_bytes().count(b"\n") for p in sorted(out.glob("*predictions.jsonl"))},
                   wall_seconds=round(time.monotonic()-start, 3),
                   sampled_worker_cpu_seconds=round(sum(cpu_by_pid.values()), 3),
                   peak_process_working_set_bytes=peak, log_and_prediction_bytes=size,
                   compute_affinity_logical_cpus=len(cpus), torch_threads=8,
                   interop_threads=1, poll_seconds=0.25,
                   limits=dict(seconds=1800, working_set_bytes=48*1024**3, new_output_bytes=1024**3))
    (out/"resource.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())
    print(json.dumps(receipt), flush=True)
    return 0 if reason == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
