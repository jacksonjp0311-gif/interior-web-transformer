"""One offline qualification run. Each independent suite executes regardless of its scores."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from writer import run_writer, torch, v1
from capacity_utility import run_capacity, run_utility


HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def run(args):
    raw = args.panels.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != (HERE / "panels.sha256").read_text().strip():
        raise ValueError("Panel hash mismatch")
    panels = json.loads(raw)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    base, web, ridge = v1.load_frozen(args)
    v1.report("frozen_assets_verified", start, panel_sha256=digest, threads=8)
    status = {}
    suites = (("writer", run_writer, (base, web, ridge)), ("capacity", run_capacity, (base, web)),
              ("utility", run_utility, (base, web)))
    for name, suite, frozen in suites:
        web.reset_state()
        start = perf_counter()
        try:
            suite(*frozen, panels, args.outdir)
            status[name] = "complete"
        except Exception as exc:
            status[name] = type(exc).__name__
            # Failure details stay in the local log. No rerun or retuning on this suite.
            import traceback
            traceback.print_exc()
        v1.report("suite_finished", start, suite=name, status=status[name])
    record = dict(panel_sha256=digest, suites=status)
    with (args.outdir / "execution.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    if any(value != "complete" for value in status.values()):
        raise RuntimeError("One or more independent measurements were incomplete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("surgery-dir", "model", "ggml-lib", "adapter", "decoder", "panels", "outdir"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
