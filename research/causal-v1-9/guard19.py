"""Run one local v1.9 CPU worker inside its registered cumulative resource budget."""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
LIMITS = {"diagnostic": 3600, "bridge": 1800, "seal": 2400}
SCRIPTS = {"diagnostic": "teacher19.py", "bridge": "bridge19.py", "seal": "bridge19.py"}
TOTAL_SECONDS = 7800
RESERVE = 45
MEMORY_BYTES = 48 * 1024**3
OUTPUT_BYTES = 1024**3
RECEIPT_SPACE = 65536

# The worker interpreter requires only its normal model dependencies. It waits
# until the supervisor attaches it to a Windows job before importing worker code.
BOOTSTRAP = """import runpy, sys
from pathlib import Path
if sys.stdin.buffer.read(1) != b'G':
    sys.exit(125)
sys.argv = sys.argv[1:]
sys.path[0] = str(Path(sys.argv[0]).parent)
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def directory_bytes(root):
    total = 0
    for directory, children, names in os.walk(root):
        for name in [*children, *names]:
            path = Path(directory) / name
            try:
                if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                    raise ValueError("Campaign has a linked output")
                if path.is_file():
                    total += path.stat().st_size
            except FileNotFoundError:
                continue
    return total


def budget(root, stage):
    used = 0.0
    for name in list(LIMITS)[:list(LIMITS).index(stage)]:
        record = json.loads((root / name / "resource.json").read_bytes())
        seconds = record["wall_seconds"]
        if (record["stage"] != name or record["status"] != "complete" or record["exit_code"] != 0
                or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0):
            raise ValueError("An earlier stage has no completed guard receipt")
        used += seconds
    return min(LIMITS[stage], TOTAL_SECONDS - used), used


def validate_arguments(worker_args):
    for arg in worker_args:
        if arg.split("=", 1)[0] in {"--dest", "--stage", "--seconds"}:
            raise ValueError("Supervisor owns worker stage, destination and time allowance")
        if "://" in arg or arg.startswith(("//", "\\\\")):
            raise ValueError("Campaign requires local inputs")


def offline_environment(core_count, seconds):
    count = str(core_count)
    return {**os.environ, "OMP_NUM_THREADS": count, "MKL_NUM_THREADS": count,
            "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE",
            "MKL_DYNAMIC": "FALSE", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8", "V19_SOFT_SECONDS": str(int(seconds - RESERVE))}


def choose_cpus(available):
    available = sorted(available)
    if not available:
        raise RuntimeError("No eligible logical CPU")
    return (available[::2] if len(available) >= 16 else available)[:8]


@contextmanager
def workstation_lock(directory=None):
    """A held OS file lock excludes another guard using a different campaign path."""
    path = Path(directory or tempfile.gettempdir()) / "interior-web-v19-worker.lock"
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class BasicLimits(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                ("flags", wintypes.DWORD), ("minimum", ctypes.c_size_t), ("maximum", ctypes.c_size_t),
                ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD)]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io", ctypes.c_uint64 * 6),
                ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class Accounting(ctypes.Structure):
    _fields_ = [("user", ctypes.c_int64), ("kernel", ctypes.c_int64),
                ("period_user", ctypes.c_int64), ("period_kernel", ctypes.c_int64),
                ("faults", wintypes.DWORD), ("created", wintypes.DWORD),
                ("active", wintypes.DWORD), ("terminated", wintypes.DWORD)]


class WindowsJob:
    """All worker descendants die on guard exit, including on supervisor interruption."""
    def __init__(self):
        self.handle = None
        if os.name != "nt":
            return
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        api = self.kernel
        api.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        api.CreateJobObjectW.restype = wintypes.HANDLE
        api.CloseHandle.argtypes = (wintypes.HANDLE,)
        api.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        api.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                  wintypes.DWORD, ctypes.c_void_p)
        api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self.handle = api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    def attach(self, process):
        if self.handle and not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def accounting(self):
        if not self.handle:
            return None
        result = Accounting()
        if not self.kernel.QueryInformationJobObject(self.handle, 1, ctypes.byref(result),
                                                     ctypes.sizeof(result), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"worker_tree_cpu_seconds": (result.user + result.kernel) / 10_000_000,
                "worker_processes_created": int(result.created), "worker_processes_active": int(result.active)}

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def sample_tree(proc, supervisor, cpu, seen):
    import psutil
    try:
        members = [proc, *proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        members = []
    for item in members:
        seen[item] = item
    rss = 0
    max_process = 0
    for process in [supervisor, *seen]:
        try:
            mem = process.memory_info()
            rss += mem.rss
            max_process = max(max_process, getattr(mem, "peak_wset", mem.rss))
            ticks = process.cpu_times()
            cpu[process] = max(cpu.get(process, 0), ticks.user + ticks.system)
        except psutil.NoSuchProcess:
            continue
    return max(rss, max_process)


def stop_workers(process, seen, job):
    import psutil
    job.close()
    if process is None:
        return
    # Windows job closure covers even grandchildren that exited between samples.
    # The tracked processes also provide explicit cleanup on non-Windows fixtures.
    for member in reversed(list(seen)):
        try:
            if member.is_running():
                member.kill()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()
    if process.stdin is not None and not process.stdin.closed:
        process.stdin.close()


def execute(python, root, stage, worker_args, package=HERE):
    """Run under the stage/campaign locks and leave a receipt for every started attempt."""
    import psutil
    validate_arguments(worker_args)
    python = Path(python).resolve(strict=True)
    if not python.is_file() or str(python).startswith(("//", "\\\\")):
        raise ValueError("Worker interpreter must be a local executable")
    root = Path(root).resolve()
    if str(root).startswith(("//", "\\\\")):
        raise ValueError("A local campaign directory is required")
    script = (package / SCRIPTS[stage]).resolve(strict=True)
    with workstation_lock():
        if stage == "diagnostic":
            root.mkdir(parents=True, exist_ok=True)
            if any(root.iterdir()):
                raise FileExistsError("A diagnostic requires an empty or new campaign directory")
        lock = root / "running.lock"
        with lock.open("x", encoding="ascii") as handle:
            handle.write(stage)
        try:
            seconds, prior = budget(root, stage)
            if seconds <= RESERVE + 1 or directory_bytes(root) + RECEIPT_SPACE >= OUTPUT_BYTES:
                raise RuntimeError("Insufficient remaining campaign budget")
            dest = root / stage
            dest.mkdir(exist_ok=False)
            limits = dict(wall_seconds=seconds, aggregate_seconds=TOTAL_SECONDS, logical_cpus=8,
                          memory_bytes=MEMORY_BYTES, campaign_bytes=OUTPUT_BYTES, reserve_seconds=RESERVE)
            supervisor = psutil.Process()
            available = supervisor.cpu_affinity()
            cores = choose_cpus(available)
            began = time.monotonic()
            deadline = began + seconds
            tick = supervisor.cpu_times()
            initial_cpu = tick.user + tick.system
            cpu, seen = {}, {}
            peak = 0
            status = "supervisor_error"
            err_type = None
            accounting = None
            process = None
            job = None
            try:
                supervisor.cpu_affinity(cores)
                job = WindowsJob()
                cmd = [str(python), "-B", "-u", "-c", BOOTSTRAP, str(script),
                       "--stage", stage, "--dest", str(dest), *worker_args]
                env = offline_environment(len(cores), seconds)
                with (dest / "run.log").open("xb") as output:
                    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=output,
                                               stderr=subprocess.STDOUT, env=env)
                    job.attach(process)
                    parent = psutil.Process(process.pid)
                    parent.cpu_affinity(cores)
                    process.stdin.write(b"G")
                    process.stdin.close()
                    status = "complete"
                    while True:
                        peak = max(peak, sample_tree(parent, supervisor, cpu, seen))
                        if time.monotonic() >= deadline:
                            status = "time_limit"
                        elif peak >= MEMORY_BYTES:
                            status = "memory_limit"
                        elif directory_bytes(root) + RECEIPT_SPACE >= OUTPUT_BYTES:
                            status = "output_limit"
                        if status != "complete" or process.poll() is not None:
                            break
                        time.sleep(min(0.20, max(0.0, deadline - time.monotonic())))
                    accounting = job.accounting()
                    if status == "complete" and process.returncode:
                        status = "worker_failed"
                    if status == "complete" and accounting and accounting["worker_processes_active"]:
                        status = "child_outlived_worker"
            except BaseException as exc:
                status = "supervisor_error"
                err_type = type(exc).__name__
                raise
            finally:
                if job is not None:
                    stop_workers(process, seen, job)
                supervisor.cpu_affinity(available)
                wall = time.monotonic() - began
                tick = supervisor.cpu_times()
                super_cpu = max(0, tick.user + tick.system - initial_cpu)
                worker_cpu = (accounting["worker_tree_cpu_seconds"] if accounting else
                              sum(value for member, value in cpu.items() if member != supervisor))
                receipt = dict(stage=stage, status=status, error_type=err_type,
                               exit_code=None if process is None else process.returncode,
                               wall_seconds=wall, aggregate_wall_seconds=prior + wall,
                               cpu_seconds=round(worker_cpu + super_cpu, 6),
                               peak_bytes=peak, logical_cpus=len(cores), windows_job=accounting,
                               campaign_bytes_before_receipt=directory_bytes(root), limits=limits)
                with (dest / "resource.json").open("x", encoding="utf8", newline="\n") as handle:
                    json.dump(receipt, handle, indent=2, allow_nan=False)
                    handle.write("\n")
                print(json.dumps(receipt), flush=True)
            return receipt
        finally:
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple(LIMITS), required=True)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.worker_args or args.worker_args[0] != "--":
        parser.error("Separate worker arguments with --")
    receipt = execute(args.python, args.campaign, args.stage, args.worker_args[1:])
    return int(receipt["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
