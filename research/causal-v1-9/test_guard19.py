"""Guard fixtures spawn only small Python scripts and use private temporary locks."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import guard19 as guard


FIXTURE = """import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--dest', type=Path)
p.add_argument('--stage')
p.add_argument('--behavior', default='ok')
a = p.parse_args()
state = {'stage': a.stage, 'soft': int(os.environ['V19_SOFT_SECONDS']),
         'offline': os.environ['HF_HUB_OFFLINE']}
if a.behavior == 'orphan':
    child = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(8)'])
    state['child'] = child.pid
(a.dest / 'fixture.json').write_text(json.dumps(state))
if a.behavior == 'fail':
    sys.exit(4)
if a.behavior == 'overflow':
    (a.dest / 'excess.bin').write_bytes(b'x' * 160000)
if a.behavior == 'wait':
    time.sleep(8)
"""

DRIVER = """import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import guard19 as g
root = Path(sys.argv[2])
g.tempfile.gettempdir = lambda: str(root)
stage, behavior = sys.argv[3:5]
if behavior == 'overflow':
    g.OUTPUT_BYTES = 192000
if behavior == 'memory':
    g.MEMORY_BYTES = 1
if behavior == 'wait':
    g.LIMITS['diagnostic'] = 2
    g.RESERVE = 0
receipt = g.execute(Path(sys.executable), root / 'campaign', stage,
                    ['--behavior', behavior], package=root)
sys.exit(int(receipt['status'] != 'complete'))
"""


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.supervisor = None
        for candidate in dict.fromkeys([sys.executable, shutil.which("python")]):
            if candidate and subprocess.run(
                [candidate, "-B", "-c", "import psutil;assert hasattr(psutil.Process(),'cpu_affinity')"],
                capture_output=True,
            ).returncode == 0:
                cls.supervisor = candidate
                break

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for filename in {"teacher19.py", "bridge19.py"}:
            (self.root / filename).write_text(FIXTURE, encoding="utf8")

    def invoke(self, stage, behavior="ok"):
        if not self.supervisor:
            self.skipTest("A local CPU interpreter with psutil affinity support is required")
        return subprocess.run([self.supervisor, "-B", "-c", DRIVER, str(guard.HERE), str(self.root),
                               stage, behavior], capture_output=True, text=True, timeout=30)

    def receipt(self, stage):
        return json.loads((self.root / "campaign" / stage / "resource.json").read_bytes())

    def test_affinity_and_offline_limits(self):
        self.assertEqual(guard.choose_cpus(range(16)), list(range(0, 16, 2)))
        self.assertEqual(guard.choose_cpus([3, 7, 9]), [3, 7, 9])
        with self.assertRaises(RuntimeError):
            guard.choose_cpus([])
        env = guard.offline_environment(3, 500)
        self.assertEqual((env["MKL_NUM_THREADS"], env["V19_SOFT_SECONDS"]), ("3", "455"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
        for bad in ("--dest=fresh", "--stage", "--seconds=9001", "https://example.org/model"):
            with self.assertRaises(ValueError):
                guard.validate_arguments([bad])

    def test_existing_guard_excludes_second_guard(self):
        with guard.workstation_lock(self.root):
            with self.assertRaises(OSError):
                with guard.workstation_lock(self.root):
                    self.fail("Acquired a currently held lock")
        with guard.workstation_lock(self.root):
            pass

    def test_total_budget_and_prior_failure(self):
        d = self.root / "diagnostic"
        d.mkdir()
        f = d / "resource.json"
        make = lambda t,status: json.dumps(dict(stage="diagnostic", exit_code=0, wall_seconds=t, status=status))
        f.write_text(make(7000, "complete"))
        self.assertEqual(guard.budget(self.root, "bridge"), (800, 7000))
        f.write_text(make(0, "worker_failed"))
        with self.assertRaises(ValueError):
            guard.budget(self.root, "bridge")

    def test_serial_progression_and_immutable_attempts(self):
        for stage in guard.LIMITS:
            result = self.invoke(stage)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            record = self.receipt(stage)
            self.assertEqual((record["stage"], record["status"], record["exit_code"]),
                             (stage, "complete", 0))
            self.assertGreater(record["peak_bytes"], 0)
            self.assertLessEqual(record["logical_cpus"], 8)
            dest = self.root / "campaign" / stage
            probe = json.loads((dest / "fixture.json").read_bytes())
            self.assertEqual(probe["soft"], guard.LIMITS[stage] - 45)
            self.assertEqual(probe["offline"], "1")
            before = (dest / "resource.json").read_bytes()
            self.assertNotEqual(self.invoke(stage).returncode, 0)
            self.assertEqual((dest / "resource.json").read_bytes(), before)

    def test_worker_failure_preserved_and_no_progression(self):
        self.assertNotEqual(self.invoke("diagnostic", "fail").returncode, 0)
        record = self.receipt("diagnostic")
        self.assertEqual((record["status"], record["exit_code"]), ("worker_failed", 4))
        self.assertNotEqual(self.invoke("bridge").returncode, 0)
        self.assertFalse((self.root / "campaign" / "bridge").exists())

    def test_shared_disk_ceiling(self):
        self.assertNotEqual(self.invoke("diagnostic", "overflow").returncode, 0)
        self.assertEqual(self.receipt("diagnostic")["status"], "output_limit")

    def test_working_set_ceiling(self):
        self.assertNotEqual(self.invoke("diagnostic", "memory").returncode, 0)
        self.assertEqual(self.receipt("diagnostic")["status"], "memory_limit")

    def test_deadline_terminates_worker(self):
        self.assertNotEqual(self.invoke("diagnostic", "wait").returncode, 0)
        self.assertEqual(self.receipt("diagnostic")["status"], "time_limit")

    @unittest.skipUnless(os.name == "nt", "Windows descendant job guard")
    def test_outliving_descendant_fails_and_is_killed(self):
        result = self.invoke("diagnostic", "orphan")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.receipt("diagnostic")["status"], "child_outlived_worker")
        pid = json.loads((self.root / "campaign/diagnostic/fixture.json").read_bytes())["child"]
        check = subprocess.run([self.supervisor, "-B", "-c",
                                "import psutil,sys;sys.exit(int(psutil.pid_exists(int(sys.argv[1]))))",
                                str(pid)], capture_output=True)
        self.assertEqual(check.returncode, 0)


if __name__ == "__main__":
    unittest.main()
