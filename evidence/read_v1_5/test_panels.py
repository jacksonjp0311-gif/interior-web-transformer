"""Integrity and independence checks that do not run a language model."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unittest

import prepare

HERE = Path(__file__).resolve().parent

class Panels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = prepare.build()
        cls.panel = json.loads(cls.raw)

    def test_exact_public_inputs(self):
        self.assertEqual(self.raw, (HERE / "panels.json").read_bytes())
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), (HERE / "panels.sha256").read_text().strip())

    def test_separate_calibration(self):
        ev, ref = [set() for _ in range(2)]
        for name, seen in (("keyed",ev),("references",ref)):
            for row in self.panel[name]:
                seen.update((row["history"][0],row["history"][-1],*row["delay"]))
        self.assertTrue(ev.isdisjoint(ref))
        self.assertEqual(len(ev),128)
        self.assertEqual(len(ref),24)

    def test_balanced_twins_and_cue_free_chunks(self):
        rows = self.panel["keyed"]
        pools = defaultdict(Counter)
        cues = {r["cue_id"] for r in rows} | {100}
        for i, row in enumerate(rows):
            donor = rows[row["donor_trial_id"]]
            self.assertEqual(row["donor_trial_id"],i ^ 1)
            self.assertNotEqual(row["cue_id"],donor["cue_id"])
            self.assertEqual(row["delay"],donor["delay"])
            self.assertEqual(len(set(row["delay"])),2)
            self.assertTrue(cues.isdisjoint(row["delay"]))
            pools[row["replicate"],row["domain"]][row["cue_id"]] += 1
        self.assertEqual(len(pools),4)
        self.assertTrue(all(sorted(c.values()) == [1]*32 for c in pools.values()))
        self.assertTrue(set(pools["A","unseen"]).isdisjoint(pools["B","unseen"]))
