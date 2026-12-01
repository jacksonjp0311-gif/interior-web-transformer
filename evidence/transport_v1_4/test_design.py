"""Replay and independence checks. Uses published input manifests only."""
import hashlib
import json
from pathlib import Path
import unittest
import prepare


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parent
        cls.raw = (cls.root/"panels.json").read_bytes()
        cls.panel = json.loads(cls.raw)
        cls.prior = json.loads((cls.root.parent/"first_writer_v1_3/panels.json").read_bytes())

    def test_input_replay(self):
        self.assertEqual(prepare.build(), self.raw)
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), (self.root/"panels.sha256").read_text().strip())

    def test_disjoint_references(self):
        references = self.panel["references"]
        keyed = self.panel["keyed"]
        self.assertFalse({tuple(r["history"]) for r in keyed} & {tuple(r["history"]) for r in references})
        self.assertEqual(len(references),384)
        self.assertEqual(len(keyed),128)
        self.assertTrue(all(r["query"]==[100] for r in keyed))
        for rep in ("A","B"):
            for domain in ("familiar","unseen"):
                group = [r for r in references if (r["replicate"],r["domain"])==(rep,domain)]
                sets = [{r["cue_id"] for r in group if r["ref_id"]==i} for i in sorted({r["ref_id"] for r in group})]
                self.assertEqual(len(sets),3)
                self.assertTrue(all(s==sets[0] and len(s)==32 for s in sets))
                self.assertEqual(sorted(r["cue_id"] for r in keyed if (r["replicate"],r["domain"])==(rep,domain)), sorted(sets[0]))

    def test_positive_and_indices(self):
        old = {tuple(r["history"][1:]) for r in self.prior["positive"]}
        new = {tuple(r["history"][1:]) for r in self.panel["positive"]}
        self.assertEqual(len(new),32)
        self.assertFalse(old & new)
        for key in ("positive","keyed"):
            for i,row in enumerate(self.panel[key]):
                donor=self.panel[key][i^1]
                self.assertEqual(row["donor_trial_id"],donor["trial_id"])
                self.assertEqual(row["context_id"],donor["context_id"])
                self.assertNotEqual(row["cue_id"],donor["cue_id"])

if __name__=="__main__":
    unittest.main()
