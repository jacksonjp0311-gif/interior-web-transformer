"""Input-only replay and adversarial design tests for qualification v1.2."""

import json
import unittest

from prepare import HERE, SEEDS, TEXT, memory_panels, mqar_base, validate


class QualificationDesign(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads((HERE/"panels.json").read_bytes())

    def test_frozen_structure_and_memory_replay(self):
        validate(self.rows)
        exclusions = self.rows["metadata"]["positive_exclusions"]["excluded_odd_triples"]
        self.assertEqual(memory_panels(exclusions),tuple(self.rows[k] for k in ("keyed","references","positive")))
        self.assertNotIn(b"\r",(HERE/"panels.json").read_bytes())

    def test_mqar_reference_recipe_and_label_order(self):
        for rep,seed in SEEDS.items():
            for facts in (2,4):
                actual=[(r["inputs"],r["labels"]) for r in self.rows["mqar"]
                        if r["replicate"]==rep and r["fact_count"]==facts]
                self.assertEqual(mqar_base(facts,seed+100*facts),actual)
        self.assertEqual(self.rows["metadata"]["mqar"]["base_rows_verified"],16)

    def test_rejects_shifted_benchmark_targets(self):
        labels=self.rows["mqar"][0]["labels"]
        self.rows["mqar"][0]["labels"]=[-100]+labels[:-1]
        with self.assertRaisesRegex(ValueError,"MQAR"):
            validate(self.rows)

    def test_rejects_historical_positive_control_collision(self):
        self.rows["metadata"]["positive_exclusions"]["excluded_odd_triples"].append(self.rows["positive"][0]["history"][1:])
        with self.assertRaisesRegex(ValueError,"freshness"):
            validate(self.rows)

    def test_rejects_eval_or_reference_cue_leakage(self):
        r=self.rows["keyed"][0]
        r["delay"][0]=r["cue_id"]
        with self.assertRaises(ValueError):
            validate(self.rows)
        r["delay"]=self.rows["keyed"][1]["delay"]
        c=self.rows["references"][0]
        c["history"][0]=r["history"][0]
        with self.assertRaisesRegex(ValueError,"Reference"):
            validate(self.rows)

    def test_rejects_invalid_donor(self):
        self.rows["language"][0]["donor_trial_id"]=9
        with self.assertRaisesRegex(ValueError,"donor"):
            validate(self.rows)

    def test_language_segments_are_original_distinct_and_balanced(self):
        sentences=[r["text"] for r in self.rows["language"]]
        ids=[tuple(r["tokens"]) for r in self.rows["language"]]
        self.assertEqual(sentences,TEXT["A"]+TEXT["B"])
        self.assertEqual(len(set(sentences)),16)
        self.assertEqual(len(set(ids)),16)
        self.assertTrue(all(len(v)==8 for v in ids))
        self.assertEqual(self.rows["metadata"]["language"]["utf8_roundtrips"],16)


if __name__ == "__main__":
    unittest.main()
