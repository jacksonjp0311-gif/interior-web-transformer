"""Input-only replay and adversarial checks for the sealed first-writer design."""

from hashlib import sha256
import json
import unittest

from prepare import HERE, UNSEEN, encode, historical_inputs, make_panels, validate


class FirstWriterDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.used, cls.excluded, cls.receipt = historical_inputs(HERE.parent)
        cls.raw = (HERE / "panels.json").read_bytes()

    def setUp(self):
        self.panel = json.loads(self.raw)

    def test_exact_regeneration_and_digest(self):
        replay = make_panels(self.used, self.excluded, self.receipt)
        self.assertEqual(self.raw, encode(replay))
        self.assertNotIn(b"\r", self.raw)
        self.assertEqual(sha256(self.raw).hexdigest(), (HERE / "panels.sha256").read_text().strip())

    def test_balanced_offsets_and_disjoint_unseen_bands(self):
        for r in ("A","B"):
            keyed = [x for x in self.panel["keyed"] if x["replicate"] == r]
            familiar = [x["cue_id"] for x in keyed if x["domain"] == "familiar"]
            unseen = [x["cue_id"] for x in keyed if x["domain"] == "unseen"]
            self.assertEqual(sorted(familiar), list(range(32)))
            self.assertEqual(unseen, [x+UNSEEN[r] for x in familiar])
            self.assertTrue(set(unseen).isdisjoint(self.used))
        self.assertEqual(len({x["cue_id"] for x in self.panel["keyed"] if x["domain"]=="unseen"}), 64)

    def test_reference_neutrals_and_role_independence(self):
        groups = {}
        for row in self.panel["references"]:
            groups.setdefault((row["replicate"],row["ref_id"],row["role"]), []).append(row)
        self.assertEqual(len(groups), 6)
        contexts = set()
        for rows in groups.values():
            cue_blind = {(r["history"][0],r["history"][3]) for r in rows}
            self.assertEqual(len(cue_blind), 1)
            self.assertEqual(len({(r["domain"],r["cue_id"]) for r in rows}), 64)
            contexts.update(next(iter(cue_blind)))
        evaluation = {x for r in self.panel["keyed"] for x in [r["history"][0],r["history"][3],*r["delay"]]}
        self.assertEqual((len(contexts), len(evaluation)), (12, 128))
        self.assertTrue(contexts.isdisjoint(evaluation))
        self.assertTrue(self.used.isdisjoint(contexts | evaluation))

    def test_reject_reference_context_reuse(self):
        self.panel["references"][0]["history"][0] = self.panel["keyed"][0]["history"][0]
        with self.assertRaisesRegex(ValueError, "Reference"):
            validate(self.panel, self.used, self.excluded)

    def test_reject_unmatched_twin_or_domain(self):
        self.panel["keyed"][3]["history"][0] = self.panel["keyed"][4]["history"][0]
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            validate(self.panel, self.used, self.excluded)

    def test_reject_donor_crossing_context(self):
        self.panel["keyed"][1]["donor_trial_id"] = 2
        with self.assertRaisesRegex(ValueError, "Twin alignment"):
            validate(self.panel, self.used, self.excluded)

    def test_excludes_all_prior_positive_triples(self):
        control = self.panel["positive"]
        triples = {tuple(r["history"][1:]) for r in control}
        self.assertEqual(len(triples), 32)
        self.assertTrue(triples.isdisjoint(self.excluded))
        self.assertEqual(len(self.excluded), 186)
        old = min(self.excluded)
        for row in control[:2]:
            row["history"] = [row["cue_id"], *old]
        with self.assertRaisesRegex(ValueError, "Historical"):
            validate(self.panel, self.used, self.excluded)


if __name__ == "__main__":
    unittest.main()
