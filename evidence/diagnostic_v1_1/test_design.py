"""Input-only checks for the matched diagnostic design. No scorer or model is imported."""

from hashlib import sha256
import json
import unittest

from prepare import HERE, audit_design, audit_prior, build_design, encode_rows


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.inputs = [json.loads(line) for line in (HERE / "inputs.jsonl").read_bytes().splitlines()]
        self.refs = [json.loads(line) for line in (HERE / "references.jsonl").read_bytes().splitlines()]

    def test_frozen_replay_and_hashes(self):
        receipt = json.loads((HERE / "inputs-receipt.json").read_bytes())
        rebuilt = build_design()
        for rows, name in zip(rebuilt, ("inputs", "references")):
            frozen = (HERE / (name + ".jsonl")).read_bytes()
            self.assertEqual(encode_rows(rows), frozen)
            self.assertNotIn(b"\r", frozen)
            self.assertEqual(sha256(frozen).hexdigest(), receipt[name + "_sha256"])
        self.assertEqual(audit_design(self.inputs, self.refs), receipt["design"])
        self.assertEqual(audit_prior(HERE.parent), receipt["historical_exclusion"])

    def test_donor_must_be_opposite_lane_same_domain(self):
        self.inputs[0]["donor_trial_id"] = 2
        with self.assertRaisesRegex(ValueError, "donor"):
            audit_design(self.inputs, self.refs)

    def test_matching_requires_same_offsets_across_domains(self):
        a, b = self.inputs[2:4]
        a["cue_id"], b["cue_id"] = b["cue_id"], a["cue_id"]
        a["history"][2], b["history"][2] = a["cue_id"], b["cue_id"]
        with self.assertRaisesRegex(ValueError, "offsets"):
            audit_design(self.inputs, self.refs)

    def test_distractors_cannot_encode_labels_or_differ_between_twins(self):
        self.inputs[1]["delay2"][0] = self.inputs[1]["cue_id"]
        with self.assertRaisesRegex(ValueError, "neutral"):
            audit_design(self.inputs, self.refs)
        self.inputs[1]["delay2"] = self.inputs[0]["delay2"][::-1]
        with self.assertRaisesRegex(ValueError, "differ"):
            audit_design(self.inputs, self.refs)

    def test_reference_context_cannot_identify_candidate(self):
        self.refs[31]["history"][0], self.refs[31]["history"][3] = (
            self.refs[31]["history"][3], self.refs[31]["history"][0])
        with self.assertRaisesRegex(ValueError, "label"):
            audit_design(self.inputs, self.refs)

    def test_calibration_cannot_reuse_prototype_context(self):
        for row in self.refs[128:192]:
            row["history"][0] = self.refs[0]["history"][0]
            row["history"][3] = self.refs[0]["history"][3]
        with self.assertRaisesRegex(ValueError, "reuse"):
            audit_design(self.inputs, self.refs)

    def test_references_cannot_use_evaluation_neutrals(self):
        self.refs[0]["history"][0] = self.inputs[0]["history"][0]
        with self.assertRaisesRegex(ValueError, "pool"):
            audit_design(self.inputs, self.refs)

    def test_calibration_cannot_supply_additional_prototypes(self):
        self.refs[128]["role"] = "prototype"
        with self.assertRaisesRegex(ValueError, "role"):
            audit_design(self.inputs, self.refs)

    def test_trials_cannot_carry_supplemental_features(self):
        self.inputs[1]["answer_hint"] = self.inputs[1]["cue_id"]
        with self.assertRaisesRegex(ValueError, "schema"):
            audit_design(self.inputs, self.refs)


if __name__ == "__main__":
    unittest.main()
