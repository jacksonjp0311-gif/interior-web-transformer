"""Regression tests for the arithmetic replay. Fixtures contain only synthetic IDs."""

import math
import unittest

from archived_math import audit, check_vector_bound, fano_lower_bits, paired_nll_ratio, probe_summary


def decoder_rows():
    rows = []
    for context, fillers in enumerate(([33, 35, 37], [39, 41, 43])):
        for cue in range(2):
            rows.append({
                "split": "test", "row": len(rows), "group_id": context,
                "filler_ids": fillers, "cue_id": cue, "prediction": cue,
                "runner_up": 1 - cue, "margin": 0.5,
            })
    return rows


def native_rows():
    rows = []
    for lane, swapped_probability in enumerate((0.125, 0.25)):
        other = 1 - lane
        scores = {}
        for arm, probability, prediction in (
            ("correct", 0.5, lane), ("swapped", swapped_probability, other),
            ("untouched", 0.125, 2), ("mean", 0.125, 2),
        ):
            scores[arm] = {
                "nll": -math.log(probability), "prediction": prediction, "correct": prediction == lane,
            }
        rows.append({
            "pair_id": 0, "lane_id": lane, "trial_id": lane,
            "cue_id": lane, "donor_cue_id": other, "donor_trial_id": other,
            "filler_ids": [34, 36, 58, 36], "bank_l2_to_donor": 1.0,
            "donor_mirror_max_abs_logit_error": 0.0, "scores": scores,
        })
    return rows


class ProbeTests(unittest.TestCase):
    def test_fano_perfect_and_uniform_chance(self):
        self.assertAlmostEqual(fano_lower_bits(32, 0.0), 5.0)
        self.assertAlmostEqual(fano_lower_bits(32, 31 / 32), 0.0)
        summary = probe_summary(decoder_rows(), classes=2, contexts=2)
        self.assertEqual(summary["hits"], 4)
        self.assertAlmostEqual(summary["lower_bound_bits"], 1.0)

    def test_globally_balanced_but_unbalanced_within_each_context(self):
        rows = decoder_rows()
        # Two of each label overall, yet neither context contains the entire alphabet.
        rows[1]["cue_id"] = 0
        rows[2]["cue_id"] = 1
        with self.assertRaises(ValueError):
            probe_summary(rows, classes=2, contexts=2)

    def test_mixed_or_reused_distractor_triples(self):
        rows = decoder_rows()
        rows[0]["filler_ids"] = rows[2]["filler_ids"]
        with self.assertRaises(ValueError):
            probe_summary(rows, classes=2, contexts=2)
        rows[1]["filler_ids"] = rows[2]["filler_ids"]
        with self.assertRaises(ValueError):
            probe_summary(rows, classes=2, contexts=2)

    def test_out_of_range_cue_or_prediction(self):
        for field in ("cue_id", "prediction"):
            with self.subTest(field=field):
                rows = decoder_rows()
                rows[0][field] = 2
                with self.assertRaises(ValueError):
                    probe_summary(rows, classes=2, contexts=2)


class NativeTests(unittest.TestCase):
    def test_geometric_ratio_and_interval_orientation(self):
        # Correct / swapped is 4 on one cue and 2 on the other.
        result = paired_nll_ratio(native_rows(), (math.log(2), math.log(4)))
        self.assertAlmostEqual(result["delta_nats"], math.log(8) / 2)
        self.assertAlmostEqual(result["ratio"], math.sqrt(8))
        self.assertAlmostEqual(result["ratio_ci95"][0], 2)
        self.assertAlmostEqual(result["ratio_ci95"][1], 4)

    def test_donor_pair_integrity(self):
        for field, value in (
            ("donor_trial_id", 0), ("donor_cue_id", 0),
            ("pair_id", 1), ("lane_id", 1), ("filler_ids", [35, 36, 58, 36]),
        ):
            with self.subTest(field=field):
                rows = native_rows()
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    paired_nll_ratio(rows, (0.0, 2.0))
        with self.assertRaises(ValueError):
            paired_nll_ratio(native_rows()[:1], (0.0, 2.0))

    def test_invalid_likelihood(self):
        rows = native_rows()
        rows[0]["scores"]["swapped"]["nll"] = float("nan")
        with self.assertRaises(ValueError):
            paired_nll_ratio(rows, (0.0, 2.0))


class VectorTests(unittest.TestCase):
    def test_aligned_cap_attains_bound_from_large_initial_norm(self):
        actual, triangle, closed = check_vector_bound((2, 0), [(1, 0), (1, 0)], 0.5, 1)[-1]
        for value in (actual, triangle, closed):
            self.assertAlmostEqual(value, 1.25)

    def test_orthogonal_vectors_make_triangle_strict(self):
        actual, triangle, closed = check_vector_bound((1, 0), [(0, 1)], 0.5, 1)[-1]
        self.assertAlmostEqual(actual, math.sqrt(0.5))
        self.assertLess(actual, triangle)
        self.assertAlmostEqual(triangle, 1)
        self.assertAlmostEqual(closed, 1)

    def test_zero_and_zero_decay(self):
        zero = check_vector_bound((0, 0), [(0, 0)], 0.9, 0)[-1]
        self.assertEqual(tuple(zero), (0, 0, 0))
        actual, triangle, closed = check_vector_bound((9, 0), [(0, 2)], 0, 2)[-1]
        for value in (actual, triangle, closed):
            self.assertAlmostEqual(value, 2)

    def test_invalid_vector_inputs(self):
        for initial, deposits, decay, cap in (
            ((0, 0), [(1,)], 0.5, 1), ((0, 0), [(1, 1)], 0.5, 1),
            ((0,), [(0,)], -0.1, 1), ((0,), [(0,)], 1.0, 1),
            ((0,), [(0,)], 0.5, -1), ((float("inf"),), [(0,)], 0.5, 1),
            ((0,), [(float("nan"),)], 0.5, 1),
        ):
            with self.subTest(initial=initial, deposits=deposits, decay=decay, cap=cap):
                with self.assertRaises(ValueError):
                    check_vector_bound(initial, deposits, decay, cap)


class ArchiveTests(unittest.TestCase):
    def test_saved_observations_and_endpoints(self):
        report = audit()
        probe = report["probe"]
        self.assertEqual(probe["hits"], 558)
        self.assertEqual(probe["cues_per_class"], [24] * 32)
        # H(cue) less the conditional-entropy upper bound for the saved classifier.
        expected_bits = 5 + 558 / 768 * math.log2(558 / 768) + 210 / 768 * math.log2(210 / (31 * 768))
        self.assertAlmostEqual(probe["lower_bound_bits"], expected_bits, places=12)
        native = report["native"]
        self.assertEqual(native["pairs"], 50)
        self.assertEqual(native["native_hits"], {"correct": 1, "swapped": 1, "untouched": 1, "mean": 0})
        self.assertAlmostEqual(native["delta_nats"], 0.023066603147930236, places=12)
        self.assertAlmostEqual(native["ratio"], 1.023334694589568, places=12)
        self.assertAlmostEqual(native["ratio_ci95"][0], 0.9955931607983509, places=12)
        self.assertAlmostEqual(native["ratio_ci95"][1], 1.0601924101012172, places=12)
        self.assertAlmostEqual(native["ratio_from_rounded_nats"], math.exp(0.0231), places=12)
        for actual, nats in zip(native["ratio_ci95_from_rounded_nats"], (-0.0044, 0.0585)):
            self.assertAlmostEqual(actual, math.exp(nats), places=12)
        self.assertIn("vector", report)


if __name__ == "__main__":
    unittest.main()
