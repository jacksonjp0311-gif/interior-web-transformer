"""Unit checks for the v1.8 measurement. They do not load Qwen or score a panel."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decide
import gates
import margin
import packet_obs
import probes
import sequences
import trace
import verify_obs
from preregistered import (
    CONTROL_NULL_MAX,
    MIN_DENOM,
    ORACLE_SITES,
    QUALIFYING_SITES,
    published_ends,
    site_role,
)


class MarginTests(unittest.TestCase):
    def test_margin_matches_a_bias_free_head(self):
        h = torch.tensor([0.2, -0.5, 0.25, 1.5])
        weight = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0]])
        logits = torch.nn.functional.linear(h, weight)
        self.assertAlmostEqual(float(margin.binary_margin(h, weight[2], weight[0])), float(logits[2] - logits[0]))

    def test_bias_enters_once(self):
        h = torch.tensor([1.0, 0.0, 0.0])
        u1, u2 = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])
        self.assertAlmostEqual(float(margin.binary_margin(h, u1, u2, 0.3, -0.1)), 1.4)

    def test_crossed_d_cancels_additive_shifts_and_matches_true_foil(self):
        base = (4.0, 1.0, 2.0, 8.0)
        plain, shifted = margin.additive_cancelled(0.7, -0.2, base)
        self.assertAlmostEqual(plain, shifted)
        self.assertAlmostEqual(plain, margin.true_foil_mean(*base))
        self.assertAlmostEqual(plain, (4 - 1 - 2 + 8) / 4)

    def test_restoration_keeps_extremes_and_blocks_a_small_gap(self):
        self.assertAlmostEqual(margin.restoration(2.0, 0.0, 1.0, MIN_DENOM), 2.0)
        self.assertAlmostEqual(margin.restoration(-1.0, 0.0, 2.0, MIN_DENOM), -0.5)
        self.assertIsNone(margin.restoration(5.0, 0.0, 0.5, MIN_DENOM))


class ProbeTests(unittest.TestCase):
    def test_measurable_site_survives_holdout(self):
        rows = []
        for group in range(8):
            rows.append(dict(
                group=group, template=group % 4, identity=group, margin=1.0 + 0.01 * group, target=1.0,
            ))
        judged = probes.judge_site(rows, identity_accuracy=1.0, shuffle_accuracy=0.5, random_accuracies=[0.5] * 8)
        self.assertEqual(judged["status"], "MEASURABLE")
        self.assertFalse(judged["information_absent"])

    def test_failed_intact_control_is_unmeasurable(self):
        rows = [dict(group=i, template=i % 4, identity=i, margin=0.01 * ((-1) ** i), target=1.0) for i in range(8)]
        judged = probes.judge_site(rows, identity_accuracy=1.0, shuffle_accuracy=0.5, random_accuracies=[0.5] * 8)
        self.assertEqual(judged["status"], "UNMEASURABLE")
        self.assertFalse(judged["information_absent"])

    def test_shuffled_control_invalidates_the_apparatus(self):
        rows = [dict(group=i, template=i % 4, identity=i, margin=1.0, target=1.0) for i in range(8)]
        judged = probes.judge_site(rows, 1.0, CONTROL_NULL_MAX + 0.1, [0.5] * 8)
        self.assertEqual(judged["status"], "INVALID_PROBE")

    def test_identity_direction_is_positive(self):
        plus, minus = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
        direction = probes.identity_direction(plus, minus)
        self.assertGreater(probes.alignment(direction, plus, minus), 0)


class GateTests(unittest.TestCase):
    def _record(self, **overrides):
        base = dict(
            aligned=True, denom_ok=True, R=0.8, donor_match=True, random_R=0.0,
            random_donor_match=False, same_history_changed=False, zero_donor_match=False,
            wrong_history_true_match=False,
        )
        base.update(overrides)
        return base

    def test_oracle_success_does_not_license_a_bridge(self):
        report = gates.causal_site([self._record() for _ in range(6)], "final_norm")
        self.assertEqual(report["status"], "ORACLE_ONLY")
        self.assertFalse(report["memory_site"])
        self.assertEqual(site_role("final_norm"), "oracle")
        self.assertTrue(set(QUALIFYING_SITES).isdisjoint(ORACLE_SITES))

    def test_qualifying_site_passes_only_with_controls(self):
        report = gates.causal_site([self._record() for _ in range(6)], "L7.post_mlp")
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["memory_site"])
        weak = gates.causal_site([self._record(R=0.1, donor_match=False) for _ in range(6)], "L7.post_mlp")
        self.assertEqual(weak["status"], "FAIL")
        self.assertFalse(weak["memory_site"])

    def test_same_history_change_is_an_invalid_patch(self):
        report = gates.causal_site([self._record(same_history_changed=True) for _ in range(6)], "L14.post_mlp")
        self.assertEqual(report["status"], "INVALID_PATCH")

    def test_native_gate_blocks_without_intact_competence(self):
        status, reason = gates.native_memory_gate(1.0, 1.0, 0.5, 0.1, 0.1, 0.1)
        self.assertEqual((status, reason), ("BLOCKED", "intact_competence"))
        status, reason = gates.native_memory_gate(0.5, 0.25, 0.8, 0.1, 0.1, 0.1)
        self.assertEqual(status, "PASS")

    def test_campaign_stops_at_the_first_unresolved_failure(self):
        early = gates.campaign_decision(0.5, True, [], None)
        self.assertEqual(early["failure"], "intact_single_fact_below_80")
        wiring = gates.campaign_decision(1.0, False, [], None)
        self.assertEqual(wiring["failure"], "final_norm_wiring")
        no_site = gates.campaign_decision(1.0, True, [{"role": "qualifying", "site": "L7.post_mlp", "memory_site": False}], None)
        self.assertEqual(no_site["failure"], "no_qualifying_causal_site")
        self.assertEqual(no_site["bridge"], "not_run")

    def test_block_ends_are_partial_sums_of_the_published_widths(self):
        self.assertEqual(published_ends(), (7, 14, 21, 28, 34, 40))
        self.assertEqual(QUALIFYING_SITES, ("L7.post_mlp", "L14.post_mlp", "L21.post_mlp", "L28.post_mlp", "L34.post_mlp"))
        self.assertNotIn("L40.post_mlp", QUALIFYING_SITES)

    def test_retention_uses_the_published_difference(self):
        self.assertEqual(gates.retention_gate(0.8, 1.0), "PASS")
        self.assertEqual(gates.retention_gate(0.79, 1.0), "FAIL")
        self.assertEqual(gates.retention_gate(0.0, 0.0), "BLOCKED")


class RecordTests(unittest.TestCase):
    def test_restoration_record_keeps_donor_and_controls(self):
        record = decide.build_record(
            2.0, 0.0, 1.0, 5, 5, 0.1, 9, 3, 3, 7, 4, 1, True, MIN_DENOM,
        )
        self.assertAlmostEqual(record["R"], 2.0)
        self.assertTrue(record["donor_match"])
        self.assertFalse(record["random_donor_match"])
        self.assertFalse(record["same_history_changed"])
        self.assertFalse(record["zero_donor_match"])
        self.assertFalse(record["wrong_history_true_match"])
        self.assertIsNone(decide.build_record(
            5.0, 0.0, 0.5, 1, 1, 0.0, 1, 1, 1, 1, 1, 1, True, MIN_DENOM,
        )["R"])

    def test_write_recurrence_tolerance(self):
        prior = torch.tensor([1.0, 2.0])
        deposit = torch.tensor([3.0, 0.0])
        actual = 0.9 * prior + 0.1 * deposit
        ok, peak = packet_obs.recurrence_ok(actual, prior, deposit)
        self.assertTrue(ok)
        self.assertLess(peak, 1e-6)
        self.assertFalse(packet_obs.recurrence_ok(actual + 1.0, prior, deposit)[0])

    def test_replay_does_not_promote_an_oracle(self):
        rows = [{
            "site": "final_norm",
            "record": dict(
                aligned=True, denom_ok=True, R=1.0, donor_match=True, random_R=0.0,
                random_donor_match=False, same_history_changed=False, zero_donor_match=False,
                wrong_history_true_match=False,
            ),
        } for _ in range(6)]
        report = verify_obs.causal_reports(rows)["final_norm"]
        self.assertEqual(report["status"], "ORACLE_ONLY")
        self.assertFalse(report["memory_site"])


class SequenceTests(unittest.TestCase):
    def test_position_match_and_genuine_reset(self):
        ctx = {
            "key_ids": [3, 4],
            "queries": [[3, 9], [4, 9]],
            "position_prefix": [1, 1, 1, 1],
            "form": {
                "single": {"histories": [[8, 3, 5, 2]], "value_positions": [2]},
                "single_donor": {"histories": [[8, 3, 6, 2]], "value_positions": [2]},
                "A": {"histories": [[8, 3, 5, 2], [8, 4, 6, 2]], "value_positions": [2, 2]},
                "C": {"histories": [[8, 3, 6, 2], [8, 4, 5, 2]], "value_positions": [2, 2]},
            },
        }
        intact = sequences.intact_single(ctx)
        matched = sequences.matched_reset(ctx)
        self.assertTrue(trace.query_alignment(intact, matched, ctx["queries"][0]))
        self.assertFalse(trace.query_alignment(intact, sequences.genuine_reset(ctx), ctx["queries"][0]))
        self.assertEqual(sequences.value_index(ctx), 2)
        positions = sequences.history_positions(ctx, intact)
        self.assertEqual(positions["history_key"], 1)
        self.assertEqual(positions["value"], 2)
        self.assertEqual(positions["query_key"], 4)
        self.assertEqual(positions["answer"], 5)
        self.assertEqual(sequences.key_index(ctx, intact, 0), 4)
        crossed_a = sequences.crossed(ctx, "A", 0)
        crossed_c = sequences.crossed(ctx, "C", 0)
        self.assertTrue(trace.query_alignment(crossed_a, crossed_c, ctx["queries"][0]))
        self.assertEqual(sorted(crossed_a), sorted(crossed_c))


class TraceTests(unittest.TestCase):
    def test_unpatched_layer_matches_the_reference(self):
        layer = _FakeLayer()
        hidden = torch.randn(2, 5, 4)
        angles = (torch.zeros(5, 1, 2), torch.ones(5, 1, 2))
        left = trace.layer_forward(layer, hidden, angles, 0)
        right = trace.reference_layer(layer, hidden, angles)
        self.assertTrue(torch.allclose(left, right))

    def test_patch_replaces_only_the_named_positions(self):
        hidden = torch.zeros(1, 4, 3)
        values = torch.ones(1, 2, 3)
        out = trace.patch_at(hidden, "L7.post_mlp", {"L7.post_mlp": {"positions": torch.tensor([1, 3]), "values": values}})
        self.assertTrue(torch.equal(out[0, 0], torch.zeros(3)))
        self.assertTrue(torch.equal(out[0, 1], torch.ones(3)))
        self.assertTrue(torch.equal(out[0, 2], torch.zeros(3)))

    def test_query_alignment_requires_the_same_absolute_index(self):
        query = [7, 8]
        self.assertTrue(trace.query_alignment([1, 2, 7, 8], [3, 4, 7, 8], query))
        self.assertFalse(trace.query_alignment([1, 2, 7, 8], [7, 8], query))
        self.assertFalse(trace.query_alignment([7, 8, 1], [7, 8, 1], query))

    def test_random_control_matches_the_donor_norm(self):
        delta = torch.tensor([3.0, 4.0])
        draw = trace.same_norm_random(delta, torch.Generator().manual_seed(4))
        self.assertAlmostEqual(float(draw.norm()), 5.0, places=5)

    def test_negative_logit_index_keeps_the_last_position(self):
        hidden = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
        last = trace.select_scored_hidden(hidden, -1)
        self.assertEqual(tuple(last.shape), (1, 1, 3))
        self.assertTrue(torch.equal(last, hidden[:, 3:4]))
        self.assertTrue(torch.equal(trace.select_scored_hidden(hidden, None), hidden))
        self.assertTrue(torch.equal(trace.select_scored_hidden(hidden, 1), hidden[:, 1:2]))
        with self.assertRaises(IndexError):
            trace.select_scored_hidden(hidden, -5)


class _FakeLayer:
    is_delta = False
    config = type("C", (), {"eps": 1e-6})()
    attn_norm_weight = torch.ones(4)
    post_attention_norm_weight = torch.ones(4)

    def attention(self, x, angles):
        return x * 0.1

    def moe(self, x):
        return x * 0.2


if __name__ == "__main__":
    unittest.main()
