"""Offline tests with invented predictions and input seeds different from the study's."""

import copy
import json
import random
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import analyze, prepare
else:
    import analyze
    import prepare


def fake_inputs():
    alternate = {name: (7000+i, start, neutral, extra)
                 for i, (name, (_, start, neutral, extra)) in enumerate(prepare.DESIGN.items())}
    with patch.dict(prepare.DESIGN, alternate):
        return prepare.replicate("A", 0) + prepare.replicate("B", 25)


def fake_scores(inputs, *, failed_rep=None, full_output=True):
    saved = []
    for row in inputs:
        rep = row["replicate"]
        cue = row["cue_id"]
        twin = inputs[row["donor_trial_id"]]["cue_id"]
        start = analyze.REPLICATES[rep][0]
        miss = next(i for i in range(start, start+32) if i not in (cue, twin, row["other_cue_id"]))
        wrong_fact = row["other_cue_id"] or miss
        win, swapped = (miss, miss) if rep == failed_rep else (cue, twin)
        restricted = dict(embed=win, embed_swapped=swapped, embed_zero=miss, native=miss,
                          native_swapped=miss, native_zero=miss, untouched=miss, full=wrong_fact,
                          oracle=cue, delta=cue, delta_swapped=twin, template=cue,
                          template_swapped=twin, template_at_write=cue, template_at_write_swapped=twin)
        scores = {arm: {"c": value} for arm, value in restricted.items()}
        for arm in analyze.NATIVE_ARMS:
            scores[arm]["v"] = restricted[arm] if full_output else 5
        saved.append(dict(row, scores=scores, bank_after_history_l2=2.0, bank_before_query_l2=1.0,
                          bank_bytes=256, max_abs_own_minus_swapped_logit=0.25,
                          target_logp_own_minus_swapped=-0.5, extra_fixture_diagnostic="allowed"))
    return saved


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = fake_inputs()

    def report(self, rows, **kwargs):
        return analyze.analyze(self.inputs, rows, draws=1000, **kwargs)

    def test_positive_stages_counts_and_strata(self):
        rows = fake_scores(self.inputs)
        random.Random(99).shuffle(rows)
        result = self.report(rows)
        self.assertTrue(result["qualification"]["unrestricted_qualified"])
        for label, group in result["by_replicate"].items():
            self.assertEqual((group["streams"], group["pairs"]), (50,25))
            for scope in analyze.ARMS:
                self.assertEqual(group["estimates"][scope]["embed_minus_embed_swapped"],
                                 {"estimate": 1.0, "ci95": [1.0, 1.0]})
                self.assertEqual(group["hits"][scope]["oracle"], 50)
                self.assertEqual(group["hits"][scope]["full"], 0)
                n_two = group["strata"]["fact_count"]["2"]["streams"]
                self.assertEqual(group["other_fact_intrusions"]["counts"][scope]["full"], n_two)
            for factor in analyze.FACTORS:
                self.assertEqual(sum(d["streams"] for d in group["strata"][factor].values()), 50)
        pooled = result["pooled"]
        self.assertEqual(pooled["diagnostics"]["bank_bytes"]["mean"], 256)
        self.assertEqual(pooled["diagnostics"]["target_logp_own_minus_swapped"]["min"], -0.5)
        self.assertNotIn("template", pooled["hits"]["unrestricted"])
        self.assertEqual(pooled["two_minus_one_fact_accuracy_exploratory"]["restricted"]["full"], 0)
        json.dumps(result, allow_nan=False)

    def test_qualification_requires_each_replicate_and_distinguishes_full_scope(self):
        one_bad = self.report(fake_scores(self.inputs, failed_rep="B"))
        self.assertFalse(one_bad["qualification"]["restricted_primary_qualified"])
        self.assertFalse(one_bad["qualification"]["unrestricted_qualified"])
        self.assertTrue(one_bad["qualification"]["by_replicate"]["A"]["restricted_primary_met"])
        self.assertEqual(one_bad["pooled"]["hits"]["restricted"]["template"], 100)
        pooled = one_bad["pooled"]["estimates"]["restricted"]["embed_minus_embed_swapped"]
        # Every A pair has difference +1 and every B pair has zero. A pooled,
        # unstratified bootstrap would have produced a nondegenerate interval.
        self.assertEqual(pooled, {"estimate": 0.5, "ci95": [0.5, 0.5]})
        restricted_only = self.report(fake_scores(self.inputs, full_output=False))
        self.assertTrue(restricted_only["qualification"]["restricted_primary_qualified"])
        self.assertFalse(restricted_only["qualification"]["unrestricted_qualified"])

    def test_bootstrap_pair_unit_seed_and_direction(self):
        rows = fake_scores(self.inputs)
        a = rows[:50]
        effects = [1]*10 + [-1]*5 + [0]*10
        for row in a:
            scores = row["scores"]
            effect = effects[row["pair_id"]]
            if effect == -1:
                scores["embed"], scores["embed_swapped"] = scores["embed_swapped"], scores["embed"]
            elif effect == 0:
                scores["embed"] = scores["embed_swapped"] = scores["embed_zero"]
        result = self.report(rows)
        rng = np.random.default_rng(analyze.SEED)
        sample = rng.choice(effects, (1000,25), replace=True).mean(axis=1)
        val = result["by_replicate"]["A"]["estimates"]["restricted"]["embed_minus_embed_swapped"]
        self.assertEqual(val["estimate"], 0.2)
        np.testing.assert_allclose(val["ci95"], np.quantile(sample,[0.025,0.975]))

    def test_template_loss_between_history_and_query(self):
        rows = fake_scores(self.inputs)
        for row in rows:
            if row["delay_chunks"]:
                scores = row["scores"]
                miss = scores["native_zero"]["c"]
                scores["template"] = scores["template_swapped"] = {"c": miss}
        result = self.report(rows)
        change = result["pooled"]["delayed_template_change"]
        delayed = [r["trial_id"] for r in rows if r["delay_chunks"]]
        self.assertEqual(change["lost_trial_ids"], delayed)
        self.assertEqual(change["gained_trial_ids"], [])
        self.assertEqual((change["accuracy_difference"], change["ci95"]), (-1,[-1,-1]))

    def test_invalid_donors_winners_and_control_mirrors(self):
        for arm in ("embed_swapped", "native_swapped", "delta_swapped", "template_swapped",
                    "template_at_write_swapped", "untouched", "embed_zero", "native_zero"):
            with self.subTest(arm=arm):
                rows = fake_scores(self.inputs)
                score = rows[0]["scores"][arm]
                token = 256+(score["c"]+1-256)%32
                rows[0]["scores"][arm] = {k: token for k in score}
                with self.assertRaises(ValueError):
                    self.report(rows)
        for field, value in (("c",255), ("v",-1), ("v",True), ("v",257)):
            rows = fake_scores(self.inputs)
            rows[0]["scores"]["oracle"] = {"c": 256, "v": 256}
            rows[0]["scores"]["oracle"][field] = value
            with self.subTest(field=field,value=value), self.assertRaises(ValueError):
                self.report(rows)

    def test_partial_rows_and_changed_inputs(self):
        rows = fake_scores(self.inputs)[8:10]
        partial = self.report(rows[::-1], allow_partial=True)
        self.assertEqual(partial["status"], "partial_descriptive_only")
        self.assertEqual(partial["pooled"]["streams"], 2)
        self.assertNotIn("qualification", partial)
        self.assertNotIn("estimates", partial["by_replicate"]["A"])
        for sample in (rows, rows[:1], rows + rows):
            with self.assertRaises(ValueError):
                self.report(sample, allow_partial=(sample is not rows))
        damaged = copy.deepcopy(rows)
        damaged[0]["history"][0] += 1
        with self.assertRaisesRegex(ValueError,"committed input"):
            self.report(damaged, allow_partial=True)
        bad_manifest = copy.deepcopy(self.inputs)
        bad_manifest[0]["donor_trial_id"] += 4
        with self.assertRaisesRegex(ValueError,"donor"):
            analyze.analyze(bad_manifest, rows, True)


if __name__ == "__main__":
    unittest.main()
