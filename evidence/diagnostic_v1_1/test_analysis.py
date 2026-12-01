"""Exercise the diagnostic rules with invented contexts, banks scores and predictions."""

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


def fake_design():
    seeds = {k:(300+i, *v[1:]) for i,(k,v) in enumerate(prepare.DESIGN.items())}
    with patch.dict(prepare.DESIGN, seeds):
        return prepare.build_design()


def prediction(cues, lane, kind, full):
    lo, hi = cues
    if kind == "perfect":
        a, b = (3.0,-1.0) if lane == 0 else (-1.0,3.0)
    elif kind == "reversed":
        a, b = (-1.0,3.0) if lane == 0 else (3.0,-1.0)
    elif kind == "prefer_a":
        a, b = 17.0,11.0
    else:
        a = b = 0.0
    pick = min(((lo,a),(hi,b)),key=lambda item:(-item[1],item[0]))[0]
    p = dict(a=a,b=b,c=pick)
    if full:
        p["v"] = pick
    return p


def fake_scores(inputs, choose):
    rows = []
    for r in inputs:
        lane, i = r["lane"], r["trial_id"]
        cues = (inputs[i & ~1]["cue_id"], inputs[i | 1]["cue_id"])
        bank = {}
        for stage in analyze.STAGES:
            bank[stage] = {"D": 2.5}
            for reader in analyze.bank_readers(r["domain"]):
                kind = choose(r,stage,reader)
                bank[stage][reader] = {
                    mode: prediction(cues, 1-lane if mode == "swapped" else lane,
                                     "prefer_a" if mode == "zero" else kind, reader == "embed")
                    for mode in analyze.MODES}
        native = {}
        for arm in analyze.NATIVE:
            source = arm.split("_")[0]
            kind = "prefer_a" if arm.endswith("_zero") or arm == "untouched" else choose(r,"native",source)
            native[arm] = prediction(cues, 1-lane if arm.endswith("swapped") else lane, kind, True)
        rows.append(dict(r,bank=bank,native=native))
    return rows


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, cls.refs = fake_design()

    def report(self, rows, partial=False):
        return analyze.analyze(self.inputs,self.refs,rows,allow_partial=partial,draws=200)

    def test_margin_controls_ties_and_full_scope(self):
        def selector(_,stage,reader):
            return "perfect" if stage != "native" else "tie"
        rows = fake_scores(self.inputs,selector)
        random.Random(42).shuffle(rows)
        result = self.report(rows)
        fam = result["by_replicate"]["A"]["domains"]["familiar"]
        store = fam["bank"]["store"]
        self.assertEqual(store["template"]["own"]["M"]["mean"], 4)
        self.assertEqual(store["template"]["swapped"]["M"]["ci95"], [-4,-4])
        self.assertEqual(store["template"]["zero"]["balanced_2afc"]["mean"], .5)
        self.assertEqual(store["template"]["zero"]["M"]["mean"], 0)
        self.assertEqual(store["template"]["own_minus_swapped"]["M"]["ci95"], [8,8])
        self.assertEqual(store["template"]["own_minus_swapped"]["balanced_2afc"]["ci95"],[1,1])
        self.assertEqual(store["template"]["own_minus_zero"]["exact_c"]["ci95"],[.5,.5])
        self.assertEqual(store["embed"]["own_minus_zero"]["exact_v"]["ci95"],[.5,.5])
        self.assertNotIn("exact_v",store["ridge"]["own_minus_zero"])
        self.assertEqual(store["ridge"]["own"]["exact_c"]["hits"],32)
        self.assertNotIn("exact_v",store["ridge"]["own"])
        self.assertEqual(store["embed"]["own"]["exact_v"]["hits"],32)
        self.assertEqual(fam["native"]["write_own"]["balanced_2afc"]["ci95"], [.5,.5])
        self.assertNotIn("ridge",result["pooled_exploratory"]["domains"]["unseen"]["bank"]["store"])
        self.assertNotIn("ridge",result["pooled_exploratory"]["domain_contrasts"]["store"])
        self.assertTrue(result["qualification"]["both_replicates"]["by_domain"]["familiar"]["native_readout_failure"])
        self.assertEqual(store["D"]["quantiles"]["median"], 2.5)
        json.dumps(result,allow_nan=False)

    def test_decline_query_protection_and_domain_divergence(self):
        def selector(r,stage,reader):
            if r["domain"] == "unseen" or stage == "post_write" or reader == "write":
                return "prefer_a"
            return "perfect"
        result = self.report(fake_scores(self.inputs,selector))
        fam = result["qualification"]["both_replicates"]["by_domain"]["familiar"]
        self.assertTrue(fam["query_interference"])
        self.assertFalse(fam["native_readout_failure"])
        self.assertTrue(fam["material_template_decline"]["pre_minus_post_write"])
        self.assertFalse(fam["material_template_decline"]["store_minus_d1"])
        self.assertTrue(result["qualification"]["both_replicates"]["familiar_minus_unseen"]["store"]["template"])
        q = result["by_replicate"]["B"]["domains"]["familiar"]["native_readonly_minus_standard"]
        self.assertEqual(q["readonly_own_minus_write_own"]["balanced_2afc"]["ci95"],[.5,.5])
        controls = result["by_replicate"]["B"]["domains"]["familiar"]["native_paired_controls"]
        self.assertEqual(controls["intact_minus_write_own"]["balanced_2afc"]["ci95"],[.5,.5])
        self.assertEqual(controls["intact_minus_untouched"]["exact_v"]["ci95"],[.5,.5])
        self.assertEqual(controls["oracle_minus_intact"]["M"]["ci95"],[0,0])

    def test_independent_contexts_replicate_gate_and_calibration_sign(self):
        def selector(r,stage,reader):
            return "perfect" if r["replicate"]=="A" else "reversed"
        result = self.report(fake_scores(self.inputs,selector))
        key = "strong_bank"
        self.assertTrue(result["qualification"]["per_replicate"]["A"]["by_domain"]["unseen"][key]["d2"]["template"]["met"])
        self.assertFalse(result["qualification"]["both_replicates"]["by_domain"]["unseen"][key]["d2"]["template"])
        data = result["pooled_exploratory"]["domains"]["unseen"]["bank"]["d2"]["template"]["own"]
        # Exactly one positive and one negative replicate are always represented equally.
        self.assertEqual(data["M"]["ci95"],[0,0])
        self.assertEqual(data["balanced_2afc"]["ci95"],[.5,.5])
        # The same context's two domains share their draw. Differencing them cancels exactly.
        self.assertEqual(result["pooled_exploratory"]["domain_contrasts"]["d2"]["template"]["ci95"],[0,0])
        w = analyze.draw_weights([16],200)
        x = np.arange(16,dtype=float)
        sample = np.random.default_rng(analyze.SEED).choice(x,size=(200,16)).mean(axis=1)
        np.testing.assert_array_equal(w @ x / 16,sample)
        # Mean accuracy exactly at its inclusive gate can qualify, but a zero margin
        # lower bound and a chance-level accuracy lower bound each invalidate it.
        m = {"balanced_2afc":{"mean":.65,"ci95":[.51,.9]}, "M":{"ci95":[.01,.5]}}
        self.assertTrue(analyze.strong(m)["met"])
        m["M"]["ci95"][0] = 0
        self.assertFalse(analyze.strong(m)["met"])
        m["M"]["ci95"][0], m["balanced_2afc"]["ci95"][0] = .1,.5
        self.assertFalse(analyze.strong(m)["met"])
        self.assertTrue(analyze.material({"mean":.10,"ci95":[.01,.19]}))
        self.assertFalse(analyze.material({"mean":.10,"ci95":[0,.19]}))

    def test_partial_contexts_and_validation(self):
        rows = fake_scores(self.inputs,lambda *_:"perfect")[:4]
        partial = self.report(rows[::-1],partial=True)
        self.assertEqual(partial["status"],"partial_descriptive_only")
        self.assertNotIn("qualification",partial)
        self.assertNotIn("ci95",partial["pooled_exploratory"]["domains"]["unseen"]["native"]["intact"]["M"])
        for bad in (rows[:2], rows+rows):
            with self.assertRaises(ValueError):
                self.report(bad,partial=True)
        with self.assertRaises(ValueError):
            self.report(rows)
        corrupt = copy.deepcopy(rows)
        corrupt[1]["bank"]["store"]["ridge"]["swapped"]["a"] += 1
        with self.assertRaisesRegex(ValueError,"donor"):
            self.report(corrupt,partial=True)
        corrupt = copy.deepcopy(rows)
        corrupt[0]["bank"]["post_readonly"]["D"] = 3
        with self.assertRaisesRegex(ValueError,"retained or read-only"):
            self.report(corrupt,partial=True)
        for arm in ("readonly_zero","write_swapped","untouched"):
            corrupt = copy.deepcopy(rows)
            corrupt[0]["native"][arm]["v"] = 10000
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                self.report(corrupt,partial=True)
        p = {"a":1.0,"b":1.0,"c":9,"v":9}
        with self.assertRaisesRegex(ValueError,"winner versus twin"):
            analyze.check_prediction(p,(7,9),range(32),True,"test")


if __name__ == "__main__":
    unittest.main()
