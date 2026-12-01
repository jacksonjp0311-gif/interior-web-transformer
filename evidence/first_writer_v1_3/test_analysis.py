"""Synthetic verification of paired controls, graph contrasts and decision boundaries."""
from copy import deepcopy
import unittest

from analyze import STAGES, gates, previous, writer_units


def twins():
    inputs, rows = [], []
    for domain, start in (("familiar",0), ("unseen",16384)):
        wins = [{"a":2., "b":0., "c":start}, {"a":0., "b":2., "c":start+1}]
        zero = {"a":0., "b":0., "c":start}
        for lane in range(2):
            i = len(inputs)
            row = dict(trial_id=i, donor_trial_id=i^1, domain=domain, context_id=4,
                       replicate="A", lane=lane, cue_id=start+lane)
            inputs.append(row)
            stages = {}
            for stage in STAGES:
                own = wins if stage in ("input", "value", "unit_value", "pooled_direction") else [zero,zero]
                stages[stage] = {"D":float(own[0] != own[1]), "own":own[lane], "swapped":own[lane^1], "zero":zero}
            rows.append(dict(row, stages=stages))
    return inputs, rows


def fixtures():
    inputs, rows = twins()
    u = writer_units(rows, inputs)["A"][4]
    own = {"a":2., "b":0., "c":0}
    partner = {"a":0., "b":2., "c":1}
    zero = {"a":0., "b":0., "c":0}
    p = [dict(inputs[i], scores={"own":p,"swapped":s,"zero":zero})
         for i,(p,s) in enumerate(((own,partner),(partner,own)))]
    pos = writer_units(p, inputs[:2], positive=True)["A"][4]
    return {name:previous.family({r:{0:unit} for r in ("A","B")},1,32)
            for name,unit in (("writer", u), ("positive", pos))}


class AnalysisTests(unittest.TestCase):
    def test_margin_ties_and_orientations(self):
        a = {"a":6., "b":2., "c":1}
        b = {"a":3., "b":3., "c":1}
        self.assertEqual(previous.outcomes(a,b,1,2), {"M":2., "two":.75, "c":.5})
        self.assertEqual(previous.outcomes(b,a,1,2), {"M":-2., "two":.25, "c":.5})

    def test_stage_contrasts_and_mirror(self):
        inputs, rows = twins()
        saved = writer_units(rows, inputs)["A"][4]
        self.assertEqual(saved["familiar/input-address/two"], .5)
        self.assertEqual(saved["familiar/input-value/two"], 0.)
        self.assertEqual(saved["unseen/pooled_direction-deposit/M"], 2.)
        self.assertEqual(saved["familiar/address/zero/two"], .5)
        self.assertEqual(saved["unseen/value/own-swapped/M"], 4.)
        self.assertEqual(saved["unseen/value/own-zero/c"], .5)
        self.assertEqual(saved["familiar/unit_value-pooled_direction/abs_two"], 0.)
        self.assertEqual(saved["familiar-unseen/input/two"], 0.)
        corrupt = deepcopy(rows)
        corrupt[0]["stages"]["value"]["swapped"] = corrupt[0]["stages"]["value"]["own"]
        with self.assertRaisesRegex(ValueError,"Donor or zero"):
            writer_units(corrupt,inputs)

    def test_requires_full_trials_and_stage_fields(self):
        inputs, rows = twins()
        for bad in (rows[:-1], rows+[rows[0]]):
            with self.assertRaisesRegex(ValueError,"identities or coverage"):
                writer_units(bad, inputs)
        del rows[2]["stages"]["mask"]
        with self.assertRaisesRegex(ValueError,"stage set"):
            writer_units(rows, inputs)

    def test_reject_nonfinite_scores_and_wrong_winner(self):
        for key,value in (("a",float("nan")),("c",-1),("c",1)):
            inputs, rows = twins()
            rows[0]["stages"]["input"]["own"][key] = value
            with self.assertRaises(ValueError):
                writer_units(rows,inputs)

    def test_shared_resampling_and_stratification(self):
        a = {0:{"x":0.,"y":0.},1:{"x":2.,"y":-2.}}
        b = {0:{"x":4.,"y":-4.},1:{"x":4.,"y":-4.}}
        sets = previous.family({"A":a,"B":b},2,500)
        pooled = sets["pooled"]["metrics"]
        self.assertEqual(pooled["x"]["mean"],2.5)
        self.assertEqual(pooled["x"]["ci95"],[2.,3.])
        self.assertEqual(pooled["y"]["ci95"],[-3.,-2.])
        self.assertEqual(pooled["x"]["five_number"],[0.,1.5,3.,4.,4.])

    def test_graph_and_independent_control(self):
        families = fixtures()
        decisions, diagnosis = gates(families)
        self.assertEqual(decisions["original_grammar"]["status"],"PASS")
        paths = diagnosis["familiar"]["paths"]
        self.assertEqual(paths["value"]["first_unqualified_stage"],"routed")
        self.assertEqual(paths["address_weights"]["first_unqualified_stage"],"address")
        self.assertEqual(paths["value"]["first_qualified_drop"],"value-routed")
        self.assertEqual(paths["address_mask"]["first_qualified_drop"],"input-address")
        self.assertNotIn("drop/familiar/mask-weights",decisions)
        self.assertEqual(decisions["measurement_sensitivity/unseen"]["status"],"PASS")
        del families["positive"]
        decisions,_ = gates(families)
        self.assertEqual(decisions["replicated_anchor/familiar"]["status"],"BLOCKED")
        self.assertEqual(decisions["measurement_sensitivity/unseen"]["status"],"BLOCKED")
        self.assertEqual(decisions["drop/unseen/value-routed"]["status"],"PASS")

    def test_replicate_and_direction_requirements(self):
        families = fixtures()
        b = families["writer"]["B"]["metrics"]
        b["familiar/unit_value-pooled_direction/abs_two"]["five_number"][-1] = .25
        b["unseen/unit_value-pooled_direction/M"]["mean"] = .002
        decisions,_ = gates(families)
        for d in ("familiar","unseen"):
            self.assertEqual(decisions["directional_agreement/"+d]["replications"],{"A":True,"B":False})
            self.assertEqual(decisions["preserved_value_discrimination/"+d]["status"],"BLOCKED")
            self.assertEqual(decisions["assay_rescue/"+d]["status"],"PASS")
        b["familiar/pooled_direction-deposit/two"]["ci95"][0] = 0.
        decisions,_ = gates(families)
        self.assertEqual(decisions["assay_rescue/familiar"]["status"],"FAIL")

    def test_zero_width_controls_and_strict_endpoints(self):
        families = fixtures()
        a = families["writer"]["A"]["metrics"]
        a["unseen/input/own/two"]["ci95"][0] = .5
        d,_ = gates(families)
        self.assertFalse(d["strong/unseen/input"]["replications"]["A"])
        self.assertEqual(d["replicated_anchor/unseen"]["status"],"BLOCKED")
        self.assertEqual(d["replicated_anchor/familiar"]["status"],"PASS")


if __name__ == "__main__":
    unittest.main()
