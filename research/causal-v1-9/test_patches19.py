"""CPU fixtures for teacher interventions, eligibility, controls and archive coverage."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import patches19 as p


def book(n=12):
    groups = []
    for i in range(n):
        a,b = 4+2*i,5+2*i
        rows = {}
        for assignment, (v,w) in enumerate(((a,b),(b,a))):
            facts = [1,v,2,w] if i % 2 == 0 else [2,w,1,v]
            rows[str(assignment)] = {"single": [1,v], "crossed": facts}
        groups.append({"group": i, "values": [a,b], "pad": 0, "storage": rows,
                       "candidates": list(range(32)), "questions": [[1,3], [2,3]]})
    return {"split": "dev", "groups": groups}


class ToyEngine:
    """Known sufficient last-position state; uses no model asset."""
    def __init__(self, stop_after=None):
        self.calls = 0
        self.stop_after = stop_after

    def call(self, ids, patch=None, capture=False):
        if self.stop_after is not None and self.calls >= self.stop_after:
            raise TimeoutError
        self.calls += 1
        assert len(ids) <= p.MAX_LANES and ids.numel() <= p.TOKEN_LIMIT
        batch, span = ids.shape
        h = torch.zeros(batch, span, 32)
        for i, seq in enumerate(ids.tolist()):
            answer = dict(zip(seq[:-2:2], seq[1:-2:2])).get(seq[-2], 0)
            h[i, -1, answer] = 10
        states = {}
        for layer in (7,14,21,28,34,40):
            key = f"L{layer}.post_mlp"
            if patch and key in patch:
                h = h.clone()
                h[:,patch[key]["positions"]] = patch[key]["values"]
            if capture:
                states[layer] = h.clone()
        logits = h[:,-1].clone()
        logits[:,0] += 5
        return logits, states


class TeacherTests(unittest.TestCase):
    def test_reciprocal_ground_truth_and_equal_position_ids(self):
        data = p.inputs(book(2))
        case = data[1,"crossed",1,0]
        twin = data[1,"crossed",1,1]
        self.assertEqual(case["intact"][:2], (2,7))
        self.assertEqual((case["target"], twin["target"]), (7,6))
        self.assertEqual(case["reset"], twin["reset"])
        self.assertNotEqual(case["intact"], twin["intact"])
        self.assertEqual(len(case["reset"]), len(case["intact"]))

    def test_joint_same_norm_random_and_prefix_positions(self):
        cases = p.inputs(book(1))
        trial = next(iter(cases))
        case = cases[trial]
        cache = p.capture(ToyEngine(), cases)
        site = p.Interface((28,34), "last2")
        positions = site.positions(len(case["reset"]),case["prefix"])
        def proposal(arm):
            return p.values_for(cache,case,site,arm,positions,trial)
        reset, donor, noise = (proposal(arm) for arm in ("same","correct","random"))
        self.assertTrue(torch.allclose((donor-reset).norm(), (noise-reset).norm()))
        self.assertFalse(torch.equal(noise, donor))
        self.assertTrue(torch.equal(noise, proposal("random")))
        self.assertEqual(p.PREFIX.positions(6,4), (0,1,2,3))
        self.assertEqual(positions,(2,3))

    def test_all_counterfactuals_and_smallest_sufficient_interface(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = p.run_sweep(ToyEngine(),book(),Path(tmp))
            lines = [json.loads(row) for row in (Path(tmp)/"teacher_predictions.jsonl").read_text().splitlines()]
        self.assertEqual(report["status"],"PASS")
        self.assertEqual(report["selected"]["name"],"L7.answer")
        self.assertTrue(all(report["wiring"].values()))
        self.assertEqual(len(lines),72*(2+5*(len(p.CANDIDATES)+len(p.WIRING)+1)))
        self.assertEqual(report["sites"]["L34.answer"]["crossed"]["group_success"],12)
        self.assertEqual(report["sites"]["L34.prefix"]["crossed"]["group_success"],0)
        joint = report["synergy"]["last2/crossed"]
        # Each perfectly redundant component already restores a margin of ten.
        self.assertTrue(np.isclose(joint["mean"],-10))
        samples=[r for r in lines if r["site"]=="L34.answer" and r["group"]==0 and r["task"]=="single"]
        for r in samples:
            if r["arm"]=="wrong":
                self.assertEqual(r["winner"], r["foil"])
                self.assertTrue(r["same_forward_as_reciprocal"])

    def test_timeout_preserves_partial_observations_without_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            result = p.run_sweep(ToyEngine(stop_after=17),book(),dest)
            self.assertEqual(result["reason"], "teacher_budget_incomplete")
            self.assertIsNone(result["selected"])
            self.assertTrue((dest/"teacher_predictions.jsonl").exists())
            with self.assertRaises(FileExistsError):
                p.run_sweep(ToyEngine(),book(),dest)

    def test_eligibility_counts_entire_groups_and_control_false_positives(self):
        cases = p.inputs(book())
        base, observation = {}, {}
        for key,c in cases.items():
            r={"margin":0,"winner":0}
            d={"margin":10,"winner":c["target"]}
            base[key]=[d,r]
            observation[key]={"correct":d,"random":dict(r),"wrong":dict(r),"zero":dict(r),
                              "same":dict(r,max_reset_logit_error=0)}
        for group in (0,1):
            key=(group,"crossed",0,0)
            observation[key]["random"]["winner"]=cases[key]["target"]
        report=p.judge(cases,base,observation)
        self.assertTrue(report["single"]["passes"])
        self.assertFalse(report["crossed"]["passes"])
        self.assertEqual(report["crossed"]["wrong_target_groups"]["random"],2)
        key=(0,"single",0,1)
        base[key][0] = {"margin":.5,"winner":cases[key]["target"]}
        self.assertEqual(p.judge(cases,base,observation)["single"]["group_success"],11)
