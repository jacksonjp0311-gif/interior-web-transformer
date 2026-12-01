"""Regression fixtures for the independent read-channel archive verifier."""
from copy import deepcopy
from pathlib import Path
import unittest
import importlib.util
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("independent_recount", HERE/"verify_archive.py")
recount = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recount)

class Recount(unittest.TestCase):
    def test_label_order_in_both_lanes(self):
        left, right = {"cue_id":65538, "lane":0}, {"cue_id":65543, "lane":1}
        logits = list(range(32))
        raw = dict(scores=logits,a=2,b=7,c=65567)
        self.assertEqual(recount.score(left,right,raw)["M"],-5)
        self.assertEqual(recount.score(right,left,raw)["M"],5)
        for change in ({"a":7},{"c":65543},{"scores":logits[:31]}):
            with self.assertRaises(ValueError):
                recount.score(right,left,raw|change)

    def test_context_centers_and_intervals(self):
        block = {j:{"margin":2*j} for j in range(16)}
        ix=np.random.default_rng(150511).integers(0,16,(41,16))
        values=np.arange(16)*2
        record=dict(mean=15,ci95=np.percentile(values[ix].mean(axis=1),[2.5,97.5]),
                    five_number=np.percentile(values,[0,25,50,75,100]))
        self.assertEqual(recount.quantile_check([block],{"margin":record},41),1)
        changed=deepcopy(record)
        changed["ci95"][0]+=.25
        with self.assertRaises(ValueError):
            recount.quantile_check([block],{"margin":changed},41)

    def test_empirical_bounds_have_expected_endpoints(self):
        self.assertEqual(recount.entropy_error(1),0)
        self.assertEqual(recount.entropy_error(0.5),1)
