"""Mutations that would reverse a v1.9 verdict must fail offline verification."""
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import verify19 as v


class ReplayTests(unittest.TestCase):
    def test_derive_semantics_from_text_even_when_key_order_is_reversed(self):
        data=v.read(Path(__file__).with_name("panels")/"dev.json")
        answers=v.truth(data)
        self.assertEqual(len(answers),72)
        g=data["groups"][1]
        for a in (0,1):
            for k in (0,1):
                f=answers[g["group"],"crossed",k,a]
                self.assertEqual(f["y"],g["values"][a^k])
                self.assertEqual(f["position"],g["order"].index(k))
        corrupted=deepcopy(data)
        corrupted["groups"][1]["prompts"]["0"]["crossed"]+="\n"+g["prompts"]["0"]["crossed"].splitlines()[-1]
        with self.assertRaises(ValueError):v.truth(corrupted)

    def test_gram_rebuild_rejects_false_bound(self):
        # x=2 with a single unit constraint: primal=dual=2.
        record=dict(status="CERTIFIED", target=1, kappa=1, max_violation=0, oracle_rank_float64=1,
                    max_capture_logit_error={"intact":0,"packet":0,"reset":0},
                    geometry={"packet":{"norm":1.,"norm_ratio":.5,"along_oracle":.2,"cosine":.2}},
                    native={"oracle":{"winner":1,"rank":1,"lead":1.}},
                    certificate=dict(witness={"alpha":[2.],"rhs":[2.],"rivals":[2],"gram":[[1.]]},
                       norm=2.,primal_half_norm_sq=2.,dual_half_objective=2.,lower_half_norm_sq=2.,gap=0.,lower_norm=2.))
        self.assertEqual(v.certificate(record)["gap"],0.)
        record["certificate"]["witness"]["gram"]=[[.9]]
        with self.assertRaises(ValueError):v.certificate(record)

    def test_candidate_logits_versus_target_and_partition(self):
        fact=dict(y=1,foil=2,candidates=list(range(32)))
        row=dict(fact,scores=[0,3,1]+[0]*29,winner=1,winner32=1,margin=2.,unrestricted_hit=True,log_partition=10.)
        self.assertTrue(v.check_score(row,fact))
        for corrupt in ({"y":2},{"winner32":3},{"margin":-2.},{"unrestricted_hit":False},{"log_partition":0.}):
            with self.subTest(corrupt=corrupt),self.assertRaises(ValueError):
                v.check_score(dict(row,**corrupt),fact)

    def test_single_key_failure_produces_hold_without_opening_patch_archive(self):
        source=Path(__file__).with_name("panels")/"dev.json"
        expected=v.truth(v.read(source)); rows=[]
        for (group,task,q,a),f in expected.items():
            ids=f["candidates"];scores=[0.]*32; scores[ids.index(f["foil"])]=4
            rows.append(dict(group=group,task=task,q=q,assignment=a,family=f["family"],fact_position=f["position"],
                             y=f["y"],foil=f["foil"],candidates=ids,scores=scores,winner=f["foil"],winner32=f["foil"],
                             unrestricted_hit=False,margin=-4.,log_partition=9.))
        status,by=v.intact(rows,expected)
        self.assertTrue(status["complete"])
        self.assertEqual(len(by),72)
        rows.append(rows[-1].copy())
        with self.assertRaises(ValueError):v.intact(rows,expected)
