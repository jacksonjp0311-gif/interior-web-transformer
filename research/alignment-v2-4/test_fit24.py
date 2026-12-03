"""Fit integrations using an invented 72-channel CPU model with a complete toy head."""
import copy
import io
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import fit24 as fit
from geometry24 import Geometry
from reader24 import ARMS, TRAINED, Reader, state_digest
from store24 import OfflineCache, Stream
from test_fit21 import Runtime, book
from test_reader24 import source
import verify_fit24 as replay


class Toy(Runtime):
    def __init__(self):
        self.base = SimpleNamespace(config=SimpleNamespace(eps=1e-6),output_norm=torch.ones(self.width))
        self.head_weight = torch.randn(96,self.width)

    def head(self, z):
        return (z / torch.sqrt(z.square().mean(1,keepdim=True)+self.base.config.eps)) @ self.head_weight.T


def example():
    torch.manual_seed(240082)
    rt = Toy()
    train = book("train",19)
    train["groups"] = [{**g, "group":i} for i,g in enumerate(train["groups"]*8)]
    cache = OfflineCache(rt,Geometry(rt),"train",io.StringIO())
    return rt,train,cache


def statistics():
    cells = {}
    language = {}
    for n,d,t in fit.VALIDATION:
        group = {}
        for arm in ARMS:
            for seed in fit.SEEDS:
                name = f"{arm}.{seed}"
                lang = {"pass":True}
                group[name] = {"joint":{"mean":.9},"D":{"ci95":[1.,4.]},
                               "own_full":{"mean":.9},"own_nll":{"mean":.8},
                               "groups":[0,1],"group_full":[1.,.75],
                               "gains":{b+"_full":{"ci95":[.5,1.]} for b in ("swapped","zero")}}
                language[name] = lang
        cells[fit.scenario(n,d,t)] = group
    return cells,language


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_geometry_cache_ridge_and_reciprocal_gradients(self):
        rt,train,cache = example()
        old = source()
        frozen = state_digest(old)
        models = {arm+".201": Reader(old,arm) for arm in TRAINED}
        opts = {k:torch.optim.AdamW([m.gate],lr=.03,weight_decay=0.) for k,m in models.items()}
        initial = (np.array([math.log(.30),1.]),np.zeros(2),np.zeros(2))
        for step in (1,2):
            receipts = fit.train_pair(rt,models,opts,cache,train,201,step)
            for item in receipts["models"]:
                self.assertEqual(replay.check_losses(item,train,201,step),4*step)
                self.assertEqual(state_digest(models[item["model"]].source),frozen)
                self.assertNotEqual(item["before"],item["after"])
                if step==1:
                    replay.step_adam(item,step,initial)
                tampered = copy.deepcopy(item)
                tampered["observations"][0]["donor_index"] = 0
                with self.assertRaises(ValueError):
                    replay.check_losses(tampered,train,201,step)
        self.assertTrue(cache.aligned)
        self.assertEqual(set(cache.aligned),set(cache.first.store_encodings))

    def test_cached_and_deployed_single_stream_parity(self):
        rt,train,cache = example()
        g = train["groups"][0]
        old = source()
        for arm in ARMS:
            model = Reader(old,arm)
            obj = Stream(rt,model,cache.geometry)
            view = cache.for_arm(arm)
            state = model.initial(1)
            for chunk in (g["facts"]["0"][1],g["facts"]["0"][0]):
                obj.store(chunk)
                current = view([chunk],storage=True)
                state = model.write(state,current.key,current.value,current.context)
            q = view([g["questions"][1]])
            torch.testing.assert_close(state,obj.state,atol=1e-5,rtol=1e-5)
            actual = obj.recall(g["questions"][1])
            expected = rt.head(model.query(state,q.key,q.context))[0]
            torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)

    def test_simplest_competitive_arm_and_independent_selection(self):
        cells,language = statistics()
        self.assertEqual(fit.select(cells,language)[0]["arm"],"A")
        language["A.201"]["pass"] = False
        for table in cells.values():
            for seed in fit.SEEDS:
                table[f"C_direct.{seed}"]["own_full"]["mean"] += .02
                table[f"C_direct.{seed}"]["joint"]["mean"] += .03
        best,summaries = fit.select(cells,language)
        self.assertEqual(best["arm"],"B_direct")
        flattened = {(k,m):item for k,data in cells.items() for m,item in data.items()}
        self.assertEqual(replay.choose(flattened,language)[0]["arm"],best["arm"])
        for table in cells.values():
            table["C_direct.201"]["joint"]["mean"] = .94
            table["C_direct.202"]["joint"]["mean"] = .94
        self.assertEqual(fit.select(cells,language)[0]["arm"],"C_direct")
        self.assertEqual(replay.choose(flattened,language)[0]["arm"],"C_direct")

    def test_no_evaluation_book_can_train(self):
        with self.assertRaises(ValueError):
            fit.check_books(book("A",1),book("dev",40))
        with self.assertRaises(ValueError):
            fit.check_books(book("train",1),book("dev",1))


if __name__=="__main__":
    unittest.main()
