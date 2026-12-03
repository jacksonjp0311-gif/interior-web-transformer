"""Model-free synthetic fixtures for the matched v2.3 training and selection design."""
import time
import unittest

import numpy as np
import torch
import fit23
import verify_fit23 as replay
from memory20 import Memory as Legacy
from memory21 import Memory
from test_fit21 import Runtime, book


def fixture(k):
    slopes = np.zeros((2,k))
    slopes[0,0],slopes[1,0] = 1,-1
    return dict(width=k,kappa=1.,radius=4.,box=8.,trust_min=.05,trust=[0.]*k,
                intercepts=[0.,3.],slopes=slopes.tolist(),residual_factor=[[1.]+[0.]*k],
                displacement_factor=np.eye(k).tolist(),rival_ids=[2,3])


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_feasible_region_not_witness(self):
        region=fixture(4)
        for c in ([1.,0,0,0],[2.,0,0,0],[1.5,-1,1,0]):
            obj,_,_,_=fit23.region_penalty(torch.tensor(c),region)
            self.assertEqual(float(obj),0.)
        outside=torch.zeros(4,requires_grad=True)
        obj,_,_,_=fit23.region_penalty(outside,region)
        obj.backward()
        self.assertEqual(float(obj.detach()),1.)
        self.assertEqual(outside.grad.tolist(),[-1.,0.,0.,0.])

    def test_normalization_physical_cap_and_trust(self):
        region=fixture(4)
        region["residual_factor"]=[[1.,0.,0.,0.,0.],[0.,1.,0.,0.,0.]]
        region["trust"]=[-1.,0.,0.,0.]
        loss,c,m,t=fit23.region_penalty(torch.tensor([8.,0.,0.,0.]),region)
        self.assertEqual(c.tolist(),[4.,0.,0.,0.])
        m2,t2=replay.auxiliary_check(region,c.tolist())
        self.assertAlmostEqual(float(m),m2,places=6)
        self.assertAlmostEqual(float(t),t2,places=6)
        self.assertAlmostEqual(float(loss),1-m2+.05-t2,places=6)
        with self.assertRaises(ValueError):
            replay.auxiliary_check(region,[6.,0.,0.,0.])

    def test_paired_budget_gradients_donors_and_matching(self):
        torch.manual_seed(2362)
        rt=Runtime()
        train=book("train",17)
        cache=fit23.VerifiedTrainingCache(rt)
        fit23.warm_cache(cache,train,time.monotonic()+20)
        seed,k=201,8
        batch=fit23.make_batch(cache,train,seed,2)
        frozen=Memory.from_v20(Legacy(rt.width,"additive-gated",seed),"ridge62","corrected")
        old=fit23.Reader22.from_v21(frozen,"D")
        views=fit23.frozen_views(old,batch)
        r,key,h,_=views["own"]
        models={f"w{k}_{mode}.{seed}":fit23.Reader.from_v22(old,k) for mode in ("plain","region")}
        opts={n:torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.0015) for n,m in models.items()}
        before=fit23.state_digest(old.frozen)
        region=fixture(k)
        region["intercepts"]=[-2.,4.]
        teach=[((0,0,0),r[0],key[0],h[0],region)]
        plain,active=fit23.train_pair(rt,models,opts,batch,views,teach,seed,2,k)
        self.assertEqual(plain["observations"],active["observations"])
        self.assertEqual(plain["auxiliary"],active["auxiliary"])
        self.assertEqual(plain["terms"]["distillation"],0.)
        self.assertGreater(active["terms"]["distillation"],0.)
        self.assertAlmostEqual(active["loss"]-plain["loss"],.5*active["terms"]["distillation"],places=5)
        for row in (plain,active):
            for case in row["observations"]:
                donor=row["observations"][case["donor_index"]]
                self.assertEqual(donor["foil_logit"],case["donor_target_logit"])
                self.assertEqual(donor["assignment"],1-case["assignment"])
            self.assertGreater(row["grad_before_clip"],0)
            self.assertEqual(fit23.state_digest(models[row["model"]].frozen),before)

    def test_select_region_requires_both_seeds(self):
        cells={}
        language={}
        for n,d,i in fit23.VALIDATION:
            cell={}
            for arm in fit23.ARMS:
                for s in fit23.SEEDS:
                    name=f"{arm}.{s}"
                    nll=.4 if arm=="w8_region" else .6
                    cell[name]=dict(own_full={"mean":1.},own_nll={"mean":nll},joint={"mean":1.},
                                    gains={k+"_full":{"ci95":[.25,.75]} for k in ("swapped","zero")},
                                    D={"ci95":[.25,.75]},groups=[1,2],group_full=[1.,1.])
                    language[name]={"pass":True}
            cells[fit23.scenario(n,d,i)]=cell
        counts={f"{s}.{k}":1 for s in fit23.SEEDS for k in fit23.DIRECTIONS}
        self.assertEqual(fit23.rank_candidates(cells,language,counts)[0]["arm"],"w8_region")
        counts["202.8"]=0
        ranking=fit23.rank_candidates(cells,language,counts)
        self.assertEqual(ranking[0]["arm"],"w4_plain")
        self.assertFalse(next(r for r in ranking if r["arm"]=="w8_region")["eligible"])

    def test_two_interval_stopping_rule(self):
        def row(x,j):
            return {"case":{"arm":{"own_full":{"mean":x},"own_nll":{"mean":1.},"joint":{"mean":j}}}}
        self.assertFalse(fit23.stable([row(.45,.6),row(.45,.6)]))
        self.assertFalse(fit23.stable([row(.4,.55),row(.42,.62),row(.44,.62)]))
        self.assertTrue(fit23.stable([row(.4,.61),row(.42,.62),row(.44,.62)]))


if __name__=="__main__":
    unittest.main()
