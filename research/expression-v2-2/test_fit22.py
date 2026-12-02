"""Computational regressions on deterministic fixtures, without a Qwen checkpoint."""
import time
import unittest
from unittest.mock import patch

import torch
import fit22 as fit
from memory20 import Memory as Legacy
from test_fit21 import Runtime, book


class NativeDevelopment(unittest.TestCase):
    def test_worst_full_margin_groups_by_assignment(self):
        m=torch.tensor([4.,-2.,-.5,1.3],requires_grad=True)
        loss=fit.weakest_hinge(m,2)
        self.assertEqual(loss.item(),2.25)
        loss.backward()
        self.assertEqual(m.grad.tolist(),[0.,-.5,-.5,0.])
        self.assertEqual(fit.weakest_hinge(m,1).item(),0.)
        with self.assertRaises(ValueError):
            fit.weakest_hinge(m[:3],2)

    def test_verified_frozen_chunks_reject_nonrepeatable_teacher(self):
        rt=Runtime();c=fit.VerifiedTrainingCache(rt)
        chunks=[[1,2,3],[1,4,5],[1,2,3]]
        c.get(chunks,writing=True);c.get(chunks);c.get(chunks)
        c.teacher(chunks)
        self.assertEqual(c.checked,{"write":2,"query":2,"teacher":2})
        i=iter([torch.ones(1,7),torch.arange(7).reshape(1,-1).float()])
        with patch.object(rt,"native",side_effect=lambda _:next(i)):
            with self.assertRaisesRegex(ValueError,"teacher cache"):
                c.teacher([[5,3,7]])

    def test_real_donor_gradients_and_frozen_source(self):
        torch.manual_seed(32)
        rt=Runtime()
        train=book("train",17)
        cache=fit.VerifiedTrainingCache(rt)
        fit.warm_cache(cache,train,time.monotonic()+25)
        seed=201
        b=fit.make_batch(cache,train,seed,2)
        self.assertEqual(b["count"],2)
        frozen=fit.Memory.from_v20(Legacy(72,"additive-gated",seed),"ridge62","corrected")
        digest=fit.state_digest(frozen)
        models={f"{a}.{seed}":fit.Reader.from_v21(frozen,a) for a in fit.ARMS}
        opts={n:torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.0015)
              for n,m in models.items() if m.arm!="A"}
        v=fit.frozen_views(models["A.201"],b);r,key,h,z0=v["own"]
        records=[((0,0,0),r[:1],key[:1],h[:1],z0[:1],.5*torch.ones_like(h[:1]))]
        result=fit.train_step(rt,models,opts,b,v,records,seed,2)
        for item in result["models"]:
            data=item["observations"]
            expected=sum(max(0,1-min(row["full_margin"] for row in data[i:i+2])) for i in range(0,len(data),2))/(len(data)//2)
            self.assertAlmostEqual(item["terms"]["joint"],expected,places=5)
            self.assertAlmostEqual(item["terms"]["ce"],sum(x["native_ce"] for x in data)/len(data),places=5)
            for row in data:
                other=data[row["donor_index"]]
                self.assertEqual((row["group"],1-row["assignment"],row["query"]),(other["group"],other["assignment"],other["query"]))
                self.assertEqual(row["donor_target_logit"],other["foil_logit"])
            self.assertGreater(item["grad_before_clip"],0)
            if item["model"].startswith("D"):
                self.assertGreater(item["terms"]["distillation"],0)
            else:
                self.assertEqual(item["terms"]["distillation"],0)
        self.assertTrue(all(digest==fit.state_digest(m.frozen) for m in models.values()))

    def test_stability_requires_joint_to_stabilize(self):
        cell=lambda x:{"crossed":{"C.201":{"own_full":{"mean":.4},"own_nll":{"mean":1.},"joint":{"mean":x}}}}
        self.assertTrue(fit.stable([cell(.3),cell(.3),cell(.3)]))
        self.assertFalse(fit.stable([cell(.1),cell(.3),cell(.3)]))

    def test_priority_for_joint_and_trained_oracle_coverage(self):
        cells={};lang={}
        for n,d,k in fit.VALIDATION:
            models={}
            for i,a in enumerate(fit.ARMS):
                for s in fit.SEEDS:
                    name=f"{a}.{s}";lang[name]={"pass":True}
                    models[name]={"own_full":{"mean":.65},"group_full":[.65,.65],"groups":[4,5],
                                  "own_nll":{"mean":2.},"gains":{key:{"ci95":[.1,.4]} for key in ("swapped_full","zero_full")},
                                  "joint":{"mean":i/10},"D":{"ci95":[1.,2.]}}
            cells[fit.scenario(n,d,k)]=models
        self.assertEqual(fit.select(cells,lang,{"201":2,"202":3})[0]["arm"],"D")
        self.assertEqual(fit.select(cells,lang,{"201":0,"202":3})[0]["arm"],"C")
        lang["C.201"]["pass"]=False
        self.assertEqual(fit.select(cells,lang,{"201":0,"202":3})[0]["arm"],"B")


if __name__=="__main__":
    unittest.main()
