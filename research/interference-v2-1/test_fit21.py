"""Model-free regressions for full-vocabulary training and common-checkpoint selection."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import fit21 as f
import qualification21 as q


class Runtime:
    width=72

    def vector(self,tok):
        return torch.eye(self.width)[tok%self.width]

    def lexical(self,rows):
        return [(self.vector(ids[1]),self.vector(ids[-1])) for ids in rows]

    def features(self,rows):
        return [SimpleNamespace(anchored=torch.stack([self.vector(t) for t in ids]),
                                last=self.vector(ids[-1])+.01) for ids in rows]

    def head(self,states):
        # Include rivals outside the candidate list, as in the actual native objective.
        return torch.cat((states,states[:,:24]+.4),1)

    def native(self,rows):
        return self.head(torch.stack([self.vector(seq[-1]) for seq in rows]))


def book(split,offset):
    groups=[]
    for j in range(8):
        y=[offset+(j+t)%16 for t in (0,8,4,12)]
        group={"group":j,"values":y,"order":[1,0,3,2],"candidates":list(range(offset,offset+32)),
               "facts":{str(a):[[2,k+3,y[k^a if k<2 else k]] for k in range(4)] for a in (0,1)},
               "questions":[[2,k+3,9] for k in range(4)],
               "unrelated":[[2,8+i%3,14+i%5] for i in range(32)],
               "competing":[[2,9+i%2,18+i%5] for i in range(32)]}
        groups.append(group)
    return {"split":split,"groups":groups,"language":[{"ids":[1,3+i%4,5+i%6]} for i in range(32)]}


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_global_margin_rank_and_rival_have_full_support(self):
        z=torch.tensor([[2.,8.,1.,8.,20.],[7.,7.,1.,7.,2.]],requires_grad=True)
        m,r,ranks=f.native_scores(z,torch.tensor([1,3]))
        self.assertEqual(r.tolist(),[4,0])
        self.assertEqual(ranks.tolist(),[2,3])
        self.assertEqual(m.tolist(),[-12.,0.])
        torch.relu(1-m).sum().backward()
        self.assertEqual(float(z.grad[0,4]),1.)
        self.assertEqual(float(z.grad[0,1]),-1.)

    def test_real_donor_reciprocity_training_and_active_gradients(self):
        rt=Runtime(); b=book("train",10)
        cache=f.TrainingCache(rt);f.warm_cache(cache,b,time.monotonic()+30)
        step=f.TASKS.index((2,8,"competing"))+1
        batch=f.make_batch(cache,b,201,step)
        self.assertEqual(batch["donor"].tolist(),[2,3,0,1,6,7,4,5])
        src=f.LegacyMemory(rt.width,"additive-gated",201)
        original=src.state_dict()["base_key"].clone()
        models=[f.Memory.from_v20(src,w,r) for w,r in (("additive64","original"),("ridge62","corrected"))]
        entries=[(m.writer,m,torch.optim.AdamW(m.parameters(),lr=.001)) for m in models]
        raw=f.train_pair(rt,entries,batch,step)
        self.assertTrue(torch.equal(src.base_key,original))
        for m,row in zip(models,raw["models"],strict=True):
            obs=row["observations"]
            means=lambda xs:sum(xs)/len(xs)
            own=[]; donor=[]; hinge=[]
            for i,t in enumerate(obs):
                other=obs[t["donor_index"]]
                self.assertEqual(t["target"],other["foil"])
                self.assertAlmostEqual(t["donor_target_logit"],other["foil_logit"])
                own.append(t["target_logit"]-t["foil_logit"])
                donor.append(t["donor_target_logit"]-t["donor_foil_logit"])
                hinge.append(max(0,1-t["full_margin"]))
                self.assertEqual(t["rank"]==1,t["winner"]==t["target"])
            self.assertAlmostEqual(row["terms"]["donor"],means([max(0,1-x+y) for x,y in zip(own,donor)]),places=5)
            self.assertAlmostEqual(row["terms"]["full_hinge"],means(hinge),places=5)
            self.assertAlmostEqual(row["terms"]["ce"],means([t["native_ce"] for t in obs]),places=5)
            self.assertGreater(row["grad_before_clip"],0)
            self.assertGreater(m.wk.up.weight.grad.abs().sum().item(),0)
            self.assertGreater(m.wv.up.weight.grad.abs().sum().item(),0)
        self.assertNotEqual(float(models[1].lexical_gain.detach()),0)

    def test_schedule_balance_and_stability(self):
        for period in (32,64,80,96,112):
            tasks={f.TASKS[i%len(f.TASKS)] for i in range(period)}
            self.assertEqual(tasks,set(f.TASKS))
        c=lambda accuracy,nll:{"x":{"m":{"own_full":{"mean":accuracy},"own_nll":{"mean":nll}}}}
        self.assertTrue(f.converged([c(.4,1),c(.4,1.01),c(.4,1.02)]))
        self.assertFalse(f.converged([c(.1,1),c(.4,1),c(.4,1)]))
        self.assertFalse(f.converged([c(.4,1),c(.4,1),c(.4,1.1)]))
        with self.assertRaises(ValueError):
            f.check_books(book("A",10),book("dev",40))
        with self.assertRaises(ValueError):
            f.check_books(book("train",10),book("dev",10))

    def test_common_checkpoint_uses_separate_selection_contexts(self):
        train,dev=book("train",10),book("dev",40)
        with tempfile.TemporaryDirectory() as d,ExitStack() as patches:
            root=Path(d); paths={}
            (root/"results").mkdir()
            for s in f.SEEDS:
                m=f.LegacyMemory(72,"additive-gated",s);path=root/f"old{s}.pt";m.save(path);paths[s]=path
            pins={str(s):{"sha256":f.hashfile(p)} for s,p in paths.items()}
            (root/"results"/"freeze.json").write_text(json.dumps({"checkpoints":pins}))
            entered=[]; updates=[]
            def assess(rt,models,book,cache,emit,tag,scope,deadline):
                groups=[g["group"] for g in book["groups"]]
                entered.append((tag,groups))
                def cell():
                    unit={"mean":1.,"ci95":[1.,1.]}
                    return {"groups":groups,"group_full":[1.]*len(groups),"group_margin":[1.]*len(groups),
                            "group_nll":[.4]*len(groups),"own_nll":unit,"own_full":unit,"joint":unit,"D":unit,
                            "gains":{"swapped_full":unit,"zero_full":unit}}
                return {f.scenario(*x):{name:cell() for name in models} for x in scope}
            def train_pair(rt,entries,batch,step):
                updates.extend((n,step) for n,m,opt in entries)
                return {"step":step,"models":[]}
            for k,val in (("V20",root),("CHECKS",(0,1)),("FINAL_RESERVE",0),("warm_cache",lambda *a:None),
                          ("make_batch",lambda *a:None),("assess",assess),("train_pair",train_pair)):
                patches.enter_context(patch.object(f,k,val))
            patches.enter_context(patch.object(q,"language",lambda rt,models,*a,**kw:{m:{"pass":True} for m in models}))
            result=f.fit(Runtime(),train,dev,paths,root/"fit",time.monotonic()+30)
            self.assertTrue(result["ready_for_seal"])
            self.assertEqual(result["common_step"],1)
            self.assertFalse(result["minimum_training_met"])
            self.assertEqual(len(set(updates)),16)
            self.assertTrue(all(g==list(range(4)) for t,g in entered if t.startswith("monitor")))
            self.assertTrue(all(g==list(range(4,8)) for t,g in entered if not t.startswith("monitor")))
            for s,ck in result["checkpoints"].items():
                self.assertEqual(f.hashfile(root/"fit"/ck["file"]),ck["sha256"])
                self.assertEqual(f.hashfile(paths[int(s)]),pins[s]["sha256"])
            self.assertEqual((result["writer"],result["readout"]),("additive64","original"))


if __name__=="__main__":
    unittest.main()
