"""Offline directional, donor, capacity, resource and replay checks. No checkpoint is loaded."""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import qualify20 as q
import verify20 as v


W=40


def frame(i,target=False):
    y=torch.zeros(W)
    y[i%W]=4. if target else 1.
    return y


class RuntimeFixture:
    def __init__(self):
        self.head_weight=torch.eye(W)
        self.native_calls=0

    def resources(self):
        return {"historical_state_bytes":W*W*4}

    def lexical(self,seqs):
        return [(frame(x[1]),frame(x[-1],True)) for x in seqs]

    def features(self,seqs):
        out=[]
        for ids in seqs:
            x=torch.stack([frame(tok) for tok in ids])
            out.append(SimpleNamespace(anchored=x,embedding=x,last=torch.zeros(W)))
        return out

    def normalized(self,z):
        return z

    def head(self,z):
        self.native_calls+=1
        return z

    def history_controls(self,hist,queries,state_bytes):
        z=[]
        for h,question in zip(hist,queries):
            value=next((row[-1] for row in reversed(h) if row[1]==question[1]),0)
            z.append(frame(value,True))
        return {"intact":torch.stack(z),"replay":torch.stack(z)}

    def historical(self,left,right,questions):
        own=self.history_controls(left,questions,0)["intact"]
        return {"correct":own,"swapped":self.history_controls(right,questions,0)["intact"],"zero":own*0}


class MemoryFixture(torch.nn.Module):
    def __init__(self,seed,enabled=True):
        super().__init__();self.seed=seed;self.enabled=enabled

    def initial(self,n):
        return torch.zeros(n,W,W)

    def write(self,state,key,value,context):
        read=torch.bmm(state,key.unsqueeze(2)).squeeze(2)
        return state+(value-read).unsqueeze(2)*key.unsqueeze(1)

    def query(self,state,key,z):
        return z+torch.bmm(state,key.unsqueeze(2)).squeeze(2)*int(self.enabled)


def group(i):
    values=[((i+j)%32)+1 for j in (0,8,16,24)]
    return {"group":i,"values":values,"order":[2,1,3,0] if i%2 else [0,1,2,3],"candidates":list(range(1,33)),
            "facts":{str(a):[[35,k,values[k^a if k<=1 else k]] for k in range(4)] for a in (0,1)},
            "questions":[[36,k,37] for k in range(4)],"unrelated":[[35,8,2]]*32,"competing":[[35,9,17]]*32}


def book(s,n):
    return {"split":s,"groups":[group(i) for i in range(n)],"language":[{"ids":[38,33,39]} for _ in range(8)]}


class Checks(unittest.TestCase):
    def test_reversed_order_query_uses_key(self):
        g=group(1)
        self.assertEqual(q.history(g,0,2,0,"immediate"),[g["facts"]["0"][1],g["facts"]["0"][0]])
        self.assertEqual(q.truth(g,1,0),(g["values"][1],g["values"][0]))
        self.assertEqual(q.truth(g,0,2),q.truth(g,1,2))

    def test_actual_swapped_and_directional_geometry(self):
        rt=RuntimeFixture()
        model=MemoryFixture(201)
        fixture=book("dev",2)
        rows=[]
        cell=q.evaluate(rt,{"model":model},fixture,rows.append,fact_count=2)["cells"]["model"]
        self.assertEqual(cell["own_full"]["mean"],1)
        self.assertEqual(cell["D"]["mean"],4)
        self.assertTrue(cell["full_pass"])
        trials=[r for r in rows if r["type"]=="trial"]
        for r in trials:
            effects=v.confirm_row(r,fixture["groups"][r["group"]])
            self.assertEqual(effects["correct"][2]-effects["swapped"][2],8.)
        corrupted=copy.deepcopy(trials[0]);corrupted["geometry"]["swapped"]["head_dot"]=-8.
        with self.assertRaisesRegex(ValueError,"projection"):
            v.confirm_row(corrupted,fixture["groups"][0])
        corrupted=copy.deepcopy(trials[0]);corrupted["target"]=corrupted["foil"]
        with self.assertRaisesRegex(ValueError,"Target/foil"):
            v.confirm_row(corrupted,fixture["groups"][0])

    def test_four_fact_selectivity(self):
        rows=[];B=book("dev",4)
        cell=q.evaluate(RuntimeFixture(),{"fixture":MemoryFixture(201)},B,rows.append,fact_count=4)["cells"]["fixture"]
        self.assertEqual(cell["D"]["mean"],4.)
        self.assertEqual(cell["arms"]["swapped"]["full"]["mean"],.5)
        indices={}
        for r in rows:
            if r["type"]=="trial":
                indices[r["group"],r["assignment"],r["query"]]=v.confirm_row(r,B["groups"][r["group"]])
        v.equals(v.rebuild(indices,4),cell,"case")
        indices.pop((0,1,3))
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            v.rebuild(indices,4)

    def test_paired_retention_and_language_controls(self):
        immediate={"groups":[0,1,2,3],"group_full":[0,0,1,1],"group_restricted":[1,1,0,0]}
        delayed={"groups":[2,3],"group_full":[1,0],"group_restricted":[0,0]}
        ret=q.retention(delayed,immediate)
        self.assertFalse(ret["full"]["pass"])
        self.assertFalse(ret["restricted"]["pass"])
        rt=RuntimeFixture(); b=book("dev",8)
        lang=q.language_test(rt,{"m":MemoryFixture(201)},b,b["language"],lambda x:None,q.FeatureCache(rt))
        self.assertTrue(lang["m"]["pass"])

    def test_blocked_preflight_preserves_holdouts(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises((ValueError,KeyError)):
                q.run_qualification(RuntimeFixture(),{201:Path("x"),202:Path("y")},lambda _:self.fail("holdout opened"),
                                    {},d,reset_receipt={"status":"FAIL"},development_eligible=False)

    def test_scope_and_completeness_prevent_full(self):
        cell={"initial_pass":True,"full_pass":True}
        pans={s:{"immediate":{"1":{"cells":{str(seed):cell for seed in q.SEEDS}}}} for s in ("A","B")}
        self.assertEqual(q.decision({"reset_validated":True,"panels":pans,"development_eligible":True,"complete":False}),"PARTIAL")
        self.assertEqual(q.decision({"reset_validated":False,"panels":pans}),"BLOCKED")
        cell["initial_pass"]=False
        self.assertEqual(q.decision({"reset_validated":True,"panels":pans}),"HOLD")

    def test_no_memory_correct_zero_equivalence(self):
        rows=[]; b=book("dev",4)
        result=q.evaluate(RuntimeFixture(),{"m":MemoryFixture(202,False)},b,rows.append)
        self.assertFalse(result["cells"]["m"]["initial_pass"])
        for row in rows:
            if row["type"]=="trial":
                self.assertEqual(row["scores"]["none"],row["scores"]["correct"])
                self.assertEqual(row["geometry"]["zero"]["post_sqnorm"],0.)


if __name__=="__main__":
    unittest.main()
