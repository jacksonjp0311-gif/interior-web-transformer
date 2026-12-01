"""Synthetic analysis fixtures. These tests never read experimental predictions."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location("v14_test_module",Path(__file__).with_name("analyze.py"))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def score(label, cues=(0,1), full=True):
    arr=np.zeros(32)
    arr[label]=1
    result=dict(a=arr[cues[0]],b=arr[cues[1]],c=label)
    if full: result.update(v=label,scores=arr.tolist())
    return result


def fake_search():
    cases=[]
    for i in range(32):
        row={"context_id":i//2,"lane":i%2,"cue_id":i,"lenses":{}}
        for j in s.SITES:
            row["lenses"][f"logit{j}"]={"own":score(i, (i//2*2,i//2*2+1))}
        cases.append(row)
    return cases


class AnalysisTests(unittest.TestCase):
    def test_native_outcomes_and_controls(self):
        a,b,z=score(0),score(1),score(3)
        left={"own":a,"swapped":b,"zero":z}
        right={"own":b,"swapped":a,"zero":z}
        m={}
        s.checked_arms(m,"native",left,right,(0,1),list(range(32)),True)
        self.assertEqual(m["native/own/M"],1)
        self.assertEqual(m["native/own-swapped/M"],2)
        self.assertEqual(m["native/zero/two"],.5)
        self.assertEqual(m["native/own/c"],1)
        self.assertEqual(m["native/own/v"],1)
        self.assertEqual(m["native/own-swapped/c_own_only"],1)
        self.assertEqual(m["native/own-swapped/c_common_correct"],0)
        self.assertEqual(m["native/own-zero/v_winner_changed"],1)
        with self.assertRaises(ValueError):
            s.checked_arms(m,"native",left,dict(right,swapped=b),(0,1),list(range(32)),True)

    def test_full_scope_differs(self):
        a=score(0)
        a["v"]=35
        s.checked_score(a,list(range(32)),(0,1),True)
        self.assertEqual(s.old.outcomes(a,a,0,1)["v"],0)
        self.assertEqual(s.old.outcomes(a,a,0,1)["c"],.5)
        with self.assertRaises(ValueError):
            s.checked_score(dict(a,b=7),list(range(32)),(0,1),True)

    def test_components_measure_whole_vectors(self):
        a=np.arange(32)
        c1=s.components(2*a,a)
        c2=s.components(-2*a,a)
        r=s.ratio_report([np.vstack([c1,c2])],100,True)
        self.assertAlmostEqual(r["metrics"]["nrmse"]["value"],np.sqrt(5))
        self.assertAlmostEqual(r["metrics"]["cosine"]["value"],0)
        self.assertEqual(r["candidate_logits"],64)
        self.assertEqual(r["clusters"],2)
        c=s.ratio_report([c1[None]],20,False)
        self.assertIsNone(c["metrics"]["nrmse"]["ci95"])

    def test_degenerate_fidelity(self):
        c=s.components([0]*32,[0]*32)
        r=s.ratio_report([c[None]],10,True)
        self.assertIsNone(r["metrics"]["cosine"]["value"])
        self.assertIsNone(r["metrics"]["nrmse"]["ci95"])
        self.assertEqual(r["metrics"]["nrmse"]["defined_draws"],0)

    def test_any_layer_and_pair_shuffle(self):
        rows=fake_search()
        rows[0]["lenses"]["logit1"]["own"]=score(2)
        ident=np.arange(16)
        roll=np.roll(ident,1)
        hit,rank=s.shuffle_null(rows,np.stack([ident,roll]),"logit","own").values()
        self.assertEqual(hit[0],1)
        self.assertEqual(hit[1][0],1)
        self.assertEqual(hit[1][1],0)
        self.assertEqual(rank[0],31.5/32)
        f=s.describe_null(*hit)
        self.assertEqual(f["p_ge_plus_one"],2/3)

    def test_midrank_ties_and_top_one(self):
        rows=fake_search()
        for row in rows:
            for j in s.SITES:
                row["lenses"][f"logit{j}"]["own"].update(scores=[0]*32,c=0,a=0,b=0)
        hit,rank=s.shuffle_null(rows,np.arange(16)[None],"logit","own").values()
        self.assertEqual(hit[0],1/32)
        self.assertEqual(rank[0],.5)

    def test_controlled_and_natural_are_separate(self):
        rows=[]
        for ri,rep in enumerate(s.REPS):
            for dom in s.DOMAINS:
                for j in range(4):
                    rows.append(dict(replicate=rep,domain=dom,cue_id=j,ref_id=ri,
                                     fidelity={str(i):dict(pred_delta=[1.]*32,clamp_delta=[1.]*32,
                                                           natural_delta=[2.]*32) for i in s.SITES}))
        report=s.fidelity(rows,True,5)
        self.assertEqual(report["familiar/5/clamp/jac"]["pooled"]["metrics"]["nrmse"]["value"],0)
        self.assertEqual(report["familiar/5/natural/jac"]["A"]["metrics"]["nrmse"]["value"],.5)
        gates,_=s.gates({},report,None)
        self.assertEqual(gates["fidelity/unseen/5/cal"]["status"],"PASS")
        self.assertEqual(gates["validated_transport/unseen/5"]["status"],"BLOCKED")
        self.assertEqual(gates["fixed_lens_readable/unseen"]["status"],"BLOCKED")

    def test_intermediate_comparisons(self):
        self.assertEqual(s.BANK_PATH,("first","bank1","bank2","bank3","bank4","bank5"))
        for edge in (("bank5","inj1"),("inj5","res5"),("res1","res3"),("res5","native")):
            self.assertIn(edge,s.EDGES)
        self.assertNotIn(("res1","inj3"),s.EDGES)
        self.assertEqual(len(s.EDGES),len(set(s.EDGES)))


if __name__=="__main__":
    unittest.main()
