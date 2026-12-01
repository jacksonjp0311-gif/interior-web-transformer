"""Self-contained synthetic archive fixtures for the independent v1.6 verifier."""
import copy
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np

path=Path(__file__).with_name("verify_native16.py")
spec=importlib.util.spec_from_file_location("native_checker_fixture",path)
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def lane_score(c,f,state):
    z=np.zeros(32)
    if state is not None:z[state]=5
    return dict(c=int(z.argmax()),v=1000,logsumexp=8.,scores=z.tolist(),true_logit=z[c],donor_logit=z[f],other_logit=-1.)


class NativeRecountFixtures(unittest.TestCase):
    def test_unrestricted_scalar_and_ties(self):
        x=lane_score(1,0,None)
        m=v.head(x,list(range(32)),1,0)
        self.assertEqual(m[3],.5)
        self.assertAlmostEqual(m[4],math.log(32))
        self.assertEqual(m[5],8.)
        x=lane_score(1,0,1)
        x["v"]=0
        with self.assertRaisesRegex(ValueError,"winner"):
            v.head(x,list(range(32)),1,0)
        x["v"]=1000
        x["donor_logit"]=4.
        with self.assertRaisesRegex(ValueError,"Donor"):
            v.head(x,list(range(32)),1,0)

    def test_complete_sealed_layout_and_reciprocal_check(self):
        manifest={}
        raw=[]
        ids=list(range(32))
        for rep in v.REPS:
            for ctx in range(6):
                for l in (0,1):
                    i=2*ctx+l
                    manifest[rep,i]=dict(replicate=rep,context_id=ctx,lane=l,trial_id=i,donor_trial_id=i^1,
                                         cues=[l,l+2],queries=[[100],[101]],candidates=[ids,ids])
        for (rep,i),src in manifest.items():
            for d,co in v.CONDITIONS:
                for w in v.WRITES:
                    for read in v.READS:
                        for f in (0,1):
                            t=src["cues"][f];fo=t^1
                            base={k:src[k] for k in ("replicate","context_id","lane","trial_id","donor_trial_id")}
                            arms={k:lane_score(t,fo,t if k=="own" else fo if k=="swapped" else None) for k in v.ARMS}
                            raw.append(dict(**base,cue=t,query=src["queries"][f],other_cue=src["cues"][1-f],
                                            candidates=ids,delay=d,condition=co,write=w,read=read,fact=f,arms=arms))
        result=v.native_rows(raw,manifest,"original")
        self.assertEqual(len(result),112)
        block=next(iter(result.values()))
        names,f=v.context_matrix(block,"all")
        np.testing.assert_allclose(f[:,names.index("own/c")],1.)
        self.assertFalse(v.native_gate(block)[0])
        raw[0]["arms"]["swapped"]["logsumexp"]+=1.
        with self.assertRaises(ValueError):
            v.native_rows(raw,manifest,"original")

    def test_bootstrap_whole_context_and_pairing(self):
        m=np.zeros((6,2,2,4,len(v.SCORE_NAMES)))
        m[0,:,:,0,0]=1
        data=v.group_context(m,"all")[:,0,0]
        ci=v.interval(data)
        self.assertEqual(ci[0],1/6)
        self.assertEqual(ci[1],0.)
        self.assertEqual(ci[2],.5)
        a,b=v.bootstrap_arrays()
        self.assertEqual(a.shape,(20000,6))
        self.assertEqual(b.shape,(20000,12))
        np.testing.assert_allclose(a.sum(1),1.)
        np.testing.assert_allclose(b.sum(1),1.)
        self.assertFalse(np.array_equal(b[:,:6],b[:,6:]))

    def test_bounded_fixed_proposal_survival(self):
        raw=[]
        for k in range(2):
            for d,cond in v.CONDITIONS:
                for w in v.WRITES:
                    beta=1. if w.startswith("frozen") else .9**(5*d)
                    g=dict(distance=beta,relative_distance=beta,mean_bank_norm=1.,
                           initial_distance=1.,old_contrast_norm=beta,differential_deposit_norm=0.,
                           differential_gate_norm=0.,common_deposit_norm=0.,closure_max_abs=0.,
                           bound_excess=0.,survival_min=beta,survival_mean=beta,survival_max=beta)
                    raw.append(dict(replicate="retention_dev",context_id=k,delay=d,condition=cond,write=w,
                                    splice_updates=5*d,ordinary_isolated_amplitude=.9**(5*d),
                                    geometry=g,factorial=dict(factorial_closure_max_abs=0.)))
        self.assertEqual(v.retention_rows(raw,True)["rows"],56)
        bad=copy.deepcopy(raw)
        bad[0]["geometry"]["differential_deposit_norm"]=.3
        with self.assertRaisesRegex(ValueError,"neutral"):
            v.retention_rows(bad,True)
        bad=copy.deepcopy(raw)
        bad[0]["geometry"]["bound_excess"]=.1
        with self.assertRaisesRegex(ValueError,"bound"):
            v.retention_rows(bad,True)

    def test_decision_thresholds_and_failed_language_hold(self):
        cube={}; gates={}
        peak={"mean":1.,"ci95":[1.,1.]}
        for rep in v.REPS:
            for d,c in v.CONDITIONS:
                for w in v.WRITES:
                    for read in v.READS:
                        t=np.zeros((6,2,2,4,len(v.SCORE_NAMES)))
                        if (w=="gated" and (read=="selected" or d==32)) or (w=="ordinary" and read=="selected"):
                            t[:,:,:,0,0:2]=1.
                        cube[rep,d,c,w,read]=t
            for d,c in ((0,"immediate"),(32,"unrelated"),(32,"competing")):
                gates[f"{rep}/native/{d}/{c}"]={"status":"PASS"}
            gates[rep+"/read_repair"]={"status":"PASS","full_gain":peak}
            for c in ("unrelated","competing"):
                gates[f"{rep}/retention/{c}"]={"status":"PASS","gated_minus_ordinary":peak,
                                             "relative_retention":peak,"second_fact_minus_frozen":peak,"first_fact":peak}
        gates["language/intact"]={"status":"PASS","excess_nats":{"mean":.25,"ci95":[.25,.25]}}
        gates["language/reset"]={"status":"FAIL","excess_nats":{"mean":.26,"ci95":[.26,.26]}}
        summary={"selected":"identity","gates":gates,"decision":"HOLD"}
        lang={"intact":[.25]*3,"reset":[.26]*3}
        self.assertEqual(v.check_gates(cube,summary,lang,{})["decision"],"HOLD")
        summary["decision"]="PASS"
        with self.assertRaisesRegex(ValueError,"Overall"):
            v.check_gates(cube,summary,lang,{})


if __name__=="__main__":
    unittest.main()
