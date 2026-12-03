"""Independent replay checks on invented outcomes with no native model access."""
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import verify25 as v


def step(y, final=False):
    return dict(winner=y,runner=y+1,lead=.8,raw=y,stop=1. if final else -1.,confidence=.2,active=True)


def observation():
    return dict(split="A", seed=201, arm="shared", group=0, variant=0, facts=1, delay=0,
                a=0,q=0,target=[7],generated=[7],steps=[step(7,True)],zero=[3,3,3,3])


class Replay(unittest.TestCase):
    def test_true_stop_inactive_and_unbounded_generation(self):
        r = observation()
        self.assertEqual(v.validate_steps(r)[2],[7])
        for field,x in (("active",False),("stop",0.),("runner",7),("winner",8),("lead",-1.)):
            bad = copy.deepcopy(r)
            bad["steps"][0][field] = x
            with self.assertRaises(ValueError):
                v.validate_steps(bad)
        r.update(arm="v24",steps=[{**step(7),"stop":None,"confidence":None}]*4,generated=[7]*4)
        v.validate_steps(r)
        r["steps"].pop()
        r["generated"].pop()
        with self.assertRaises(ValueError):
            v.validate_steps(r)

    def test_corrupt_label_duplicate_and_language(self):
        fixture = {"A":[dict(values=[[7],[12]],variants=[dict(questions=[dict(ids=[1,3])])])]}
        with tempfile.TemporaryDirectory() as tmp:
            pred = Path(tmp)/"x.gz"
            for data in ([observation(),observation()],[{**observation(),"target":[12]}]):
                with gzip.open(pred,"wt",encoding="utf8") as f:
                    for row in data:
                        f.write(json.dumps(row)+"\n")
                with self.assertRaises(ValueError):
                    v.collect(pred,fixture)
            raw = Path(tmp)/"lang.jsonl"
            lang = dict(split="B",arm="shared",seed=202,index=0,base=2.,fresh=2.,full=3.,zero=0.,carried=.1)
            raw.write_text(json.dumps(lang),encoding="utf8")
            with self.assertRaises(ValueError):
                v.language(raw)

    def test_actual_donor_and_joint_failure(self):
        lanes = {}
        for i in range(12):
            for a in (0,1):
                for q in (0,1):
                    target = [10+(a^q)]
                    pred = target if q==0 else [10+((1-a)^q)]
                    lanes[i,a,q] = target,pred,[2,3,4,5],pred
        counts = Counter()
        result = v.observations(lanes,2,counts)
        self.assertEqual((counts["hits"],counts["swapped_hits"],counts["joint_hits"]),(24,24,0))
        np.testing.assert_array_equal(result["gain_swapped"],np.zeros(12))
        del lanes[0,0,0]
        with self.assertRaises(ValueError):
            v.observations(lanes,2,counts)

    def test_independent_gate_and_interval_comparison(self):
        # Only the test uses the campaign scorer. Replay code is pure NumPy.
        from measure25 import gates
        groups = [dict(length=i%4+1) for i in range(12)]
        rows,table = [],{}
        for n,d,b in v.CELLS:
            c = table[n,d,b] = {}
            for i,g in enumerate(groups):
                for a in (0,1):
                    for q in range(n):
                        y = [7+(a^q)]*g["length"]
                        emitted = [9] if (i+3*a+q+b)%7==0 and d==32 else y
                        z = [5]*4
                        c[i,a,q] = y,emitted,z,emitted
                        rows.append(dict(facts=n,delay=d,variant=b,group=i,a=a,q=q,target=y,
                                         generated=emitted,zero=z))
        language = {i:(0.,.01) for i in range(32)}
        archived = {bank:dict(mean=x,ci95=[x,x]) for bank,x in (("zero",0.),("carried",.01))}
        decision,rec = gates(rows,archived)
        own = v.evaluate(groups,table,language)
        self.assertEqual(own["pass"],decision)
        v.check_receipts(own,rec)
        rec["cells"]["1/32/0"]["retention"]["ci95"][0] += .01
        with self.assertRaisesRegex(ValueError,"interval mismatch"):
            v.check_receipts(own,rec)


if __name__=="__main__":
    unittest.main()
