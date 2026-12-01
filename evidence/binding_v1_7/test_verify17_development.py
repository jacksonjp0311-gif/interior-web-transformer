"""Model-free development-recount fixtures."""
from copy import deepcopy
from pathlib import Path
import importlib.util
import unittest

import torch

s=importlib.util.spec_from_file_location("independent_development",Path(__file__).with_name("verify17_development.py"))
v=importlib.util.module_from_spec(s);s.loader.exec_module(v)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.panel=dict(candidates=list(range(32)),contexts=[dict(context_id=1,
                        form=dict(single=dict(answers=[4,None]),single_donor=dict(answers=[5,None])))])
        self.rows=[]
        for i,(y,o) in enumerate(((4,5),(5,4))):
            vals=[0.]*32;vals[y]=2.+i
            self.rows.append(dict(context_id=1,assignment=i,fact=0,endpoint="0/immediate",target=y,other=o,
                                  scores=vals,partition=8.,winner=99,candidate_winner=y,true=vals[y],foil=vals[o]))

    def test_correct_signed_native_comparison(self):
        m,ep=v.collect(self.rows,self.panel,"single",{1})
        self.assertEqual(ep["0/immediate"],m)
        self.assertEqual(m["candidate"],1.)
        self.assertEqual(m["swapped_candidate"],0.)
        self.assertEqual(m["full"],0.)
        self.assertEqual(m["margin"],2.5)
        self.assertEqual(m["hinge"],0.)
        self.assertEqual(m["ce"],5.5)

    def test_corruption_rejected(self):
        for field,val in (("foil",1.),("winner",3),("partition",.5),("assignment",1),("target",5)):
            rows=deepcopy(self.rows)
            rows[0][field]=val
            with self.subTest(field=field),self.assertRaises(ValueError):v.collect(rows,self.panel,"single",{1})

    def test_hash_distinguishes_parameter_and_role(self):
        a=torch.zeros(16); b=a.clone();b[7]=1.e-5
        self.assertNotEqual(v.phash("combined",a),v.phash("writer_only",a))
        self.assertNotEqual(v.phash("combined",a),v.phash("combined",b))
        self.assertEqual(v.phash("combined",a),v.phash("combined",a.clone()))

if __name__=="__main__":
    unittest.main()
