"""Model-free development verifier fixtures; one numerical replay and two deliberate corruptions."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import unittest


here=Path(__file__).resolve().parent
source=here/"verify_read_development.py"
if not source.exists(): source=here/"read16_verify_development.py"
spec=importlib.util.spec_from_file_location("independent_development_verifier",source)
verify=importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class DevelopmentChecks(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(lane=i,trial_id=i,donor_trial_id=i^1,context_id=2,query=[100],cue_id=i,candidates=list(range(32)))
                   for i in range(2)]
        scores=([3.,0.]+[0.]*30,[0.,1.]+[0.]*30)
        z=[math.log(sum(math.exp(v) for v in s)+math.exp(6)) for s in scores]
        self.raw=[dict(lane=i,trial_id=i,donor_trial_id=i^1,context_id=2,cue_id=i,scores=scores[i],
                       logsumexp=z[i],true_logit=scores[i][i],foil_logit=0.,paired_margin=2.,
                       own_ce=z[i]-scores[i][i],swapped_ce=z[i^1],candidate_winner=i,winner=42) for i in range(2)]

    def test_global_partition_and_reciprocal_margin(self):
        r=verify.native_measures(self.raw,self.rows)
        self.assertEqual([v["margin"] for v in r],[2.,2.])
        self.assertTrue(all(v["candidate_hit"] and not v["native_hit"] and not v["donor_candidate_hit"] for v in r))
        self.assertEqual(verify.held_summary(r)["candidate_hits"],2)

    def test_wrong_donor_or_true_logit_is_rejected(self):
        for key,value in (("donor_trial_id",0),("true_logit",3.01),("candidate_winner",7),("paired_margin",-2.)):
            altered=deepcopy(self.raw)
            altered[0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError): verify.native_measures(altered,self.rows)

    def test_signed_direction_and_budget(self):
        zeros=[0.]*16
        signs=[1.,-1.]*8
        theta,m,v=verify.advance(zeros,zeros,zeros,signs,3.,2.,1)
        self.assertTrue(all(x*y<0 for x,y in zip(theta,signs)))
        self.assertLess(verify.norm(theta),2.)
        for i in range(2,12):
            theta,m,v=verify.advance(theta,m,v,signs,3.,2.,i)
            self.assertLessEqual(verify.norm(theta),2.+1e-12)
        self.assertAlmostEqual(verify.norm(theta),2.)

if __name__=="__main__":
    unittest.main()
