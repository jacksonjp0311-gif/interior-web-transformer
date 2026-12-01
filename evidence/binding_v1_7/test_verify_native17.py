"""Synthetic raw-score fixtures for the independent archive recount; no checkpoint or sealed observations."""
from itertools import product
import unittest
import numpy as np

import verify_native17 as v


def vector(i, value=2):
    x=[0.]*32; x[i]=value
    return dict(c=i,v=i,logsumexp=7.5,scores=x)


class VerifyNative17Tests(unittest.TestCase):
    def test_exact_four_cluster_interval(self):
        vals=[-.7,0,.25,2]
        raw=[np.mean([vals[i] for i in ids]) for ids in product(range(4),repeat=4)]
        out=v.exact(vals)
        np.testing.assert_allclose(out["ci95"],np.percentile(raw,[2.5,97.5]))
        self.assertAlmostEqual(out["mean"],np.mean(vals))
        with self.assertRaises(ValueError):v.exact(vals[:3])

    def test_direct_crossed_normalization_and_additive_null(self):
        ids=list(range(32))
        # Correct assignments win by two logits on both query tokens.
        cells={("A",0):vector(0),("A",1):vector(1),("C",0):vector(1),("C",1):vector(0)}
        self.assertAlmostEqual(v.four_logit_interaction(cells,ids,[0,1]),2.)
        cells["C",0]=cells["A",0]; cells["C",1]=cells["A",1]
        self.assertEqual(v.four_logit_interaction(cells,ids,[0,1]),0.)
        cells["A",0]=cells["A",1]=vector(0); cells["C",0]=cells["C",1]=vector(1)
        self.assertEqual(v.four_logit_interaction(cells,ids,[0,1]),0.)

    def test_head_and_unreconstructable_winner(self):
        ids=list(range(32)); z=vector(7)
        x=v.compute_head(z,ids,7,0)
        self.assertEqual(x["restricted"],1)
        self.assertAlmostEqual(x["candidate_ce"],np.log(1+31*np.exp(-2)))
        z["v"]=35
        self.assertEqual(v.compute_head(z,ids,7,0)["unrestricted"],0)
        z["v"]=6
        with self.assertRaises(ValueError):v.compute_head(z,ids,7,0)
        z["v"]=7; z["logsumexp"]=1.
        with self.assertRaises(ValueError):v.compute_head(z,ids,7,0)

    def test_reciprocal_cache_and_duplicate_rejection(self):
        data={}
        v.fixed(data,(1,0,"zero"),vector(0))
        v.fixed(data,(1,0,"zero"),vector(0))
        with self.assertRaises(ValueError):v.fixed(data,(1,0,"zero"),vector(1))
        with self.assertRaises(ValueError):v.unique([{"id":2},{"id":2}],lambda r:r["id"])

    def test_progressive_qualification_counts(self):
        competence,controls,native=v.planned("single","historical")
        self.assertEqual(len(competence),48)
        self.assertEqual(len(controls),16)
        self.assertEqual(len(native),112)
        self.assertEqual(len(v.planned("crossed","combined")[2]),336)
        self.assertEqual(len(v.planned("delays","combined")[2]),336+6*32*3)
        self.assertEqual(len(v.planned("delays","historical")[2]),336+6*32*2)

    def test_edit_break_rate_requires_correct_start(self):
        ids=list(range(32));frm={"A":{"answers":[1,2]},"change1":{"answers":[3,2]},"change2":{"answers":[1,4]}}
        dev={"candidates":ids,"contexts":[{"form":frm}]}
        rows=[]
        for j in (0,1):
            for q in (0,1):
                old=frm["A"]["answers"];new=frm["change"+str(j+1)]["answers"]
                pre=vector(old[q]);pre["v"]=99
                post=vector(new[q] if j==q else 7);post["v"]=99
                rows.append(dict(context=0,model="historical",changed_key=j,query=q,old_target=old[q],target=new[q],
                                 original_changed_value=old[j],replacement=new[j],candidates=ids,before=pre,after=post,
                                 bank_edit_norm=1.1,read_edit_norm=.3))
        r=v.edit_replay(rows,dev,"historical",False)
        self.assertEqual(r["historical/restricted"]["collateral_at_risk"],2)
        self.assertEqual(r["historical/restricted"]["break_rate"],1.)
        self.assertEqual(r["historical/unrestricted"]["collateral_at_risk"],0)
        self.assertIsNone(r["historical/unrestricted"]["break_rate"])
        self.assertEqual(r["historical/restricted"]["target_preference_shift"],4.)

    def test_gates_block_unlicensed_scope(self):
        gates=v.decisions({}, {}, {"A/single":{"intact":{"n":8,"unrestricted":6}}}, {},
                         {"selected":"historical","intact_development_qualified":{"single":True}}, {})
        self.assertEqual(gates["A/single/0/immediate/intact_competence"],"FAIL")
        self.assertEqual(gates["A/crossed/0/immediate/crossed_D"],"BLOCKED")
        self.assertEqual(gates["B/crossed/8/unrelated/retention_unrestricted"],"BLOCKED")


if __name__=="__main__":unittest.main()
