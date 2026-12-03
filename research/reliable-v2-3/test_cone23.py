"""Model-free native-margin, trust, separation, and public replay checks."""
import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from cone23 import WIDTHS, boundary, factors, solve
from oracle23 import books_ok, key, measure, recount


class ConeChecks(unittest.TestCase):
    def test_epsilon_and_rank_deficiency(self):
        rng = np.random.default_rng(11)
        h = rng.normal(size=14)
        B = np.column_stack((h, -h, rng.normal(size=len(h))))
        F, Q, trust = factors(h, B, 1e-4)
        for c in (np.ones(3), np.array([-1., 0., 0.]), np.array([0., 1., 0.]), np.zeros(3)):
            z = h+B@c
            den, dose, align = boundary(c, F, Q, trust)
            self.assertAlmostEqual(den, np.sqrt((z@z+len(h)*1e-4)/(h@h+len(h)*1e-4)))
            self.assertAlmostEqual(dose, np.linalg.norm(B@c)/np.linalg.norm(h))
            self.assertAlmostEqual(align, h@z/(h@h))

    def test_all_competitors_and_wider_basis(self):
        rng = np.random.default_rng(23)
        h = np.array([1.,0.,0.])
        B = np.eye(3)[:,1:]
        F,Q,v = factors(h,B,1e-5)
        head = rng.uniform(-.005,.005,size=(101,3))
        head[97] = [2, 1, 0]
        head[51] = [1.9, -1, 0]
        head[80] = [0, 0, 3]
        table = head @ np.column_stack((h,B)) / np.sqrt((h@h)/len(h)+1e-5)
        small = solve(table,80,F[:,:2],Q[:,:1],v[:1])
        self.assertLess(small["projected_margin"], 1.)
        wide = solve(table,80,F,Q,v)
        z = h+B@wide["coeff"]
        observed = head@z/np.sqrt(z@z/len(z)+1e-5)
        target = observed[80]
        observed[80] = -np.inf
        self.assertGreaterEqual(target-observed.max(),1.)
        self.assertAlmostEqual(target-observed.max(),wide["projected_margin"])
        self.assertIn(int(observed.argmax()),wide["support"])

    def test_safe_restriction_and_zero_slope(self):
        h = np.array([1.,0.])
        B = -h.reshape(-1,1)
        F,Q,v = factors(h,B,1e-5)
        # Reversing h would win by >1; outside the registered trust halfspace.
        out = solve(np.array([[0.,0.],[2.,-2.]]),0,F,Q,v)
        self.assertLess(out["projected_margin"], 1.)
        self.assertGreaterEqual(1+v@out["coeff"],.05-1e-8)
        with self.assertRaises(TimeoutError):
            solve(np.zeros((2,2)),1,F,Q,v,deadline=time.monotonic()-1)
        constant = solve(np.zeros((2,2)),1,F,Q,v)
        self.assertEqual(constant["projected_margin"],0.)

    def test_split_checks(self):
        def book(name,first):
            return {"split":name,"groups":[{"group":i,"values":[first+i]} for i in range(8)]}
        books_ok(book("train",0),book("dev",10))
        for invalid in (book("dev",3),book("A",10)):
            with self.assertRaises(ValueError):
                books_ok(book("train",0),invalid)

    def test_native_and_replay_without_qwen(self):
        import torch
        rng = np.random.default_rng(123)
        h = torch.tensor([1.,0.,0.,0.])
        B = torch.from_numpy(rng.normal(0,.1,(4,32))).float()
        B[:,0] = torch.tensor([0.,1.,0.,0.])
        head = torch.tensor([[0.,3.,0.,0.],[1.,0.,0.,0.],[-1.,0.,0.,0.]])
        eps = .01
        class Runtime:
            def head(self,z):
                return (z * torch.rsqrt(z.square().mean(1,keepdim=True)+eps)) @ head.T
        rt = Runtime()
        tab = (head.double() @ torch.column_stack((h,B)).double() / np.sqrt(.25+eps)).numpy()
        group={"group":0,"values":[0,1],"facts":{"0":[[4,0],[4,1]]}}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            rows=[]; regions=[]; counts={}
            for split in ("train","dev"):
                observations = measure(rt,group,split,201,0,0,h,B,tab,eps,torch.zeros(4),rt.head(h[None])[0],
                                       {"same_winner":True,"max_abs":0.},None,split=="dev",dest)
                for row,region in observations:
                    self.assertTrue(row["validated"])
                    rows.append(row)
                    counts[f'{split}/201/{row["width"]}/native_witness']=1
                    if region:
                        self.assertEqual(region["split"],"train")
                        self.assertEqual(key(row),key(region))
                        regions.append(region)
            for fn,entries in (("cone_rows",rows),("cone_regions",regions)):
                (dest/(fn+".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in entries))
            (dest/"cone_summary.json").write_text(json.dumps({"counts":counts,"region_count":len(regions),
                                                              "status":"budget_incomplete"}))
            result = recount(dest)
            self.assertEqual(result["exhaustive_example_checks"],len(WIDTHS))
            self.assertEqual(result["certified_train_regions"],len(WIDTHS))


if __name__ == "__main__":
    unittest.main()
