"""Model-free tests for native rank geometry, ties, bounds and buffered minima."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from geometry22 import max_margin, min_norm, ray_interval
from oracle22 import physical_factor, projected, score


class GeometryTests(unittest.TestCase):
    def test_open_endpoints(self):
        ids=np.array([4,7,8])
        cut=ray_interval([-1,3,2],[1,-1,0],ids,5)
        self.assertTrue(cut["strictly_feasible"])
        self.assertEqual((cut["low"],cut["high"],cut["lower_competitor"],cut["upper_competitor"]),(1,3,4,7))
        self.assertFalse(cut["minimum_attained"])
        self.assertEqual(cut["witness_gain"],2)

    def test_ties_empty_boundaries_and_zero_vector(self):
        self.assertFalse(ray_interval([0],[0],[9],8)["strictly_feasible"])
        self.assertFalse(ray_interval([-2],[1],[5],2)["strictly_feasible"])
        self.assertFalse(ray_interval([-1,1],[1,-1],[4,7],8)["strictly_feasible"])
        self.assertFalse(ray_interval([-1],[-1],[5],8)["strictly_feasible"])
        self.assertTrue(ray_interval([1],[0],[9],0)["strictly_feasible"])
        self.assertTrue(ray_interval([1],[0],[9],8)["minimum_attained"])
        self.assertFalse(ray_interval([-1],[1e-250],[9],8)["strictly_feasible"])

    def test_infeasible_dual(self):
        b=np.array([-2.,-2.]);g=np.array([[1.],[-1.]])
        L=np.ones((1,1));ids=np.array([71,90])
        result=max_margin(b,g,L,ids)
        self.assertEqual(result["status"],"infeasible_with_buffer")
        self.assertAlmostEqual(result["primal"],-2)
        self.assertAlmostEqual(result["upper"],-2)
        self.assertIsNone(min_norm(b,g,L,ids,result))

    def test_joint_physical_and_box_limits_and_min_norm(self):
        b=np.array([-1.,10.]);g=np.array([[1.,1.],[-1.,.3]])
        L=np.eye(2);ids=np.array([3,9])
        mx=max_margin(b,g,L,ids,box=8,radius=2)
        self.assertAlmostEqual(mx["primal"],2*np.sqrt(2)-1,places=4)
        self.assertLessEqual(mx["gap"],2.1e-5)
        mn=min_norm(b,g,L,ids,mx,box=8,radius=2)
        exact=(1+mn["margin_target"])/np.sqrt(2)
        self.assertLessEqual(mn["lower"],exact+1e-6)
        self.assertAlmostEqual(mn["norm_ratio"],exact,places=4)
        mx2=max_margin(b,g,L,ids,box=.6,radius=20)
        self.assertAlmostEqual(mx2["primal"],.2,places=6)

    def test_degenerate_basis_and_zero_target_margin(self):
        b=np.zeros(2);g=np.zeros((2,4));L=np.zeros((4,4));ids=np.arange(2)
        mx=max_margin(b,g,L,ids)
        self.assertEqual(mx["status"],"near_boundary_or_unresolved")
        self.assertIsNone(min_norm(b,g,L,ids,mx))
        mx=max_margin(np.array([2.,3.]),g,L,ids)
        self.assertAlmostEqual(min_norm(np.array([2.,3.]),g,L,ids,mx)["norm_ratio"],0)

    def test_native_receipt_and_full_table_replay(self):
        import json
        from pathlib import Path
        import tempfile
        from oracle22 import check_row, raw_table, replay
        random=torch.Generator().manual_seed(77)
        h=torch.randn(10,generator=random); B=torch.randn(10,4,generator=random)
        r=torch.randn(10,generator=random); anchor=r/r.norm()
        W=torch.randn(30,10,generator=random);D=torch.randn(10,generator=random)
        eps=1e-5
        runtime=SimpleNamespace(base=SimpleNamespace(output_norm=D,config=SimpleNamespace(eps=eps)),head_weight=W)
        runtime.head=lambda Z:(Z*torch.rsqrt(Z.square().mean(-1,keepdim=True)+eps)*D)@W.T
        model=SimpleNamespace(reference_from_read=lambda r,h:h+r)
        proj=projected(runtime,h[None],B[None])[0]
        group={"group":0,"values":[2,3]}
        row,_=check_row(runtime,split="dev",group=group,seed=201,a=0,q=0,h=h,r=r,z0=h+B[:,0],B=B,
                        anchor=anchor,value=anchor,projection=proj,model=model,deadline=None)
        row["full_projection_file"]="oracle_dev_201_first.jsonl.gz"
        self.assertTrue(row["head_parity"])
        self.assertFalse(row["teacher_returned"])
        with tempfile.TemporaryDirectory() as directory:
            dest=Path(directory);raw_table(dest/row["full_projection_file"],proj)
            (dest/"oracle_rows.jsonl").write_text(json.dumps(row)+"\n")
            statuses={"dev/"+k+"/"+s["max_margin"]["status"]:1 for k,s in row["span"].items()}
            (dest/"oracle_summary.json").write_text(json.dumps({"counts":{"dev":1},"span_statuses":statuses,
                                                    "train_teachers":0,"status":"fixture"}))
            self.assertEqual(replay(dest)["full_vocabulary_scans"],1)

    def test_effective_rows_agree_with_actual_head(self):
        gen=torch.Generator().manual_seed(23)
        h=torch.randn(3,15,generator=gen);basis=torch.randn(3,15,4,generator=gen)
        W=torch.randn(33,15,generator=gen); scale=torch.randn(15,generator=gen)
        base=SimpleNamespace(config=SimpleNamespace(eps=1e-5),output_norm=scale)
        runtime=SimpleNamespace(base=base,head_weight=W)
        P=projected(runtime,h,basis);c=torch.tensor([1.,-.3,.8,1.1])
        z=h+basis@c
        nz=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+base.config.eps)
        native=(nz*scale)@W.T
        ratio=torch.sqrt((h.square().mean(1)+base.config.eps)/(z.square().mean(1)+base.config.eps))
        for i in range(3):
            predicted=(P[i,:,0]+P[i,:,1:]@c.numpy())*ratio[i].item()
            np.testing.assert_allclose(native[i].numpy(),predicted,rtol=1e-5,atol=1e-5)
            self.assertEqual(score(predicted,1)["winner"],native[i].argmax().item())
            R=physical_factor(basis[i].double().numpy(),h[i].double().numpy())
            self.assertAlmostEqual(np.linalg.norm(R@c.numpy()),float((z[i]-h[i]).norm()/h[i].norm()),places=5)


if __name__=="__main__":
    unittest.main()
