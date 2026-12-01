import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

spec=importlib.util.spec_from_file_location("fixture_phase_a",Path(__file__).with_name("phase_a.py"))
phase=importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase)


class FrozenGeometryTests(unittest.TestCase):
    def test_reference_shift_and_svd_cutoff(self):
        w=torch.diag(torch.tensor([1.,.1,.001,.0009,1e-9,0.],dtype=torch.float64))
        f,r=phase.factor(w)
        self.assertEqual(r["numerical_rank"],4)
        self.assertEqual(r["inverse_rank"],3)
        self.assertIsNone(r["full_condition_2"])
        cx=torch.arange(6,dtype=torch.float64)/10
        cy=cx@w.T
        x=torch.tensor([[2.,1.,3.,4.,5.,6.]])+cx
        z=x@w.T
        xr=phase.undo(z,cy,cx,f)
        torch.testing.assert_close(xr[:,:3],x[:,:3])
        torch.testing.assert_close(xr[:,3:],cx[None,3:])

    def test_nonnormal_rectangular_map_and_center(self):
        w=torch.tensor([[0.,2.,0.],[3.,0.,0.]],dtype=torch.float64)
        f,_=phase.factor(w)
        x=torch.tensor([[1.,2.,11.]],dtype=torch.float64)
        cx=torch.tensor([3.,2.,5.],dtype=torch.float64)
        got=phase.undo(x@w.T,cx@w.T,cx,f)
        torch.testing.assert_close(got,torch.tensor([[1.,2.,5.]],dtype=x.dtype))

    def test_scatter_and_restricted_geometry(self):
        gen=torch.Generator().manual_seed(5)
        w=torch.diag(torch.tensor([2.,.5,.001,.0001],dtype=torch.float64))
        x=torch.randn((8,2),dtype=torch.float64,generator=gen)
        x=torch.cat((x,torch.zeros_like(x)),dim=1)
        refs=[]
        for offset in (0.,.2,50.):
            v=x+offset
            refs.append({k:(v@w.T if k=="projected" else v) for k in phase.STAGES})
        r=phase.geometry(refs,w,phase.factor(w)[0])
        self.assertEqual(r["cue_basis_rank"],2)
        np.testing.assert_allclose(r["restricted_singular_values"],[2.,.5],atol=1e-12)
        self.assertLess(r["reference_scatter"]["mix"]["within_trace"],1e-20)
        self.assertAlmostEqual(r["fraction_input_basis_retained_by_inverse"],1.)
        self.assertLess(r["class_mean_output_relative_error"],1e-12)
        # Reference-free diagnostic geometry reads exactly two prototype contexts.
        refs[2]["mix"].fill_(float("nan"))
        self.assertEqual(phase.geometry(refs,w,phase.factor(w)[0])["cue_basis_rank"],2)

    def test_paired_bootstrap_and_permuted_score_controls(self):
        rows=[]
        for domain in phase.DOMAINS:
            for i in range(32):
                s=np.eye(32)[i].tolist()
                t=np.eye(32)[i^1].tolist()
                arm={"own":s,"swapped":t,"zero":[0.]*32}
                rows.append(dict(domain=domain,context_id=i//2,lane=i%2,cue_id=i,donor_trial_id=i^1,trial_id=i,
                                 scores={k:arm for k in ("mix","projected","inverse")}))
        summary=phase.replay_rows(rows)
        for domain in phase.DOMAINS:
            a=summary[domain]
            self.assertEqual(a["inverse/own"]["top32"],dict(mean=1.,ci95=[1.,1.]))
            self.assertEqual(a["inverse/swapped"]["two"]["mean"],0.)
            self.assertEqual(a["inverse/zero"]["two"]["mean"],.5)
            self.assertEqual(a["inverse/own/cyclic"]["top32"]["mean"],0.)
            self.assertEqual(a["inverse-projected/own"]["two"],dict(mean=0.,ci95=[0.,0.]))
            self.assertEqual(a["inverse/own/label_permutation_null"]["ge_counts"],[0,0,0])

    def test_historical_counts_from_pinned_immutable_archive(self):
        panel,idx=phase.load_archive()
        self.assertEqual(len(panel["keyed"]),128)
        r=phase.historical_counts(idx)
        self.assertEqual(r["A/familiar"]["mix/own"]["two_hits"],32.)
        self.assertEqual(r["A/unseen"]["projected/own"]["two_hits"],21.)
        self.assertEqual(r["B/familiar"]["projected/own"]["two_hits"],16.)
        self.assertEqual(r["B/unseen"]["native/own"]["full_hits"],0)

    def test_fresh_score_lane_and_control_order(self):
        from types import SimpleNamespace
        g=torch.Generator().manual_seed(8)
        x=torch.randn(4,4,generator=g).double()
        y=torch.zeros(1,4,dtype=torch.float64)
        w=torch.diag(torch.tensor([1.,2.,3.,4.],dtype=torch.float64))
        obs={k:x@w.T if k=="projected" else x for k in phase.STAGES}
        zobs={k:y for k in phase.STAGES}
        read={}
        for d in phase.DOMAINS:
            for k in phase.STAGES:
                read[d,k]=(y[0],torch.randn(32,4,generator=g).double(),1.)
        groups={("A","familiar"):[0,1],("A","unseen"):[2,3]}
        scores,err=phase.fresh_scores([{}]*4,obs,zobs,x,SimpleNamespace(groups=groups),read,phase.factor(w)[0])
        self.assertTrue(max(r["error_norm"] for r in err)<1e-12)
        for i,row in enumerate(scores):
            np.testing.assert_allclose(row["mix"]["own"],row["inverse"]["own"])
            self.assertEqual(row["mix"]["swapped"],scores[i^1]["mix"]["own"])
            self.assertEqual(row["first"]["zero"],[0.]*32)

    @torch.inference_mode()
    def test_enrollment_to_paired_native_and_geometry_fixture(self):
        v15,ch,fxt=phase.module("run"),phase.module("channel"),phase.module("test_channel")

        class FiveSpliceFixture(fxt.TinyWeb):
            def __init__(self):
                super().__init__()
                self.splices=torch.nn.ModuleList(fxt.TinySplice(5,4) for _ in range(5))
                self.register_buffer("initial_packets",torch.zeros(4,5))

            def reset_state(self):
                self.packet_state=None

            def forward(self,ids):
                # Tiny deterministic token representations, no checkpoint-backed model.
                h=self.base.embedding(ids % 120).cumsum(dim=1)
                p=self.initial_packets if self.packet_state is None else self.packet_state
                p=p.reshape(-1,1,4,5).expand(len(ids),ids.shape[1],4,5)
                for sp in self.splices:
                    h,p,_=sp(h,p)
                self.packet_state=p[:,-1].clone()
                return self.base.W(h)

        torch.manual_seed(8)
        web=FiveSpliceFixture().eval().requires_grad_(False)
        panel,old=phase.load_archive()
        zero=ch.capture(web,web.initial_packets[None])
        w=web.splices[0].read["output"].weight
        factors,_=phase.factor(w)
        readers,ref=phase.enroll(v15,ch,web,panel["references"],zero,w,factors,lambda:None)
        rows=panel["keyed"][:2]
        choices=v15.Choices(rows)
        hs,banks,_=v15.old.history(web,torch.tensor([r["history"] for r in rows]))
        cap=ch.capture(web,banks)
        rec,_=phase.fresh_scores(rows,ch.features(cap),ch.features(zero),hs["first"],choices,readers,factors)
        native=v15.ordinary_native(cap["logits"],zero["logits"],choices)
        geo={}
        for arm,other in (("donor",v15.expanded(cap,indices=choices.twin)),("zero",zero)):
            _,receipt=ch.decompose(web,cap,other)
            geo[arm]=receipt[0]
        self.assertEqual(set(ref),set(phase.DOMAINS))
        for name in (*phase.STAGES,"inverse"):
            self.assertEqual(rec[0][name]["own"],rec[1][name]["swapped"])
        self.assertEqual(native[0]["own"]["scores"],native[1]["swapped"]["scores"])
        self.assertTrue(all(r["mix_max_abs_error"]<1e-7 for r in geo.values()))
        fake=dict(trial_id=0,scores=rec[0],native=native[0],intact=native[0]["own"],decomposition=geo)
        receipt=phase.compare(old,fake)
        self.assertFalse(receipt["all_winners_equal"])
        self.assertGreater(receipt["max_abs_scores"]["native"],0)


if __name__=="__main__":
    unittest.main()
