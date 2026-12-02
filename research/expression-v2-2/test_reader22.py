"""Model-free deployment, initialization, parity, ownership and bound checks."""
import tempfile
from pathlib import Path
import unittest

import torch

from reader22 import ARMS, COEFFICIENT_LIMIT, NATIVE_RADIUS, Memory, Reader, state_digest


class ReaderChecks(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(221)
        self.old = Memory(32, "ridge62", "corrected", 201)
        # Exercise the trained terms rather than relying on a zero bridge.
        with torch.no_grad():
            for name, p in self.old.named_parameters():
                if name.endswith("up.weight"):
                    p.normal_(std=.035, generator=self.generator)
            self.old.lexical_gain.fill_(.23)
            self.old.background_gain.fill_(.17)
        self.k, self.v, self.h = [torch.randn(3, 32, generator=self.generator) for _ in range(3)]
        self.S = self.old.write(self.old.initial(3), self.k, self.v, self.v).detach()

    def test_exact_inherited_and_cached_parity(self):
        answer = self.old.query(self.S, self.k, self.h).detach()
        self.assertFalse(torch.equal(answer, self.h))
        for arm in ARMS:
            model = Reader.from_v21(self.old, arm)
            read, base = model.frozen_read(self.S, self.k, self.h)
            for candidate in (base, model.query(self.S,self.k,self.h), model.query_from_read(read,self.k,self.h),
                              model.query_from_read(read,self.k,self.h,base)):
                self.assertTrue(torch.equal(candidate, answer), arm)
            self.assertTrue(torch.equal(model.write(model.initial(3),self.k,self.v,self.v), self.S))
            self.assertEqual(model.bytes_per_stream, (32+62)*62*4)
            self.assertEqual(model.parameter_counts()["trainable"] == 0, arm=="A")

    def test_zero_and_physical_radius_after_parameter_changes(self):
        for arm in ARMS:
            model=Reader(self.old,arm)
            with torch.no_grad():
                for p in model.parameters():
                    if p.requires_grad:
                        p.normal_(std=3.,generator=self.generator)
            self.assertTrue(torch.equal(model.query(model.initial(3),self.k,self.h),self.h),arm)
            self.assertTrue(torch.equal(model.query(torch.zeros_like(self.S),self.k,self.h),self.h),arm)
            self.assertTrue(torch.equal(model.query(self.S,self.k,torch.zeros_like(self.h)),
                                        torch.zeros_like(self.h)),arm)
            displacement=model.query(self.S,self.k,self.h)-self.h
            self.assertTrue(torch.all(displacement.norm(dim=1)<=NATIVE_RADIUS*self.h.norm(dim=1)+1e-5),arm)
            if arm!="A":
                self.assertFalse(torch.equal(model.query(self.S,self.k,self.h),self.old.query(self.S,self.k,self.h)))

    def test_trainable_parameters_are_isolated(self):
        digest=state_digest(self.old)
        for arm in ARMS[1:]:
            m=Reader(self.old,arm)
            params=[p for p in m.parameters() if p.requires_grad]
            opt=torch.optim.Adam(params,lr=.001)
            score=(m.query(self.S,self.k,self.h)*self.v).sum()
            opt.zero_grad(set_to_none=True)
            score.backward()
            self.assertTrue(all(p.grad is None for p in m.frozen.parameters()))
            self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in params))
            opt.step()
            self.assertEqual(state_digest(m.frozen),digest)
            self.assertTrue(torch.equal(m.query(m.initial(3),self.k,self.h),self.h))

    def test_oracle_feature_coordinates_match_distilled_path(self):
        m=Reader(self.old,"D")
        with torch.no_grad():
            m.coefficients.bias.copy_(torch.tensor([.14,-.13,.09,-.03]))
        r,z0=m.frozen_read(self.S,self.k,self.h)
        basis=m.oracle_basis(self.S,self.k,self.h)
        self.assertTrue(torch.equal(basis[:,:,0],z0-self.h))
        self.assertEqual(basis.shape,(3,32,4))
        self.assertTrue(torch.equal(m.oracle_basis(m.initial(3),self.k,self.h),torch.zeros_like(basis)))
        weights=m.predict_coefficients(r,self.k,self.h)
        self.assertTrue((weights.abs()<=COEFFICIENT_LIMIT).all())
        displacement=torch.bmm(basis,weights.unsqueeze(-1)).squeeze(-1)
        ratio=(NATIVE_RADIUS*self.h.norm(dim=1,keepdim=True)/displacement.norm(dim=1,keepdim=True)).clamp_max(1)
        torch.testing.assert_close(m.query(self.S,self.k,self.h),self.h+displacement*ratio,rtol=2e-6,atol=3e-6)

    def test_checkpoint_roundtrip_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.pt"
            m=Reader(self.old,"C")
            with torch.no_grad():
                m.direction.weight.normal_(std=.13,generator=self.generator)
            m.save(path)
            with self.assertRaises(FileExistsError):
                m.save(path)
            reread=Reader.load(path,source=self.old)
            self.assertTrue(torch.equal(m.query(self.S,self.k,self.h),reread.query(self.S,self.k,self.h)))
            self.assertTrue(all(not p.requires_grad for p in reread.frozen.parameters()))
            with self.assertRaises(ValueError):
                Reader.load(path,source=Memory(32,"ridge62","corrected",202))


if __name__=="__main__":
    unittest.main()
