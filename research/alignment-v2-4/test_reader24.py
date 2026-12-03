"""Small CPU fixtures. No checkpoint or external model required."""
from pathlib import Path
import tempfile
import unittest

import torch

from reader24 import ARMS, TRAINED, Memory, Reader, Reader22, state_digest


def source(seed=201):
    return Reader22(Memory(72, "ridge62", "corrected", seed), "D")


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(24001)
        self.base = source()
        self.key, self.value, self.ctx = torch.randn(3, 5, 72)
        self.direction = torch.nn.functional.normalize(self.value,dim=1)

    def test_frozen_ridge_with_actual_original_context(self):
        orig = self.base
        for arm in ARMS:
            model = Reader(orig,arm)
            x = self.value if arm == "A" else self.direction
            zero = model.initial(5)
            state,trace = model.write_traced(zero,self.key,x,self.ctx)
            prior,t0 = orig.write_traced(zero,self.key,self.value,self.ctx)
            self.assertTrue(torch.equal(state[:,72:],prior[:,72:]))
            self.assertTrue(torch.equal(t0["beta"],trace["beta"]))
            self.assertTrue(torch.equal(t0["key"],trace["key"]))
            self.assertEqual(model.bytes_per_stream,state[0].numel()*4)
            if arm == "A":
                self.assertTrue(torch.equal(state,prior))
                self.assertTrue(torch.equal(model.query(state,self.key,self.ctx),orig.query(prior,self.key,self.ctx)))
            else:
                self.assertTrue(torch.equal(model.stored_direction(self.key,x),self.direction))
                # Solve the same weighted normal equations in fp64.
                k = trace["key"].double()
                beta = trace["beta"].double()
                cov = .25*torch.eye(62) + beta[:,None,None]*k[:,:,None]*k[:,None,:]
                cross = beta[:,None,None]*self.direction.double()[:,:,None]*model.value_norm*k[:,None,:]
                expected = torch.linalg.solve(cov,cross.transpose(1,2)).transpose(1,2)
                torch.testing.assert_close(state[:,:72].double(),expected,atol=2e-6,rtol=1e-5)
            self.assertTrue(torch.equal(model.query(zero,self.key,self.ctx),self.ctx))
            self.assertEqual(model.parameter_counts()["trainable"],2 if arm in TRAINED else 0)

    def test_exact_effective_blend_and_clipping(self):
        for name in ARMS[1:]:
            m = Reader(self.base,name)
            for r in (torch.zeros_like(self.ctx), -500*self.ctx, .005*self.ctx, self.key):
                z,a,b = m.blend(r,self.ctx)
                torch.testing.assert_close(z,a*r+b*self.ctx,rtol=0,atol=0)
                self.assertTrue((a>=0).all() and (b>0).all() and (b<=1).all())
                self.assertTrue(((z-self.ctx).norm(dim=1)<=4*self.ctx.norm(dim=1)+1e-5).all())
            if name in TRAINED:
                self.assertTrue((b<1).all())

    def test_reader_save_frozen_identity_and_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ARMS:
                path = Path(folder)/name
                model = Reader(self.base,name)
                if name in TRAINED:
                    with torch.no_grad():
                        model.gate.add_(.1)
                model.save(path)
                actual = Reader.load(path,self.base)
                self.assertEqual(state_digest(model),state_digest(actual))
                self.assertEqual(actual.arm,name)
                with self.assertRaises(ValueError):
                    Reader.load(path,source(202))

    def test_degenerate_zero_value_and_invalid_inputs(self):
        model = Reader(self.base,"C_gate")
        zeros = torch.zeros_like(self.key)
        state = model.write(model.initial(5),self.key,zeros,self.ctx)
        self.assertTrue(torch.equal(model.retrieve(state,self.key),zeros))
        with self.assertRaises(ValueError):
            model.write(state,self.key,self.value,self.ctx)
        with self.assertRaises(ValueError):
            Reader(self.base,"D")


if __name__=="__main__":
    unittest.main()
