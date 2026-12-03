"""Model-free tests of the registered directions and trainable parameter boundary."""
import tempfile
from pathlib import Path
import unittest

import torch

from reader23 import DIRECTIONS, Memory, Reader, Reader22, state_digest, walsh_signs


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(123)
        self.old = Reader22(Memory(64, "ridge62", "corrected", 201), "D").eval()
        with torch.no_grad():
            for name, parameter in self.old.named_parameters():
                if name.endswith("up.weight") or name.startswith("coefficients"):
                    parameter.normal_(std=.04, generator=self.rng)
        self.k, self.v, self.h = [torch.randn(4, 64, generator=self.rng) for _ in range(3)]
        self.bank = self.old.write(self.old.initial(4), self.k, self.v, self.v)
        self.r, self.z = self.old.frozen_read(self.bank, self.k, self.h)

    def test_all_widths_exact_initialization_and_nested_direction(self):
        base = self.old.query(self.bank, self.k, self.h)
        self.assertFalse(torch.equal(base, self.h))
        full = Reader.from_v22(self.old, 32).oracle_basis(self.bank, self.k, self.h)
        for width in DIRECTIONS:
            m = Reader.from_v22(self.old, width)
            self.assertTrue(torch.equal(m.query(self.bank, self.k, self.h), base))
            self.assertTrue(torch.equal(m.query_from_read(self.r, self.k, self.h, self.z), base))
            self.assertTrue(torch.equal(m.oracle_basis(self.bank, self.k, self.h), full[:, :, :width]))
            self.assertTrue(torch.equal(m.write(m.initial(4), self.k, self.v, self.v), self.bank))
            self.assertEqual(m.bytes_per_stream, self.old.bytes_per_stream)
            self.assertEqual(m.parameter_counts()["trainable"], self.old.parameter_counts()["trainable"] + 17*(width-4))
        self.assertEqual(torch.linalg.matrix_rank(full[0]).item(), 32)
        signs = walsh_signs(64, 28)
        self.assertTrue(torch.equal(signs.T @ signs, 64*torch.eye(28)))
        self.assertTrue(torch.equal(signs.sum(0), torch.zeros(28)))

    def test_trained_radii_and_zero_state(self):
        for width in DIRECTIONS:
            m = Reader(self.old, width)
            with torch.no_grad():
                for p in m.parameters():
                    if p.requires_grad:
                        p.normal_(std=2., generator=self.rng)
            coeff = m.predict_coefficients(self.r, self.k, self.h)
            basis = m.oracle_basis(self.bank, self.k, self.h)
            shift = torch.bmm(basis, coeff.unsqueeze(-1)).squeeze(-1)
            expect = self.h + shift*(4*self.h.norm(dim=1,keepdim=True)/shift.norm(dim=1,keepdim=True)).clamp_max(1)
            torch.testing.assert_close(m.query(self.bank,self.k,self.h), expect, rtol=1e-5, atol=4e-5)
            self.assertLessEqual(coeff.abs().max().item(), 8.)
            self.assertTrue(torch.equal(m.query(m.initial(4), self.k, self.h), self.h))
            self.assertTrue(torch.equal(m.query(self.bank, self.k, torch.zeros_like(self.h)), torch.zeros_like(self.h)))
            self.assertTrue(torch.all((m.query(self.bank,self.k,self.h)-self.h).norm(dim=1)<=4*self.h.norm(dim=1)+1e-5))

    def test_training_isolation_and_gradient_to_added_coordinates(self):
        m = Reader(self.old, 32)
        original = state_digest(self.old)
        frozen = state_digest(m.frozen)
        loss = (m.query(self.bank,self.k,self.h)*self.v).sum()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in m.frozen.parameters()))
        self.assertTrue(torch.all(m.extra_coefficients.weight.grad.abs().sum(1)>0))
        torch.optim.SGD((p for p in m.parameters() if p.requires_grad), lr=.001).step()
        self.assertEqual(state_digest(m.frozen), frozen)
        self.assertEqual(state_digest(self.old), original)
        self.assertFalse(torch.equal(m.query(self.bank,self.k,self.h), self.old.query(self.bank,self.k,self.h)))

    def test_checkpoint_and_source_binding(self):
        m = Reader(self.old, 8)
        with torch.no_grad():
            m.extra_coefficients.bias.fill_(.23)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"checkpoint.pt"
            m.save(path)
            with self.assertRaises(FileExistsError):
                m.save(path)
            for source in (None,self.old):
                restored = Reader.load(path, source=source)
                self.assertTrue(torch.equal(restored.query(self.bank,self.k,self.h), m.query(self.bank,self.k,self.h)))
                self.assertEqual(restored.source_v22_digest, state_digest(self.old))
            with self.assertRaises(ValueError):
                Reader.load(path, source=Reader22(Memory(64,"ridge62","corrected",202),"D"))
            wrong = torch.load(path, weights_only=True)
            wrong["state"]["frozen.lexical_gain"] += 1
            p2 = Path(tmp)/"invalid.pt"
            torch.save(wrong,p2)
            with self.assertRaises(ValueError):
                Reader.load(p2,source=self.old)

    def test_rejects_invalid_source_or_width(self):
        with self.assertRaises(ValueError):
            Reader(self.old,5)
        with self.assertRaises(ValueError):
            Reader(Reader22(self.old.frozen,"C"),4)


if __name__ == "__main__":
    unittest.main()
