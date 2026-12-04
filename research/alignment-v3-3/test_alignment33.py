"""CPU-only synthetic fixtures. No model, reference file or evaluation panel."""
import math
from types import SimpleNamespace
import unittest

import torch
from torch.nn.functional import normalize

from alignment33 import Aligned, basis, direction, predict, strength
from influence32 import RADIUS


def reference_strength(a, b, w):
    """Independent scalar implementation of the five full-vocabulary updates."""
    avg_a = sum(x * y for x, y in zip(a, w, strict=True))
    avg_b = sum(x * y for x, y in zip(b, w, strict=True))
    t = 0.
    for _ in range(5):
        logits = [2 * (x - avg_a + t * (y - avg_b)) for x, y in zip(a, b, strict=True)]
        peak = max(logits)
        shifted = [math.exp(x - peak) for x in logits]
        total = sum(shifted)
        gap = .5 * (peak + math.log(total))
        descent = avg_b - sum(x * y for x, y in zip(b, shifted, strict=True)) / total
        t = min(.30, max(.00001, t + max(gap - .01, 0.) / max(descent, .01)))
    return t


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(330071)
        width = 21
        cls.h, cls.r = torch.randn(2, 16, width, generator=gen)
        cls.on = torch.arange(len(cls.h)) % 4 != 0
        cls.factor = torch.diag(torch.linspace(.25, 2., width))
        W = torch.randn(93, width, generator=gen)
        D = torch.linspace(.7, 1.3, width)
        eps = 1.e-6
        cls.rt = SimpleNamespace(head_weight=W,
            base=SimpleNamespace(output_norm=D, config=SimpleNamespace(eps=eps)),
            head=lambda x: (x * (x.square().mean(1, keepdim=True)+eps).rsqrt() * D) @ W.T)
        cls.weights = (.72, .65, .18)
        cls.shuffled_weights = (.48, -.26, .81)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_linear_map_and_normalized_basis(self):
        z = basis(self.h, self.r, self.factor)
        expected = torch.stack((normalize(self.h), normalize(self.r),
                                normalize(self.r / self.factor.diagonal().square())), dim=2)
        torch.testing.assert_close(z, expected)
        torch.testing.assert_close(basis(3.5*self.h, .001*self.r, self.factor), z)
        a, b, c = self.weights
        torch.testing.assert_close(predict(z, self.weights),
                                   a*expected[:, :, 0] + b*expected[:, :, 1] + c*expected[:, :, 2])

    def test_tangent_and_difference(self):
        z = basis(self.h, self.r, self.factor)
        x = normalize(self.h)
        f = predict(z, self.weights)
        d = direction(z, self.weights, "difference")
        tangent = direction(z, self.weights, "tangent")
        torch.testing.assert_close(d, normalize(f-x))
        torch.testing.assert_close(tangent.norm(dim=1), torch.ones(len(x)))
        self.assertLess(float((x*tangent).sum(1).abs().max()), 1e-6)
        self.assertFalse(torch.allclose(d, tangent))
        torch.testing.assert_close(direction(z, self.weights, "raw"), normalize(self.r))

    def test_degenerate_fallback_and_epsilon(self):
        # Exactly collinear prediction has no tangent. The registered fallback
        # to the raw read is finite, but need not be orthogonal to the query.
        h = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        r = torch.tensor([[3., 4., 0.], [0., 1., 2.]])
        z = basis(h, r, torch.eye(3))
        for kind in ("difference", "tangent"):
            torch.testing.assert_close(direction(z, (1., 0., 0.), kind), normalize(r))
        self.assertTrue(torch.isfinite(basis(0*h, 0*r, torch.eye(3))).all())

    def test_scalar_strength_floor_cap_and_interior(self):
        a = torch.tensor([[0., 0.], [1000., -1000.], [-100., 100.]], dtype=torch.float64)
        b = torch.tensor([[0., 20.], [1., 0.], [0., 0.]], dtype=torch.float64)
        w = torch.tensor([[0., 1.]]*3, dtype=torch.float64)
        expected = [reference_strength(*row) for row in zip(a.tolist(), b.tolist(), w.tolist(), strict=True)]
        values = strength(a, b, w)
        torch.testing.assert_close(values, torch.tensor(expected, dtype=a.dtype), rtol=1e-12, atol=1e-12)
        self.assertLess(1e-5, float(values[0]))
        self.assertLess(float(values[0]), RADIUS)
        self.assertEqual(float(values[1]), .30)
        self.assertEqual(float(values[2]), 1e-5)

    def test_same_budget_aligned_raw_and_shuffled(self):
        active = self.on
        original = [x.clone() for x in (self.h, self.r, self.factor)]
        results = []
        for kind in ("raw", "difference", "tangent"):
            for weights in (self.weights, self.shuffled_weights):
                model = Aligned(self.factor, weights, kind)
                delta, t = model.apply(self.rt, self.h, self.r, active)
                self.assertTrue(torch.isfinite(delta).all())
                self.assertTrue((t[active] > 0).all() and (t <= RADIUS).all())
                self.assertEqual(int(torch.count_nonzero(delta[~active])), 0)
                self.assertEqual(int(torch.count_nonzero(t[~active])), 0)
                torch.testing.assert_close(delta.norm(dim=1), t*self.h.norm(dim=1))
                if results:
                    self.assertTrue(torch.equal(t, results[0][1]))
                results.append((delta, t))
        self.assertTrue(torch.equal(results[0][0], results[1][0]))
        self.assertFalse(torch.allclose(results[2][0], results[3][0]))
        self.assertFalse(torch.allclose(results[4][0], results[5][0]))
        for before, after in zip(original, (self.h, self.r, self.factor), strict=True):
            self.assertTrue(torch.equal(before, after))

    def test_inactive_path_and_no_cross_lane_effect(self):
        reader = Aligned(self.factor, self.weights, "difference")
        # An entirely inactive batch cannot consult the head.
        d, t = reader.apply(None, self.h, self.r, torch.zeros_like(self.on))
        self.assertFalse(d.any() or t.any())
        r = self.r.clone()
        r[~self.on] = float("nan")
        d, t = reader.apply(self.rt, self.h, r, self.on)
        ref_d, ref_t = reader.apply(self.rt, self.h, self.r, self.on)
        self.assertTrue(torch.equal(d, ref_d) and torch.equal(t, ref_t))
        trainable = self.r.clone().requires_grad_(True)
        out, scale = reader.apply(self.rt, self.h, trainable, self.on)
        self.assertFalse(out.requires_grad or scale.requires_grad)
        torch.testing.assert_close(out, ref_d)

    def test_reject_unregistered_policies(self):
        with self.assertRaises(ValueError):
            Aligned(self.factor, (1., 2.), "difference")
        with self.assertRaises(ValueError):
            Aligned(self.factor, self.weights, "unknown")
        with self.assertRaises(ValueError):
            direction(basis(self.h, self.r, self.factor), self.weights, "unknown")


if __name__ == "__main__":
    unittest.main()
