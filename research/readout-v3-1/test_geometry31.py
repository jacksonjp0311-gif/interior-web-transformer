"""Small deterministic CPU fixtures. No checkpoint or study data are needed."""
import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import geometry31 as geo


class Head:
    def __init__(self, weight, D=None, eps=2.):
        self.head_weight = weight
        self.base = SimpleNamespace(output_norm=D if D is not None else torch.ones(weight.shape[1]),
                                    config=SimpleNamespace(eps=eps))

    def check_deadline(self):
        pass

    def head(self, z):
        n = z * torch.rsqrt(z.square().mean(1, keepdim=True) + self.base.config.eps)
        return (n * self.base.output_norm) @ self.head_weight.T


class Blend:
    def blend(self, raw, h):
        c = h.new_full((len(h), 1), .25)
        a = h.new_full((len(h), 1), .5)
        return c*h + a*raw, a, c


class IntervalTests(unittest.TestCase):
    def test_opposite_tie_breaks(self):
        # Target 1 beats lower ID 0 strictly, higher ID 2 weakly.
        r = geo.interval([1, 0, -3], [0, 1, 2], 1, 5)
        self.assertEqual((r["lo"], r["hi"]), (1, 3))
        self.assertFalse(geo.contains(r, 1))
        self.assertTrue(geo.contains(r, 3))
        self.assertEqual((r["lower_rival"], r["upper_rival"]), (0, 2))
        self.assertFalse(geo.interval([1, 0, -3], [0, 1, 2], 1, 1)["feasible"])

    def test_domain_singletons_and_duplicate_lines(self):
        self.assertTrue(geo.contains(geo.interval([0, 0], [0, 0], 0, 0), 0))
        self.assertEqual(geo.interval([0, 0], [0, 0], 1, 9)["flat_blocker"], 0)
        self.assertFalse(geo.interval([0, 1], [1, 1], 0, 9)["feasible"])
        self.assertTrue(geo.contains(geo.interval([0, 1, -1], [0, -1, 1], 0, 1), 1))
        # Two rivals bind at the same vertex, including a lower ID.
        self.assertFalse(geo.interval([1, 0, 1, -1], [-1, 0, -1, 1], 1, 2)["feasible"])
        with self.assertRaises(ValueError):
            geo.interval([1, np.nan], [0, 0], 0, 1)

    def test_whole_vocabulary_against_direct_argmax(self):
        rng = np.random.default_rng(391)
        for _ in range(200):
            A, B = rng.integers(-4, 5, size=(2, 10))
            for y in range(10):
                region = geo.interval(A, B, y, 3)
                for b in np.arange(25)/8:
                    self.assertEqual(geo.contains(region, b), np.argmax(A+b*B) == y)

    def test_chunked_double_projection_and_physical_cap(self):
        rng = torch.Generator().manual_seed(17)
        W = torch.randn(4101, 8, generator=rng)
        D = torch.randn(8, generator=rng)
        h, raw = torch.randn(2, 4, 8, generator=rng)
        A, B = geo.project(Head(W, D), h, raw)
        for x, dot in ((h, A), (raw, B)):
            torch.testing.assert_close(dot, (x.double()*D.double()) @ W.double().T,
                                       atol=1e-12, rtol=1e-12)
        c = geo.cap30(torch.tensor([[1000.], [1.], [32.]]), torch.tensor([[1.], [1.], [64.]]))
        torch.testing.assert_close(c, torch.tensor([16., 4/2048**.5, 2.]))

    def test_native_checks_at_both_boundaries_and_actual_background(self):
        h, r = torch.eye(2)*64
        rt = Head(torch.tensor([[1., 0.], [0., 1.], [-3., 2.]]), eps=31.)
        rows = geo.audit(rt, Blend(), h[None], r[None], torch.tensor([1]), torch.tensor([.5]),
                         h[None], torch.tensor([0]))
        x, = rows
        json.dumps(x, allow_nan=False)
        self.assertEqual(x["support"], [[0, -64., 64.], [2, 192., -64.]])
        self.assertEqual(len(x["projection_sha256"]), 64)
        self.assertTrue(x["precision_ok"] and x["below_window"] and x["rescue"])
        self.assertFalse(x["direction_correct"])  # Finite winning interval despite wrong asymptote.
        self.assertEqual(x["observed"]["winner"], 0)
        self.assertEqual(x["at_cap"]["winner"], 2)
        self.assertEqual(x["witness"]["winner"], 1)
        self.assertEqual(x["v26"]["gain"], 2.)
        self.assertEqual(x["v26"]["winner"], 1)
        self.assertAlmostEqual(x["v26"]["nll"],
                               float(-rt.head((h*.25+r*.5)[None]).double().log_softmax(1)[0, 1]))
        self.assertEqual(set(x["boundaries"]), {"lo", "lo_plus", "lo_minus", "hi", "hi_plus", "hi_minus"})
        self.assertEqual(len(x["sweep"]["excess"]), 65)
        self.assertEqual(x["sweep"]["excess"][0], 0.)
        self.assertEqual(x["sweep"]["wins"][16], False)
        self.assertEqual(x["sweep"]["wins"][32], True)
        self.assertEqual(x["sweep"]["wins"][64], False)
        self.assertAlmostEqual(x["sweep"]["extra"]["witness"]["excess"], x["sweep"]["excess"][32])

    def test_empty_window_and_invalid_gain(self):
        rt = Head(torch.eye(2))
        h = torch.tensor([[64., 0.]])
        r = torch.zeros_like(h)
        x, = geo.audit(rt, Blend(), h, r, [1], [0.])
        self.assertFalse(x["region"]["feasible"] or x["rescue"])
        self.assertIsNone(x["witness"])
        self.assertNotIn("sweep", x)
        with self.assertRaises(ValueError):
            geo.audit(rt, Blend(), h, r, [1], [17.])

    def test_disconnected_language_region_and_clustered_criterion(self):
        delta = np.zeros(65)
        delta[5:10] = .5
        delta[25:] = .3
        rows = [dict(cap=1., sweep=dict(nonmonotone=True, prose_cap=.5,
                                        excess=delta.tolist(), overlap_runs=[[10, 24]],
                                        wins=[i >= 4 and j > 0 for i in range(65)])) for j in range(12)]
        result = geo.summarize(rows)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["overlap_runs"], [[4, 4], [10, 24]])
        self.assertEqual(result["recall_runs"], [[4, 64]])
        self.assertEqual(result["preservation_runs"], [[0, 4], [10, 24]])
        self.assertEqual(result["points"][34]["over_prose_cap"], 12)
        self.assertEqual(result["nonmonotone_pairs"], 12)
        rows[1]["sweep"]["wins"] = [False]*65
        self.assertFalse(geo.summarize(rows)["overlap"])
        with self.assertRaises(ValueError):
            geo.summarize(rows*2)


if __name__ == "__main__":
    unittest.main()
