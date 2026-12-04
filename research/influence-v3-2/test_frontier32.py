"""Offline diagnostics on small synthetic heads only."""
import json
import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

import frontier32 as f
from geometry31 import contains


class Head:
    def __init__(self, w, scale):
        self.head_weight = w
        self.base = SimpleNamespace(config=SimpleNamespace(eps=1e-6),output_norm=scale)

    def check_deadline(self):
        pass

    def head(self, h):
        z = h*torch.rsqrt(h.square().mean(dim=1,keepdim=True)+self.base.config.eps)
        return (z*self.base.output_norm) @ self.head_weight.T


class Reader:
    def blend(self, r, h):
        a = torch.full((len(h),1),.9)
        c = torch.full_like(a,.2)
        return c*h+a*r, a, c


class FrontierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_flat_and_crossing_ties(self):
        same = [.5,.5]
        self.assertFalse(f.mixture(same,same,0)["strict"]["feasible"])
        self.assertTrue(f.mixture(same,same,0)["deterministic"]["feasible"])
        self.assertFalse(f.mixture(same,same,1)["deterministic"]["feasible"])
        # A tie at zero followed by strict victory.
        for y in (0,1):
            out = f.mixture(same,np.eye(2)[y],y)
            self.assertFalse(out["strict"]["lo_closed"])
            self.assertEqual(out["deterministic"]["lo_closed"], y==0)

    def test_best_possible_and_floor(self):
        p = [.7,.2,.1]
        m = [0.,0.,1.]
        result = f.mixture(p,m,2)
        self.assertFalse(result["best_possible"]["strict"])
        self.assertFalse(result["strict"]["feasible"])
        self.assertAlmostEqual(result["at_cap"]["worst_excess"], .25)
        narrower = f.mixture([.35,.32,.33],[.6,.2,.2],2)
        self.assertFalse(narrower["strict"]["feasible"])
        self.assertTrue(narrower["best_possible"]["strict"])
        with self.assertRaises(ValueError):
            f.mixture([0.,1.],m,2)

    def test_brute_force(self):
        rng = np.random.default_rng(320814)
        for _ in range(128):
            p,m = rng.dirichlet(np.ones(13),size=2)
            y = int(rng.integers(len(p)))
            result = f.mixture(p,m,y)
            for a in np.linspace(0,f.ALPHA,33):
                q = p*(1-a)+m*a
                self.assertEqual(contains(result["deterministic"],a),int(q.argmax())==y)
                self.assertEqual(contains(result["strict"],a),q[y]>np.delete(q,y).max())
                self.assertLessEqual(np.max(np.log(p)-np.log(q)),.25+1e-12)

    def test_certificate_vs_direct(self):
        rng = np.random.default_rng(320413)
        for _ in range(80):
            a,b = rng.normal(size=(2,23))
            h,r = rng.normal(size=(2,15))
            c,d,e = (h@h/15+1e-6,h@r/15,r@r/15)
            base = a/math.sqrt(c)
            lp = base-np.logaddexp.reduce(base)
            cert = f.certificate(a,b,lp,(c,d,e),.1,4.)
            grid = np.linspace(.1,4.,257)[:,None]
            logits = (a+grid*b)/np.sqrt(c+2*d*grid+e*grid**2)
            excess = lp-logits+np.logaddexp.reduce(logits,axis=1,keepdims=True)
            self.assertLessEqual(cert["lower"],excess[:,cert["worst_id"]].min()+1e-10)
            self.assertLessEqual(cert["lower"],excess.max(axis=1).min()+1e-10)

    def test_interior_derivative_root(self):
        # With symmetric directions the limiting token binds at an endpoint.
        coeff = np.array([4.,-4.])
        lp = np.log(np.array([.5,.5]))
        cert = f.certificate(coeff,coeff,lp,(1.,0.,1.),.1,2.)
        self.assertTrue(cert["excluded"])
        self.assertAlmostEqual(cert["lower"],4.4/math.sqrt(1.01))
        reverse = f.certificate(coeff,-coeff,lp,(1.,0.,1.),0.,2.)
        self.assertFalse(reverse["excluded"])
        interior = f.certificate(np.array([1.,3.,-4.]),np.array([1.,-4.,3.]),
                                 np.full(3,-math.log(3)),(1.,0.,1.),0.,4.)
        self.assertEqual(interior["worst_id"],0)
        self.assertEqual(interior["min_at"],1.)
        self.assertAlmostEqual(interior["lower"],-math.sqrt(2))

    def test_native_head_and_portable_replay(self):
        rng = torch.Generator().manual_seed(771)
        head = Head(torch.randn(64,2048,generator=rng)*.04, torch.rand(2048,generator=rng))
        h,raw = torch.randn(2,17,2048,generator=rng)
        ids = head.head(raw).argmax(1)
        ids[0] = head.head(h[:1]).argmax()
        ids[1] = int((ids[1]+1)%64)
        rows = f.audit(head,Reader(),h,raw,ids)
        restored = json.loads(json.dumps(rows,allow_nan=False))
        summary = f.summarize(restored)
        self.assertEqual(summary["n"],len(ids))
        self.assertTrue(summary["precision_ok"])
        self.assertGreaterEqual(summary["native_pointwise_witness"],1)
        self.assertGreaterEqual(summary["native_pointwise_excluded"],1)
        restored[0]["mixture"]["strict"]["hi"] += .03
        with self.assertRaises(ValueError):
            f.summarize(restored)
