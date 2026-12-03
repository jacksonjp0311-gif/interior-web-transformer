"""Synthetic output heads only. No local model or study panel required."""
import copy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from geometry24 import Geometry, row_directions, simplex
from verify_geometry24 import replay, verify_record


class Fixture:
    def __init__(self, rows, scale=None):
        self.head_weight = torch.as_tensor(rows,dtype=torch.float32)
        h = self.head_weight.shape[1]
        gamma = torch.ones(h) if scale is None else torch.tensor(scale,dtype=torch.float32)
        self.base = SimpleNamespace(config=SimpleNamespace(eps=1e-6), output_norm=gamma)

    def head(self, v):
        norm = torch.sqrt(v.square().mean(1,keepdim=True) + self.base.config.eps)
        return (v / norm * self.base.output_norm) @ self.head_weight.T


class TestGeometry(unittest.TestCase):
    def test_axis_optimum_and_nonconstant_rms_weights(self):
        rt = Fixture([[1,0],[0,0],[1,-4]], [2,.5])
        geometry = Geometry(rt)
        B,C,rows = geometry.encode([0])
        self.assertTrue(torch.equal(B,row_directions(rt,[0])))
        self.assertEqual(rows[0]["B"]["native_margin"],0.)
        self.assertFalse(rows[0]["B"]["certified"])
        self.assertTrue(rows[0]["C"]["converged"])
        self.assertAlmostEqual(rows[0]["C"]["gamma"], np.sqrt(.5), places=6)
        self.assertTrue(torch.allclose(C,torch.full_like(C,np.sqrt(.5))))
        verify_record(rows[0])
        expected = (rt.head_weight[2]*rt.base.output_norm)
        self.assertTrue(torch.allclose(row_directions(rt,[2])[0],expected/expected.norm()))

    def test_duplicate_rows_across_blocks_and_zero_target(self):
        rows = torch.zeros(4097,3)
        rows[0,0] = rows[-1,0] = 1
        g = Geometry(Fixture(rows))
        _,_,out = g.encode([4096,0])
        for r in out:
            verify_record(r)
            self.assertEqual(r["C"]["status"], "duplicate_row")
            self.assertEqual(r["C"]["gamma"],0.)
            self.assertEqual(r["C"]["duplicate_rows"],1)
            self.assertFalse(r["B"]["certified"])
        self.assertEqual(out[0]["B"]["rank"],2)
        self.assertEqual(out[1]["B"]["rank"],1)
        zero = Geometry(Fixture([[0,0],[0,0]]))
        b,c,r = zero.encode([1])
        self.assertTrue(torch.equal(b,c) and torch.equal(c,torch.zeros_like(c)))
        verify_record(r[0])
        b,c,r = Geometry(Fixture([[0,0],[-1,0]])).encode([0])
        self.assertEqual(float(b.norm()),0.)
        self.assertTrue(r[0]["C"]["certified"])
        self.assertEqual(c[0,0],1.)

    def test_redundant_constraints_unresolved_search_and_numerical_failure(self):
        g = Geometry(Fixture([[0,0],[-1,0],[1,0],[1,0]]))
        _,_,rows = g.encode([0])
        self.assertEqual(rows[0]["C"]["status"],"unresolved")
        verify_record(rows[0])
        weights,_,solved = simplex(np.ones((3,3)),[.2,.3,.5])
        self.assertTrue(solved)
        self.assertAlmostEqual(float(weights.sum()),1.)
        g = Geometry(Fixture([[1,0],[0,0],[1,-1]]))
        for context in (patch("geometry24.MAX_ROUNDS",0),
                        patch("geometry24._dual",side_effect=np.linalg.LinAlgError())):
            with context:
                b,c,r = g.encode([0])
            self.assertTrue(torch.equal(b,c))
            self.assertEqual(r[0]["C"]["status"],"unresolved")
            verify_record(r[0])

    def test_direct_exhaustive_bounds_and_certified_perturbations(self):
        generator = torch.Generator().manual_seed(240089)
        W = torch.randn(200,36,generator=generator)*.05
        rt = Fixture(W,[1+i/50 for i in range(36)])
        g = Geometry(rt)
        indices = list(range(4))
        B,C,rows = g.encode(indices)
        A = W.double() * rt.base.output_norm.double()
        for rec in rows:
            verify_record(rec)
            y = rec["token"]
            delta = (A[y]-A)[torch.arange(len(A)) != y]
            for name,v in (("B",B[y].double()),("C",C[y].double())):
                cert = rec[name]
                raw = (delta @ v / delta.norm(dim=1)).min().item()
                self.assertAlmostEqual(raw,cert["min_normalized"],places=12)
                self.assertLessEqual(cert["gamma"],raw)
                self.assertLessEqual(raw,rec["C"]["upper"]+1e-10)
                worst = int(torch.argmin(delta @ v / delta.norm(dim=1)))
                e = -cert["gamma"]*.99 * delta[worst]/delta[worst].norm()
                self.assertTrue((delta @ (v+e) > 0).all())
                self.assertLessEqual(float(v.norm()),1.)
            self.assertGreaterEqual(rec["C"]["gamma"]+1e-9,rec["B"]["gamma"])
        diag = g.diagnose(indices,3*B)
        for a,b in zip(diag,rows):
            self.assertAlmostEqual(a["gamma"],b["B"]["gamma"],places=6)
        self.assertEqual(g.resources()["observed_values"],4)
        self.assertEqual(g.resources()["shared_bytes"],8*200*37)

    def test_replay_receipts_and_corruption(self):
        g = Geometry(Fixture([[1.,0.],[0.,0.],[1.,-1.]]))
        _,_,r = g.encode([0])
        row = dict(r[0],split="fixture",chunk=[9,0],index=0)
        with TemporaryDirectory() as d:
            path = Path(d)/"geometry.jsonl.gz"
            with gzip.open(path,"wt",encoding="utf8") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            self.assertEqual(replay(Path(d))["observations"],1)
        for update in [lambda r:r.update(token=2),lambda r:r["C"].update(rank=5),
                       lambda r:r["C"].update(active_gram=[1.,.2,1.]),
                       lambda r:r["B"].update(certified=True),lambda r:r["C"].update(gamma=.3),
                       lambda r:r["C"]["blocks"][0].__setitem__(0,.9)]:
            bad = copy.deepcopy(row)
            update(bad)
            with self.assertRaises(ValueError):
                verify_record(bad)

    def test_invalid_inputs_and_frozen_direction_cache(self):
        rt = Fixture([[1.,0.],[0.,0.],[1.,-1.]])
        orig = rt.head_weight.clone()
        g = Geometry(rt)
        for tokens in ([],[-1],[3],[1.],[True],[[1]]):
            with self.assertRaises(ValueError):
                g.encode(tokens)
        g.encode([1,0,1])
        self.assertTrue(torch.equal(rt.head_weight,orig))
        self.assertEqual(set(k for k,v in vars(g).items() if torch.is_tensor(v)),{"rows","norm2"})


if __name__ == "__main__":
    unittest.main()
