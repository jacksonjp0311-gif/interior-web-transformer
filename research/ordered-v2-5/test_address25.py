"""Model-free checks of the recursive solve and numerical packing."""
from types import SimpleNamespace
import unittest

import torch

from address25 import Core, FAMILIES, SLICES, stats
from reader24 import Memory, Reader, Reader22
from geometry24 import row_directions


def source(width=72, seed=201):
    inherited = Reader22(Memory(width,"ridge62","corrected",seed),"D")
    return Reader(inherited,"B_gate").eval().requires_grad_(False)


class OrderedRidge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(25034)
        self.reader = source()
        self.key, self.rel = torch.randn(2,4,self.reader.width)

    def test_persistent_bytes_and_symmetric_inverse(self):
        # A shape-only source makes this storage check independent of checkpoint data.
        core = Core(SimpleNamespace(arm="B_gate",width=2048,seed=201,key_dim=62),"shared")
        state = core.initial(3)
        self.assertEqual(state[0].numel()*4,515964)
        self.assertEqual(core.bytes_per_stream,515964)
        self.assertEqual(core.shared_bytes,2571016)
        m,p = core._unpack(state)
        self.assertFalse(m.any())
        self.assertTrue(torch.equal(p,4*torch.eye(62).expand(3,-1,-1)))
        self.assertTrue(torch.equal(core._pack(m,p),state))

    def test_closed_form_identical_row_targets_and_end_channel(self):
        n = self.reader.width
        rt = SimpleNamespace(head_weight=torch.randn(23,n),
                             base=SimpleNamespace(output_norm=torch.rand(n)+.1))
        for family in FAMILIES:
            core = Core(self.reader,family)
            state = core.initial(4)
            us,ys = [],[]
            for t in range(7):
                u = core.address(self.key,self.rel,t%4)
                z = row_directions(rt,[t,t+1,t+3,t+6])*self.reader.value_norm
                final = torch.tensor([True,False,t%4==3,t%2==1])
                state = core.write(state,u,z,final)
                us.append(u.double())
                ys.append(torch.cat([z.double(),(final.double()*2-1)[:,None]],dim=1))
            u = torch.stack(us,dim=1)
            y = torch.stack(ys,dim=1)
            inv = torch.linalg.inv(.25*torch.eye(62).double() + u.transpose(1,2) @ u)
            fit = y.transpose(1,2) @ u @ inv
            matrix,p = core._unpack(state)
            torch.testing.assert_close(fit,matrix.double(),atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(inv,p.double(),atol=2e-6,rtol=2e-5)
            self.assertTrue(torch.equal(p,p.transpose(1,2)))

    def test_read_only_empty_presence_zero_blend_and_finality(self):
        core = Core(self.reader,"shared")
        u = core.address(self.key,self.rel,0)
        empty = core.initial(4)
        r, stop, score = core.read(empty,u)
        self.assertFalse(r.any() or stop.any())
        self.assertTrue((score < 0).all())
        self.assertTrue(torch.equal(self.reader.blend(r,self.key)[0],self.key))
        final = torch.tensor([True,False,True,False])
        state = core.write(empty,u,self.rel,final)
        duplicate = state.clone()
        r, stop, score = core.read(state,u)
        self.assertTrue(torch.equal(final,stop>0))
        self.assertTrue(torch.equal(duplicate,state))
        torch.testing.assert_close(r,.8*self.rel,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(score,torch.full_like(score,.2),atol=2e-6,rtol=1e-5)

    def test_ordinal_geometry_and_relation_binding(self):
        shared = Core(self.reader,"shared")
        partitioned = Core(self.reader,"partitioned")
        self.assertTrue(torch.equal(shared.projections,partitioned.projections))
        k, rel = self.key[0:1].expand(4,-1),self.rel[0:1].expand(4,-1)
        positions = torch.arange(4)
        u = shared.address(k,rel,positions)
        v = partitioned.address(k,rel,positions)
        for j,(a,b) in enumerate(SLICES):
            row = shared.address(k[:1],rel[:1],j)
            torch.testing.assert_close(u[j:j+1],row)
            self.assertFalse(v[j,:a].any() or v[j,b:].any())
            torch.testing.assert_close(v[j,a:b],u[j,a:b]/u[j,a:b].norm())
        self.assertTrue((v @ v.T - torch.eye(4)).abs().max() < 1e-6)
        self.assertLess(float((u*shared.address(k,-rel,positions)).sum(1).max()),-.99)
        self.assertFalse(torch.equal(u,Core(source(seed=202),"shared").address(k,rel,positions)))
        self.assertEqual(stats(v)["rank"],4)
        self.assertAlmostEqual(stats(v)["effective_rank"],4.)
        z = stats(torch.stack([v[0],v[0],-v[0]]))
        self.assertEqual((z["rank"],z["collisions"],z["exact_collisions"]),(1,3,1))
        self.assertEqual(stats(v[:0])["pairs"],0)

    def test_invalid_ordinals_and_state_are_rejected(self):
        core = Core(self.reader,"shared")
        for ordinal in (-1,4,True,1.,torch.tensor([0,1])):
            with self.assertRaises(ValueError):
                core.address(self.key,self.rel,ordinal)
        u = core.address(self.key,self.rel,0)
        with self.assertRaises(ValueError):
            core.read(core.initial(4)[:,:-1],u)
        with self.assertRaises(ValueError):
            core.read(core.initial(4),u*2)
        with self.assertRaises(ValueError):
            core.write(core.initial(4),u,self.rel,torch.ones(4))
        with self.assertRaises(ValueError):
            stats(torch.zeros(2,62))


if __name__ == "__main__":
    unittest.main()
