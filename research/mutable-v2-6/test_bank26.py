"""CPU fixtures for the packed mechanism, independent of all model assets and panels."""
from itertools import permutations
import unittest

import torch

from bank26 import Bank, BYTES, CAPACITY, fingerprint, solve


def primal(u, v, q):
    # Independently solve the 62-dimensional normal equation, even at N=61.
    u, v, q = u.double(), v.double(), q.double()
    p_q = torch.linalg.solve(.25 * torch.eye(62, dtype=torch.float64) + u.T @ u, q)
    return v.T @ (u @ p_q), float(1. - q @ p_q)


def values(n):
    v = torch.randn(n, 2049)
    v[:, -1] = -1.
    v[-1, -1] = 1.
    return v


def unit(x):
    return torch.nn.functional.normalize(x, dim=-1)


class ActiveSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(260801)
        self.b = Bank()
        self.u = unit(torch.randn(65, 62))

    def unchanged(self, expected, method, *args, **kw):
        before = self.b.packed.clone()
        identity = self.b.packed
        self.assertEqual(method(*args, **kw), expected)
        self.assertIs(self.b.packed, identity)
        self.assertTrue(torch.equal(before, self.b.packed))

    def test_packing_and_fingerprint(self):
        b = self.b
        self.assertEqual(BYTES, 515636)
        self.assertEqual(b.packed.untyped_storage().nbytes(), BYTES)
        self.assertEqual(b.__slots__, ("packed",))
        self.assertEqual(b.geometry()["facts"], 0)
        a, r = torch.randn(2, 2048)
        tag = fingerprint(a, r)
        self.assertEqual(tag, fingerprint(a.clone().double(), r))
        self.assertNotEqual(tag, fingerprint(r, a))
        self.assertNotEqual(tag, fingerprint(a, -r))
        self.assertEqual(b.write(tag, self.u[:4], values(4)), "ok")
        for component in (b.U, b.V, b.tags, b.ordinals):
            self.assertEqual(component.untyped_storage().data_ptr(), b.packed.data_ptr())
        self.assertEqual(b.ordinals.tolist(), [0, 1, 2, 3])
        self.assertEqual(b.tags.tolist(), [tag] * 4)
        self.assertTrue(torch.equal(b.clone().packed, b.packed))
        self.assertNotEqual(b.clone().packed.data_ptr(), b.packed.data_ptr())

    def test_dual_is_primal_for_every_active_column_and_unseen_query(self):
        b = self.b
        for n in (0, 1, 4, 16, 32, 61):
            while b.n < n:
                i = b.n
                self.assertEqual(b.write(i, self.u[i:i+1], values(1)), "ok")
            snapshot = b.packed.clone()
            for i in range(n+1):
                q = self.u[i]
                ref, confidence = primal(b.U, b.V, q)
                y, c = solve(b.U, b.V, q)
                torch.testing.assert_close(y, ref, rtol=1e-11, atol=1e-11)
                self.assertAlmostEqual(confidence, c, places=11)
                raw, end, conf, member = b.read(i, q, 0)
                torch.testing.assert_close(raw, ref[:-1].float(), atol=1e-6, rtol=1e-6)
                self.assertAlmostEqual(end, float(ref[-1]), places=11)
                self.assertAlmostEqual(conf, confidence, places=11)
                self.assertEqual(member, i < n)
            self.assertTrue(torch.equal(b.packed, snapshot))
            self.assertLessEqual(b.geometry()["condition"], 245.001)
        self.assertEqual(b.geometry()["rank"], 61)

    def test_frozen_recursive_v25_core_agrees_on_unrevised_columns(self):
        from types import SimpleNamespace
        import paths26
        from address25 import Core

        core = Core(SimpleNamespace(arm="B_gate", width=2048, seed=201, key_dim=62), "shared")
        state = core.initial(1)
        b = self.b
        for n in (1, 2, 4, 3, 1, 4, 2):
            u, v = self.u[b.n:b.n+n], values(n)
            self.assertEqual(b.write(b.n, u, v), "ok")
            for j in range(n):
                state = core.write(state, u[j:j+1], v[j:j+1, :-1], j+1 == n)
        for q in self.u[:b.n+1]:
            raw, stop, conf = core.read(state, q[None])
            y, c = solve(b.U, b.V, q)
            torch.testing.assert_close(raw[0], y[:-1].float(), rtol=2e-5, atol=3e-6)
            self.assertAlmostEqual(float(stop[0]), float(y[-1]), places=5)
            self.assertAlmostEqual(float(conf[0]), c, places=5)

    def test_conflicting_permutations_and_replacement(self):
        a, b, c = values(1), values(1), values(1)
        q = self.u[0]
        u, v = self.u[[0, 0, 1]], torch.cat((a, b, c))
        expected, conf = primal(u, v, q)
        for perm in permutations(range(3)):
            y, score = primal(u[list(perm)], v[list(perm)], q)
            torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(conf, score, places=12)
        outputs = []
        for first, last in ((a, b), (b, a)):
            bank = Bank()
            self.assertEqual(bank.write(0, q[None], first), "ok")
            self.assertEqual(bank.write(1, self.u[1:2], c), "ok")
            self.assertEqual(bank.write(0, q[None], last), "ok")
            self.assertTrue(torch.equal(bank.V, torch.cat((last, c))))
            self.assertTrue(torch.equal(bank.U, self.u[:2]))
            self.assertEqual(bank.n, 2)
            raw, _, _, member = bank.read(0, q, 0)
            self.assertTrue(member)
            outputs.append(raw)
            old = bank.packed.clone()
            self.assertEqual(bank.write(0, q[None], last), "ok")
            self.assertTrue(torch.equal(bank.packed, old))
        self.assertFalse(torch.allclose(*outputs))

    def test_shrink_grow_and_delete_remove_stale_bytes(self):
        b = self.b
        keep = values(2)
        self.assertEqual(b.write(-1, self.u[:4], values(4)), "ok")
        self.assertEqual(b.write(5, self.u[4:6], keep), "ok")
        for n in (1, 3, 2, 4, 1):
            self.assertEqual(b.write(-1, self.u[:n], values(n)), "ok")
            self.assertEqual((b.facts, b.n), (2, n+2))
            self.assertEqual(b.tags.tolist(), [-1]*n + [5]*2)
            self.assertTrue(torch.equal(b.V[n:], keep))
            for p in range(4):
                self.assertEqual(b.read(-1, self.u[p], p)[3], p < n)
        self.assertEqual(b.delete(-1, self.u[0]), "ok")
        control = Bank()
        self.assertEqual(control.write(5, self.u[4:6], keep), "ok")
        self.assertTrue(torch.equal(b.packed, control.packed))
        self.unchanged("missing", b.delete, -1, self.u[0])
        self.assertEqual(b.delete(5, self.u[4]), "ok")
        self.assertFalse(bool(b.packed.any()))

    def test_coverage_is_not_membership_or_value_selection(self):
        b = self.b
        x, v = self.u[0], values(1)
        self.assertEqual(b.write(3, x[None], v), "ok")
        for tag, q, p in ((4, x, 0), (3, x, 1), (3, unit(x + .01*self.u[1]), 0)):
            raw, end, score, member = b.read(tag, q, p)
            self.assertGreater(score, 0.)
            self.assertFalse(member)
            self.assertGreater(end, 0.)
            self.assertTrue(raw.any())
        raw, end, score, member = b.read(3, x, 0)
        self.assertTrue(member)
        self.assertAlmostEqual(score, .2, places=6)
        self.assertAlmostEqual(end, .8, places=6)
        torch.testing.assert_close(raw, .8*v[0, :-1])
        self.assertFalse(b.read(3, x*0., 0)[3])

    def test_failed_transactions_preserve_every_byte(self):
        b = self.b
        x = self.u[:2]
        self.assertEqual(b.write(0, x, values(2)), "ok")
        bad = values(2)
        bad[1, 20] = torch.nan
        for tag, u, v in ((0, x, bad), (0, x, values(1)), (True, x, values(2)),
                          (1 << 63, x, values(2)), (0, x.double(), values(2)),
                          (0, x*0., values(2)), (0, x, -values(2)),
                          (0, self.u[:5], values(5)), (3, x[:0], bad[:0])):
            self.unchanged("invalid", b.write, tag, u, v)
        near = unit(x[0] + 1e-4*self.u[4])
        for tag, u in ((7, x), (7, -x), (7, near[None]), (0, x.flip(0)),
                       (0, unit(x+.05*self.u[2:4])), (7, self.u[[5, 5]])):
            self.unchanged("ambiguous", b.write, tag, u, values(len(u)))
        self.unchanged("ambiguous", b.delete, 0, self.u[4])
        self.unchanged("ambiguous", b.delete, 7, x[0])
        self.unchanged("invalid", b.delete, 0, x)
        b.ordinals[1] = 0
        self.unchanged("corrupt", b.write, 0, x, values(2))
        self.unchanged("corrupt", b.delete, 0, x[0])
        self.assertFalse(b.read(0, x[0], 0)[3])

    def test_full_rejects_and_separate_fifo_evicts_whole_oldest_fact(self):
        b = self.b
        self.assertEqual(b.write(0, self.u[:3], values(3)), "ok")
        for i in range(3, CAPACITY):
            self.assertEqual(b.write(i, self.u[i:i+1], values(1)), "ok")
        self.assertEqual((b.n, b.facts), (61, 59))
        self.assertEqual(b.write(0, self.u[:3], values(3)), "ok")
        self.unchanged("full", b.write, 61, self.u[61:63], values(2))
        self.unchanged("full", b.write, 3, self.u[[3, 61]], values(2))
        self.unchanged("ambiguous", b.write, 61, self.u[:1], values(1), evict=True)
        self.assertEqual(b.write(61, self.u[61:63], values(2), evict=True), "ok")
        self.assertEqual((b.n, b.facts), (60, 59))
        self.assertEqual(b.tags.tolist(), list(range(3, 61)) + [61, 61])
        self.assertFalse(b.read(0, self.u[0], 0)[3])
        self.assertTrue(b.read(61, self.u[62], 1)[3])

    def test_correlated_full_bank_condition_and_reproducibility(self):
        x = torch.eye(62)
        u = unit(x[:1] + .01*x[1:])
        v = values(61)
        v[:, -1] = 1.
        banks = [Bank(), Bank()]
        for b in banks:
            for i in range(61):
                self.assertEqual(b.write(i, u[i:i+1], v[i:i+1]), "ok")
        self.assertTrue(torch.equal(banks[0].packed, banks[1].packed))
        geometry = banks[0].geometry()
        self.assertGreater(geometry["condition"], 244.)
        self.assertLessEqual(geometry["condition"], 245.001)
        self.assertEqual(geometry["collisions"], 1830)
        self.assertEqual(geometry["exact_collisions"], 0)
        y, c = solve(u, v, u[1])
        ref, conf = primal(u, v, u[1])
        torch.testing.assert_close(y, ref, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(c, conf, places=10)


if __name__ == "__main__":
    unittest.main()
