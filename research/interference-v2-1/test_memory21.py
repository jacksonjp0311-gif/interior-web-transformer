import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch

import memory21 as m


class RidgeMath(unittest.TestCase):
    def simulate(self, keys, values, weights, atol):
        batch, steps, size = keys.shape
        width = values.shape[-1]
        eye = torch.eye(size, dtype=keys.dtype).expand(batch, -1, -1)
        state = torch.cat((keys.new_zeros(batch, width, size), eye / m.RIDGE), 1)
        for k, v, beta in zip(keys.unbind(1), values.unbind(1), weights.unbind(1), strict=True):
            state = m.ridge_update(state, k, v, beta)
        # Solve the accumulated normal equations independently in double precision.
        k = keys.double()
        weighted = k * weights.double()[:, :, None]
        gram = weighted.transpose(1, 2) @ k + m.RIDGE * eye.double()
        cross = values.double().transpose(1, 2) @ weighted
        expected = torch.linalg.solve(gram, cross.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(state[:, :width].double(), expected, atol=atol, rtol=atol)
        cov = state[:, width:]
        torch.testing.assert_close(cov, cov.transpose(1, 2), atol=0, rtol=0)
        torch.testing.assert_close(cov.double(), torch.linalg.inv(gram), atol=atol, rtol=atol)
        self.assertTrue((torch.linalg.eigvalsh(cov.double()) > 0).all())
        return state[:, :width]

    def test_random_weighted_lanes_batch_identity(self):
        torch.manual_seed(319)
        keys = torch.nn.functional.normalize(torch.randn(3, 45, 7, dtype=torch.float64), dim=-1)
        values = torch.randn(3, 45, 11, dtype=keys.dtype)
        weights = torch.rand(3, 45, dtype=keys.dtype)
        last = self.simulate(keys, values, weights, 2e-12)
        for i in range(len(last)):
            solo = self.simulate(keys[i:i+1], values[i:i+1], weights[i:i+1], 2e-12)
            torch.testing.assert_close(last[i], solo[0], atol=2e-12, rtol=2e-12)

    def test_repeated_orthogonal_collision_semantics(self):
        keys = torch.tensor([[[1., 0.], [0., 1.], [1., 0.]]], dtype=torch.float64)
        values = torch.tensor([[[2.], [7.], [-2.]]], dtype=keys.dtype)
        weights = torch.tensor([[1., 2., 1.]], dtype=keys.dtype)
        matrix = self.simulate(keys, values, weights, 2e-12)
        torch.testing.assert_close(matrix[0, 0], torch.tensor([0., 14/2.25], dtype=keys.dtype))
        repeated = self.simulate(keys[:, [0, 0]], values[:, [0, 0]], weights[:, [0, 0]], 2e-12)
        self.assertAlmostEqual(float(repeated[0,0,0]), 4/2.25)

    def test_zero_weight_and_nonfinite_guards(self):
        keys = torch.eye(3, dtype=torch.float32)
        values = torch.ones(3, 4)
        state = torch.cat((torch.zeros(3, 4, 3), torch.eye(3).expand(3, -1, -1) / m.RIDGE), 1)
        next_state = m.ridge_update(state, keys, values, torch.tensor([0., 1., .5]))
        self.assertTrue(torch.equal(next_state[0], state[0]))
        self.assertTrue(torch.equal(m.ridge_update(next_state, keys, values, torch.zeros(3)), next_state))
        with self.assertRaises(ValueError):
            m.ridge_update(state, keys, values, torch.tensor([-1., 0., 1.]))
        with self.assertRaises(FloatingPointError):
            m.ridge_update(state, keys, values * float("nan"), torch.ones(3))
        bad = state.clone()
        bad[:, -3:] *= -1
        with self.assertRaises(FloatingPointError):
            m.ridge_update(bad, keys, values, torch.ones(3))

    def test_near_collinear_overcomplete_float32(self):
        torch.manual_seed(32)
        points = torch.randn(2, 1, 12)
        keys = torch.nn.functional.normalize(points + 1e-5 * torch.randn(2, 320, 12), dim=-1)
        values = torch.randn(2, 320, 8)
        weights = torch.rand(2, 320)
        self.simulate(keys, values, weights, 3e-4)


class SelectiveMath(unittest.TestCase):
    def test_orthogonal_preservation_local_cap_and_conflict(self):
        matrix = torch.zeros(1, 2, 2, dtype=torch.float64)
        k1, k2 = torch.eye(2, dtype=matrix.dtype)
        one = torch.ones(1, dtype=matrix.dtype)
        first, _ = m.selective_update(matrix, k1[None], torch.tensor([[3., 4.]]), one, 6.)
        step, local = m.selective_update(first, k2[None], torch.tensor([[12., 0.]]), one, 6.)
        self.assertTrue(torch.equal(step @ k1, first @ k1))
        self.assertLess(float(local), 1.)
        self.assertAlmostEqual(float(step.norm()), 6.)
        unchanged, _ = m.selective_update(step, k2[None], torch.tensor([[33., 22.]]), 0*one, 6.)
        self.assertTrue(torch.equal(step, unchanged))
        replaced, _ = m.selective_update(step, k1[None], torch.tensor([[-1., 0.]]), one, 6.)
        self.assertTrue(torch.equal(replaced @ k2, step @ k2))
        torch.testing.assert_close(replaced @ k1, torch.tensor([[-1., 0.]], dtype=matrix.dtype))

    def test_saturated_backward_has_finite_gradient(self):
        matrix = torch.tensor([[[5., 0.], [0., 0.]]], requires_grad=True)
        key = torch.tensor([[0., 1.]])
        out, _ = m.selective_update(matrix, key, torch.ones(1, 2), torch.ones(1), 5.)
        self.assertTrue(torch.equal(matrix, out))
        out.sum().backward()
        self.assertTrue(torch.isfinite(matrix.grad).all())


class MemoryControls(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.args = [torch.randn(3, 32) for _ in range(3)]
        self.source = m.memory20.Memory(32, "additive-gated", seed=201, rank=8)

    def test_original_exact_init_and_fitted_source(self):
        for seed in (201, 202):
            source = m.memory20.Memory(32, "additive-gated", seed=seed, rank=8)
            for fitted in (False, True):
                if fitted:
                    with torch.no_grad():
                        for p in source.parameters():
                            p.add_(0.001 * torch.randn_like(p))
                model = m.Memory.from_v20(source, "additive64", "original")
                prev = source.initial(3)
                state = model.initial(3)
                for _ in range(14):
                    prev = source.write(prev, *self.args)
                    state, info = model.write_traced(state, *self.args)
                    self.assertTrue(torch.equal(state, prev))
                self.assertLess(float(info["alpha"].max()), 1)
                self.assertTrue(torch.equal(source.query(prev, *self.args[:2]), model.query(state, *self.args[:2])))
                for k in source.state_dict():
                    self.assertNotEqual(model.state_dict()[k].data_ptr(), source.state_dict()[k].data_ptr())

    def test_address_truncation_and_measured_bytes(self):
        sizes = {"additive64":524288, "additive62":507904, "selective62":507904, "ridge62":523280}
        source = m.memory20.Memory(2048, "additive-gated", seed=202)
        for writer, nbytes in sizes.items():
            model = m.Memory.from_v20(source, writer, "original")
            state = model.initial(1)
            self.assertEqual(model.bytes_per_stream, nbytes)
            self.assertEqual(state.numel()*state.element_size(), nbytes)
            self.assertTrue(torch.equal(model.base_key, source.base_key[:, :model.key_dim]))
            self.assertTrue(torch.equal(model.wq.up.weight, source.wq.up.weight[:model.key_dim]))
            if writer=="ridge62":
                self.assertTrue(torch.equal(state[0, 2048:], 4 * torch.eye(62)))

    def test_readout_initial_parity_zero_and_bounds(self):
        for writer in m.WRITERS:
            a = m.Memory.from_v20(self.source, writer, "original")
            c = m.Memory.from_v20(self.source, writer, "corrected")
            zero = a.initial(3)
            state, info = a.write_traced(zero, *self.args)
            self.assertEqual(set(info), {"alpha","beta","local_scale","key"})
            corrected_state = c.write(c.initial(3), *self.args)
            self.assertTrue(torch.equal(corrected_state, state))
            base = a.query(state, *self.args[:2])
            self.assertTrue(torch.equal(c.query(state, *self.args[:2]), base))
            if not writer.startswith("additive"):
                self.assertTrue(torch.equal(info["alpha"], torch.ones(3)))
            with torch.no_grad():
                c.lexical_gain.fill_(0.9)
                c.background_gain.fill_(0.8)
                c.correction.up.weight.normal_()
            output = c.query(corrected_state, *self.args[:2])
            native = self.args[1]
            self.assertTrue(((output-base).norm(dim=1) <= 2*native.norm(dim=1)+1e-5).all())
            self.assertTrue(((output-native).norm(dim=1) <= 4*native.norm(dim=1)+1e-5).all())
            self.assertTrue(torch.equal(c.query(zero, *self.args[:2]), native))
            self.assertTrue(torch.equal(c.query(torch.zeros_like(zero), *self.args[:2]), native))
            output.sum().backward()
            for p in c.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_prior_deposit_coefficient_with_cap_activity(self):
        model = m.Memory.from_v20(self.source, "additive64", "original")
        state = model.initial(3)
        old = state.clone()
        aggregate = old.clone()
        coeff = torch.ones(3)
        for i in range(18):
            new, receipt = model.write_traced(state, *self.args)
            alpha = receipt["alpha"]
            if i == 0:
                old = new.detach().clone()
            else:
                coeff = coeff * alpha
                deposit = new - state * alpha[:, None, None]
                aggregate = alpha[:, None, None] * aggregate + deposit
            state = new
        self.assertLess(float(coeff.max()), 1.)
        torch.testing.assert_close(state, coeff[:, None, None]*old+aggregate, atol=5e-6, rtol=3e-6)

    def test_stream_has_only_current_inputs_and_checkpoint_roundtrip(self):
        width = self.source.width
        class Fake:
            def lexical(self, chunks):
                return [(torch.ones(width)*row[0], torch.ones(width)*row[-1]) for row in chunks]

            def features(self, chunks):
                return [SimpleNamespace(anchored=torch.ones(len(row), width), last=torch.arange(width).float())
                        for row in chunks]

            def head(self, h):
                return torch.cat((h, h+1), dim=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.pt"
            model = m.Memory.from_v20(self.source, "ridge62", "corrected")
            model.save(path)
            with self.assertRaises(FileExistsError):
                model.save(path)
            stream = m.StreamMemory(Fake(), m.Memory.load(path))
            reset = stream.recall([1, 2, 3])
            stream.store([1, 5])
            before = stream.state.clone()
            logits = stream.recall([1, 2, 3])
            self.assertEqual(tuple(logits.shape), (2*width,))
            self.assertFalse(torch.equal(logits, reset))
            self.assertTrue(torch.equal(before, stream.state))
            self.assertFalse(hasattr(stream, "__dict__"))
            stream.reset()
            self.assertTrue(torch.equal(reset, stream.recall([1, 2, 3])))


if __name__ == "__main__":
    unittest.main()
