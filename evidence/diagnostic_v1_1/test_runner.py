"""Tiny deterministic algebra/forward-hook fixtures. No checkpoint or study data is loaded."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location("diagnostic_runner_fixture", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
torch = run.torch


class TinyBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(6)])
        self.fail = False

    def forward(self, input_ids, use_cache):
        if use_cache:
            raise AssertionError("Unexpected cache")
        h = torch.tensor([1.0, 0.0]).expand(*input_ids.shape, 2)
        for i, block in enumerate(self.layers):
            h = block(h)
            if self.fail and i == 2:
                raise RuntimeError("fixture failure")
        return SimpleNamespace(logits=h)


class ReadOnlyTests(unittest.TestCase):
    def setUp(self):
        self.base = TinyBase()
        # No writer exists on the fixture; any attempt to access one fails.
        read = {"query": torch.nn.Identity(), "output": torch.nn.Identity()}
        self.web = SimpleNamespace(base=self.base, _ends=self.base.layers,
                                   splices=[SimpleNamespace(read=read) for _ in range(5)])
        self.query = torch.tensor([[100], [100]])
        self.bank = torch.tensor([[[1., 0.5], [1., 0.5]], [[0., 0.], [0., 0.]]])

    def test_five_reads_and_exact_unchanged_bank(self):
        before = self.bank.clone()
        logits, after = run.readonly_query(self.web, self.bank, self.query)
        torch.testing.assert_close(logits, torch.tensor([[6., 2.5], [1., 0.]]), rtol=0, atol=0)
        self.assertTrue(torch.equal(after, before))
        self.assertTrue(torch.equal(self.bank, before))
        self.assertTrue(all(not block._forward_hooks for block in self.base.layers))

    def test_removes_hooks_after_exception(self):
        self.base.fail = True
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            run.readonly_query(self.web, self.bank, self.query)
        self.assertTrue(all(not block._forward_hooks for block in self.base.layers))


class ScoringTests(unittest.TestCase):
    def test_context_centering_and_heldout_scale(self):
        eye = torch.eye(32, dtype=torch.float64)
        (center, prototypes, scale), _ = run.reference_reader(eye + 2, eye + 4, eye + 3)
        torch.testing.assert_close(center, torch.full_like(center, 3 + 1/32))
        torch.testing.assert_close(prototypes.norm(dim=1), torch.ones(32, dtype=torch.float64))
        self.assertAlmostEqual(scale, 31**-0.5, places=12)
        zero = torch.zeros_like(eye)
        self.assertEqual(run.reference_reader(zero, zero, zero)[0][2], run.SCALE_FLOOR)

    def test_candidate_and_lane_order_and_raw_ridge(self):
        rows = [dict(replicate="A", domain=domain, cue_id=cue) for domain, cue in
                (("familiar", 3), ("familiar", 7), ("unseen", 768), ("unseen", 799))]
        choices = run.Choices(rows)
        scores = torch.arange(832).double().expand(4, -1)
        self.assertEqual(choices.records(scores, True), [
            {"a": 3., "b": 7., "c": 31, "v": 831}, {"a": 3., "b": 7., "c": 31, "v": 831},
            {"a": 768., "b": 799., "c": 799, "v": 831}, {"a": 768., "b": 799., "c": 799, "v": 831},
        ])
        bank = torch.zeros(4, 1, 4)
        bank[0, 0, 0] = 1
        w = torch.zeros(4, 32, dtype=torch.float64)
        w[0, 3] = 100
        ridge = (w.numpy(), torch.arange(32).double().numpy())
        table = torch.eye(32, dtype=torch.float64).repeat(26, 1)
        readers = {("A", domain): (torch.zeros(4).double(), torch.zeros(32, 4).double(), 1.)
                   for domain in ("familiar", "unseen")}
        zeros32 = choices.records(torch.zeros(4, 32), False)
        zerosv = choices.records(torch.zeros(4, 832), True)
        result = run.bank_snapshot(bank, readers, choices, ridge, table, zeros32, zerosv)
        self.assertEqual(result[0]["ridge"]["own"], {"a": 103., "b": 7., "c": 3})
        self.assertEqual(result[1]["ridge"]["swapped"], result[0]["ridge"]["own"])
        self.assertEqual(result[0]["ridge"]["zero"], {"a": 3., "b": 7., "c": 31})
        self.assertNotIn("ridge", result[2])
        self.assertNotIn("ridge", result[3])


if __name__ == "__main__":
    unittest.main()
