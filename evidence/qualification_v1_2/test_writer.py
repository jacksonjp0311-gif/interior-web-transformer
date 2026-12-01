"""Prescore writer and transfer fixtures. Entirely synthetic small CPU tensors."""

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("qualification_writer_fixture", Path(__file__).with_name("writer.py"))
writer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writer)
torch = writer.torch


class TinySplice(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.top_k, self.temperature = 2, 2.
        self.write = torch.nn.ModuleDict({"address": torch.nn.Linear(3, 4, bias=False),
                                          "value": torch.nn.Linear(3, 3, bias=False)})
        self.corrupt = False
        with torch.no_grad():
            self.write["address"].weight.copy_(torch.tensor([[1., 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]]))
            self.write["value"].weight.copy_(7 * torch.eye(3))

    def forward(self, hidden, prior):
        means = hidden.cumsum(1) / torch.arange(1, hidden.shape[1] + 1)[None, :, None]
        raw = self.write["address"](means) / self.temperature
        top, selected = raw.topk(2, dim=-1)
        mass = torch.zeros_like(raw).scatter(-1, selected, top.softmax(-1))
        deposit = mass.unsqueeze(-1) * self.write["value"](means).unsqueeze(-2)
        deposit = deposit / deposit.norm(dim=-1, keepdim=True).clamp_min(1)
        state = 0.9 * prior + 0.1 * deposit
        if self.corrupt:
            state = state + 0.01
        return hidden + state.mean(dim=-2), state, None


class TinyWeb(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.splices = torch.nn.ModuleList([TinySplice() for _ in range(5)])
        self.reset_state()

    def reset_state(self):
        self.packet_state = None

    def forward(self, tokens):
        hidden = torch.nn.functional.one_hot(tokens, num_classes=3).float()
        state = torch.zeros(len(tokens), 1, 4, 3)
        for splice in self.splices:
            hidden, state, _ = splice(hidden, state)
        self.packet_state = state[:, -1].clone()
        return hidden


class WriterTests(unittest.TestCase):
    def test_actual_final_prefix_and_recurrence_at_every_site(self):
        web = TinyWeb()
        tokens = torch.tensor([[0, 1, 0, 0], [1, 1, 2, 2]])
        with torch.inference_mode():
            observed, error = writer.observe_history(web, tokens)
        self.assertEqual(error, 0)
        self.assertEqual(len(observed), 15)
        expected_input = torch.tensor([[0.75, 0.25, 0.], [0., 0.5, 0.5]])
        torch.testing.assert_close(observed[1, "input"], expected_input)
        prior = torch.zeros(2, 12)
        for site in range(1, 6):
            deposit = observed[site, "deposit"]
            norms = deposit.reshape(2, 4, 3).norm(dim=-1)
            self.assertTrue(((norms > 0).sum(dim=1) <= 2).all())
            self.assertTrue((norms <= 1.000001).all())
            torch.testing.assert_close(observed[site, "bank"], 0.9 * prior + 0.1 * deposit, rtol=0, atol=0)
            prior = observed[site, "bank"]
        self.assertTrue(torch.equal(prior, web.packet_state.flatten(1)))

    def test_corrupted_recurrence_rejected_and_hooks_removed(self):
        web = TinyWeb()
        web.splices[2].corrupt = True
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "recurrence"):
            writer.observe_history(web, torch.tensor([[0, 1, 2, 1]]))
        for splice in web.splices:
            for module in (splice, *splice.write.values()):
                self.assertFalse(module._forward_hooks)


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(replicate="B", domain=domain, lane=i % 2, trial_id=i, donor_trial_id=i ^ 1,
                          cue_id=cue) for i, (domain, cue) in enumerate(
                              (("familiar", 9), ("familiar", 3), ("unseen", 4133), ("unseen", 4159)))]
        self.choices = writer.Choices(self.rows)
        self.rng = torch.Generator().manual_seed(31)

    def test_restricted_transfer_matches_full_frozen_v1_projection(self):
        bank = torch.randn(4, 2, 3, generator=self.rng)
        ridge = (torch.randn(6, 32, generator=self.rng).double().numpy(),
                 torch.randn(32, generator=self.rng).double().numpy())
        full = torch.nn.functional.normalize(torch.randn(4160, 5, generator=self.rng).double(), dim=1)
        tables = {i: full[i:i+32] for i in (0, 4096, 4128)}
        small = writer.transfer_records(bank, self.choices, ridge, tables)
        old = writer.v1.embed_scores(torch.cat((bank, torch.zeros_like(bank[:1]))), ridge, full)
        own = self.choices.records(old[:-1], True)
        zero = self.choices.records(old[-1:].expand(4, -1), True)
        for i, row in enumerate(small):
            for arm, equivalent in (("own", own[i]), ("swapped", own[i ^ 1]), ("zero", zero[i])):
                self.assertNotIn("v", row[arm])
                self.assertEqual(row[arm]["c"], equivalent["c"])
                self.assertAlmostEqual(row[arm]["a"], equivalent["a"], places=12)
                self.assertAlmostEqual(row[arm]["b"], equivalent["b"], places=12)
        expected_old = bank.flatten(1).double() @ torch.from_numpy(ridge[0]) + torch.from_numpy(ridge[1])
        torch.testing.assert_close(writer.old_ridge_scores(bank, ridge), expected_old)

    def test_separate_calibration_scales_and_twin_orientation(self):
        # Distinct groups read their own fixed reference centers and scales.
        readers = {}
        unit = torch.eye(32, dtype=torch.float64)
        for group, scale in [(("B", "familiar"), 2.), (("B", "unseen"), 4.)]:
            readers[group, (5, "bank")] = torch.zeros(32).double(), unit, scale
        data = unit[torch.tensor([9, 3, 5, 31])]
        scores, zeros = writer.calibrated_scores(data, (5, "bank"), readers, self.choices)
        records = writer.paired_records(scores, zeros, self.choices)
        self.assertEqual(records[0]["own"], {"a": .5, "b": 0., "c": 9})
        self.assertEqual(records[2]["own"], {"a": .25, "b": 0., "c": 4133})
        self.assertEqual(records[2]["swapped"], {"a": 0., "b": .25, "c": 4159})
        self.assertEqual(records[3]["zero"], {"a": 0., "b": 0., "c": 4128})


if __name__ == "__main__":
    unittest.main()
