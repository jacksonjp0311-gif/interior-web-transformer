"""Model-free integration checks for v1.8.1 scoring and progression."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import campaign
import decide
import sequences


def context(order=(1, 0)):
    values, keys = [1, 2], [5, 6]
    forms = {}
    for name, association in (("A", values), ("C", values[::-1])):
        answers = [association[i] for i in order]
        forms[name] = {"key_order": list(order), "answers": answers,
                       "histories": [[keys[i], association[i]] for i in order]}
    for name, answer in zip(("single", "single_donor"), values):
        forms[name] = {"key_order": [0], "answers": [answer], "histories": [[keys[0], answer]]}
    return {"context_id": 0, "values": values, "form": forms, "queries": [[k] for k in keys]}


def primary(ctx):
    return {"ctx": ctx, "primary": {"true": 1, "foil": 2, "logits": torch.zeros(4)}}


def fake_scores(study, ids, true, foil, candidates):
    del study
    facts = dict(zip(ids[:-1:2], ids[1:-1:2]))
    logits = torch.zeros(4)
    logits[facts[ids[-1]]] = 3
    return decide.score_logits(logits, true, foil, candidates), None, None, None


class CorrectedScoring(unittest.TestCase):
    def test_crossed_scorer_follows_queried_person_under_both_orders(self):
        captures = [primary(context(order)) for order in ((0, 1), (1, 0))]
        study = SimpleNamespace(budget=SimpleNamespace(allow=lambda: True))
        predictions = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, patch.object(campaign, "score_forward", fake_scores):
            status = campaign.run_crossed(study, captures, [1, 2], predictions, Path(tmp))
            self.assertEqual(status, "complete")
            result = json.loads((Path(tmp) / "crossed.json").read_bytes())
        self.assertEqual(result["accuracy"]["mean"], 1)
        self.assertEqual(result["D"]["mean"], 3)
        self.assertEqual(len(predictions.getvalue().splitlines()), 8)

    def test_donor_objective_uses_real_donor_forward_in_recipient_frame(self):
        ctx = context()
        def observe(_web, tokens, bank, writing):
            self.assertTrue(writing)
            value = tokens[0, -1].item()
            return None, torch.tensor([[[float(value)]]]), {}
        def query(_web, _module, _arm, _site, ids, bank, summary):
            self.assertEqual(ids, ctx["queries"][0])
            slope = bank.flatten()[0]
            return torch.stack([slope * 0, slope, slope * 0, slope * 0])
        with patch.object(campaign.packet_obs, "observe", side_effect=observe) as obs, \
             patch.object(campaign, "query_with_bridge", side_effect=query), \
             patch.object(campaign, "language_term", return_value=torch.tensor(0.)), \
             patch.object(campaign, "decide_objective", return_value=torch.tensor(1.)) as loss:
            campaign.bridge_objective(None, None, None, "original", 0, [primary(ctx)], [], [1, 2], .25)
        self.assertEqual([x.args[1].tolist() for x in obs.call_args_list], [[[5, 1]], [[5, 2]]])
        self.assertEqual([float(x) for x in loss.call_args.args[3:5]], [1, 2])

    def test_swapped_evaluation_keeps_recipient_target(self):
        ctx = context()
        web = SimpleNamespace(initial_packets=torch.zeros((1, 1)))
        def observe(_web, tokens, bank, writing):
            if writing:
                return None, torch.tensor([tokens[0, -1].item()]), {}
            logits = torch.zeros(1, 4)
            logits[0, int(bank.item())] = 5
            return logits, None, {}
        with patch.object(campaign.packet_obs, "observe", side_effect=observe):
            for name, winner in (("own", 1), ("swapped", 2), ("zero", 0)):
                row = campaign.bridge_eval_arm(web, None, "original", 0, primary(ctx), name, [1, 2])
                self.assertEqual((row["winner"], row["true_id"], row["foil_id"]), (winner, 1, 2))
                self.assertEqual(row["unrestricted_hit"], name == "own")

    def test_packet_scorer_logs_recipient_labels_and_all_five_calls(self):
        ctx = context()
        web = torch.nn.Identity()
        def observe(model, tokens, bank, writing):
            model(tokens)
            if writing:
                return None, torch.tensor([[[tokens[0, -1].item()]]]), {}
            logits = torch.zeros(1, 4)
            logits[0, int(bank.item())] = 5
            return logits, None, {}
        web.initial_packets = torch.zeros(1, 1)
        study = campaign.Study(None, SimpleNamespace(allow=lambda: True), web)
        with tempfile.TemporaryDirectory() as tmp, patch.object(campaign.packet_obs, "observe", side_effect=observe), \
             patch.object(campaign, "transmit", return_value={}):
            campaign.run_packet(study, web, [primary(ctx)], [1, 2], {}, Path(tmp), io.StringIO())
            rows = [json.loads(x) for x in (Path(tmp) / "packet.jsonl").read_text().splitlines()]
        self.assertEqual([r["prediction"]["true_id"] for r in rows], [1, 1, 1])
        self.assertEqual([r["prediction"]["winner"] for r in rows], [1, 2, 0])
        self.assertEqual(study.volume, {"forwards": 5, "prompt_token_positions": 7,
                                        "packet_forwards": 5, "native_forwards": 0})

    def test_language_failure_cannot_pass_development_or_sealed_native(self):
        ctx = context()
        web = SimpleNamespace()
        study = SimpleNamespace(budget=SimpleNamespace(allow=lambda: True))
        def eval_arm(_web, _module, _arm, _site, _item, name, _candidates):
            return decide.score_logits(torch.tensor([0., float(name == "own"), float(name != "own")]), 1, 2, [1, 2])
        scored = decide.score_logits(torch.tensor([0., 1., 0.]), 1, 2, [1, 2])
        with patch.object(campaign, "bridge_eval_arm", side_effect=eval_arm), \
             patch.object(campaign, "score_forward", return_value=(scored, None, None, None)), \
             patch.object(campaign, "language_term", return_value=torch.tensor(.3)):
            gate, dev = campaign.score_bridge(study, web, "read", None, 0, {"lambda": .25}, [primary(ctx)],
                                              [], [1, 2], io.StringIO())
            book = {"split": "A", "candidates": [1, 2], "contexts": [ctx]}
            final = campaign.seal_panel(study, web, None, "original", 0, book, [], io.StringIO())
        self.assertEqual((gate, dev["reason"]), ("FAIL", "language"))
        self.assertEqual((final["gate"], final["reason"]), ("FAIL", "language"))

    def test_train_split_and_actual_query_ids_are_required(self):
        study = Mock()
        study.native.return_value = (torch.zeros(1, 1, 4), {})
        ctx = context()
        with self.assertRaisesRegex(RuntimeError, "training split"):
            campaign.training_examples(study, {"split": "dev", "contexts": [ctx]})
        result = campaign.training_examples(study, {"split": "train", "contexts": [ctx]})
        study.native.assert_called_once_with(sequences.intact_single(ctx))
        self.assertEqual(result[0]["primary"]["true"], 1)

    def test_optimizer_and_candidate_ranking_use_separate_examples_and_prompts(self):
        ctx = context()
        dev_examples = [primary(ctx)]
        train_book = {"split": "train", "contexts": [ctx], "candidates": [10, 11]}
        train_examples = [primary(ctx)]
        fitted = []
        validations = []
        def fit(study, web, arm, site, samples, sentences, candidates, lam):
            self.assertIs(samples, train_examples)
            self.assertEqual(candidates, [10, 11])
            fitted.append((arm, lam, [r["tokens"] for r in sentences]))
            module = None if arm == "original" else torch.nn.Linear(1, 1)
            return module, [999.0]  # Optimizer history cannot substitute for validation.
        def validate(study, web, module, arm, site, samples, sentences, candidates, lam):
            self.assertIs(samples, dev_examples)
            self.assertEqual(candidates, [1, 2])
            validations.append((arm, lam, [r["tokens"] for r in sentences]))
            return torch.tensor(float(arm != "read"))
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(campaign, "training_examples", return_value=train_examples), \
             patch.object(campaign, "fit_arm", side_effect=fit), \
             patch.object(campaign, "bridge_objective", side_effect=validate), \
             patch.object(campaign, "score_bridge", return_value=("FAIL", {})) as gate:
            dest = Path(tmp)
            campaign.run_bridge(None, None, "L7.post_mlp", dev_examples, [1, 2],
                                dest, io.StringIO(), train_book)
            result = json.loads((dest / "bridge.json").read_bytes())
        self.assertIs(gate.call_args.args[6], dev_examples)
        self.assertEqual(result["selected_arm"], "read")
        self.assertEqual(len(fitted), len(validations))
        self.assertTrue(all(row[1] == campaign.BRIDGE_LAMBDAS[0] for row in validations))
        a = {tuple(tokens) for tokens in fitted[0][2]}
        b = {tuple(tokens) for tokens in validations[0][2]}
        self.assertEqual((len(a), len(b)), (4, 4))
        self.assertTrue(a.isdisjoint(b))

    def test_two_positive_single_panels_cannot_skip_crossed_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bridge.json").write_text(json.dumps({"selected_arm": "original"}))
            args = SimpleNamespace(dest=root, panels=root, decision=root / "dev-decision.json")
            web = torch.nn.Identity()
            with patch.object(campaign, "load_runtime", return_value=(None, web)), \
                 patch.object(campaign, "load_split", side_effect=lambda _, split: {"split": split}), \
                 patch.object(campaign, "seal_panel", return_value={"gate": "PASS", "unrestricted": 1}), \
                 patch.object(campaign, "seal_delays") as delays:
                campaign.run_seal(args, {"status": "SEAL"})
            result = json.loads((root / "decision.json").read_bytes())
            self.assertEqual(result["status"], "HOLD")
            self.assertEqual(result["panels"]["crossed"], "BLOCKED")
            self.assertEqual(result["panels"]["delay"], "BLOCKED")
            delays.assert_not_called()
