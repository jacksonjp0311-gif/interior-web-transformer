"""CPU-only fixtures, independent of Qwen, its adapter and the sealed evaluation inputs."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
run = load_file("first_writer_test_subject", HERE/"run.py")
fixture = load_file("first_writer_v12_fixture", HERE.parent/"qualification_v1_2"/"test_writer.py")
torch = run.torch


class FirstWriteTests(unittest.TestCase):
    def test_topk_routing_and_distinct_saturated_rows(self):
        address = torch.tensor([[3.,2.,0.,-1.], [0.,-1.,2.,3.]])
        value = torch.tensor([[6.,8.], [-.6,.8]])
        observed, columns = run.first_write(address,value,1.,2)
        self.assertEqual(columns["selected_ids"].tolist(), [[0,1],[3,2]])
        self.assertEqual(columns["saturated_slots"].tolist(), [2,0])
        weights = torch.softmax(torch.tensor([3.,2.]),dim=0)
        expected = torch.stack((weights,weights))
        torch.testing.assert_close(columns["selected_weights"], expected)
        torch.testing.assert_close(observed["routed"].reshape(2,4,2).sum(dim=1), value)
        torch.testing.assert_close(observed["deposit"][0].reshape(4,2),
                                  torch.tensor([[.6,.8],[.6,.8],[0.,0.],[0.,0.]]))
        torch.testing.assert_close(observed["mask"], torch.tensor([[1.,1.,0.,0.],[0.,0.,1.,1.]]))
        torch.testing.assert_close(observed["unit_value"], observed["pooled_direction"])
        self.assertTrue((columns["direction_cosine"] > .999999).all())

    def test_zero_or_nonfinite_values_rejected(self):
        with self.assertRaisesRegex(ValueError,"Undefined value direction"):
            run.first_write(torch.zeros(1,4),torch.zeros(1,3),2.,2)
        with self.assertRaisesRegex(ValueError,"Nonfinite"):
            run.first_write(torch.tensor([[1.,float("nan"),2.,3.]]),torch.ones(1,3),2.,2)

    def test_equal_value_distinct_support_can_change_flattened_readout(self):
        obs,_ = run.first_write(torch.tensor([[3.,1.,0.,-1.],[0.,-1.,3.,1.]]),
                                torch.tensor([[2.,3.],[2.,3.]]),1.,2)
        torch.testing.assert_close(obs["pooled_direction"][0],obs["pooled_direction"][1])
        self.assertGreater((obs["deposit"][0]-obs["deposit"][1]).norm().item(),0.)

    def test_actual_first_splice_and_fifth_committed_bank(self):
        web = fixture.TinyWeb()
        tokens = torch.tensor([[0,1,0,0],[1,1,2,2]])
        with torch.inference_mode():
            obs, checks = run.observe_history(web,tokens)
        self.assertEqual(set(obs),set(run.STAGES))
        torch.testing.assert_close(obs["input"], torch.tensor([[.75,.25,0.],[0.,.5,.5]]))
        torch.testing.assert_close(obs["value"], obs["input"]*7)
        torch.testing.assert_close(obs["bank1"], .1*obs["deposit"],rtol=0,atol=0)
        torch.testing.assert_close(obs["commit"], web.packet_state.flatten(1),rtol=0,atol=0)
        self.assertGreater((obs["bank1"]-obs["commit"]).abs().max().item(),0.)
        self.assertEqual(max(r["recurrence_max_abs"] for r in checks),0.)

    def test_bad_recurrence_and_bad_commit_rejected_and_hooks_removed(self):
        class CorruptCommit(fixture.TinyWeb):
            def forward(self,tokens):
                output = super().forward(tokens)
                self.packet_state.add_(.5)
                return output

        first = fixture.TinyWeb()
        first.splices[0].corrupt = True
        for web, reason in ((first,"recurrence"),(CorruptCommit(),"identity")):
            with torch.inference_mode(), self.assertRaisesRegex(ValueError,reason):
                run.observe_history(web,torch.tensor([[0,1,2]]))
            for module in web.modules():
                self.assertFalse(module._forward_hooks)


def four_lanes():
    return [dict(replicate="B",domain=d,lane=i%2,trial_id=i,donor_trial_id=i^1,context_id=17,
                 history=[2,100,cue,1],cue_id=cue) for i,(d,cue) in enumerate(
                     (("familiar",2),("familiar",3),("unseen",16423),("unseen",16418)))]


class ReaderTests(unittest.TestCase):
    def test_separate_stages_scales_and_twin_controls(self):
        rows = four_lanes()
        choices = run.Choices(rows)
        unit = torch.eye(32,dtype=torch.float64)
        readers = {}
        for j,stage in enumerate(run.STAGES,1):
            for group in choices.groups:
                scale = j if group[1] == "familiar" else 2*j
                readers[group,stage] = torch.zeros(32,dtype=torch.float64),unit,scale
        features = {stage:unit[[2,3,7,2]] for stage in run.STAGES}
        scored = run.score_stages(features,readers,choices)
        for j,stage in enumerate(run.STAGES,1):
            self.assertAlmostEqual(scored[2][stage]["own"]["a"],1/(2*j))
            self.assertAlmostEqual(scored[0][stage]["own"]["a"],1/j)
            self.assertEqual(scored[2][stage]["own"]["c"],16423)
            self.assertEqual(scored[2][stage]["swapped"],scored[3][stage]["own"])
            self.assertEqual(scored[3][stage]["zero"],dict(a=0.,b=0.,c=16416))
            self.assertAlmostEqual(scored[2][stage]["D"],2**.5)

    def test_twin_context_crossing_rejected(self):
        rows = four_lanes()
        rows[1]["context_id"] = 99
        with self.assertRaisesRegex(ValueError,"paired control"):
            run.Choices(rows)

    def test_reference_receipts_precede_keyed_scoring(self):
        # Orthogonal class features in independent, fabricated reference contexts.
        # Every reader sees its own feature width and normalizes on the third context.
        class OnlyReset:
            def reset_state(self):
                pass

        refs = [dict(replicate=rep,domain=domain,ref_id=r,role="calibration" if r == 2 else "prototype",
                     cue_id=start+cue,history=[r,100,start+cue,1]) for (rep,domain),start in run.DOMAINS.items()
                for r in range(3) for cue in range(32)]
        web = OnlyReset()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def fake_capture(_web,tokens):
                if len(tokens) == 4:
                    self.assertTrue((folder/"calibration.json").is_file())
                ids = tokens[:,2] % 32
                x = torch.nn.functional.one_hot(ids,num_classes=32).float()
                stages = {stage:x.clone() for stage in run.STAGES}
                checks = [dict(recurrence_max_abs=0.,direction_max_abs=0.,value_norm=1.,pooled_norm=1.)
                          for _ in range(len(tokens))]
                return stages,checks

            with patch.object(run,"observe_history",side_effect=fake_capture), patch.object(run.v1,"report"):
                run.run_keyed(web,{"references":refs,"keyed":four_lanes()},"fixture",folder)
            receipt = json.loads((folder/"calibration.json").read_bytes())
            self.assertEqual(len(receipt["readers"]),44)
            self.assertEqual(len(receipt["checks"]),12)
            saved = [json.loads(line) for line in (folder/"writer_predictions.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(saved),4)
            for r in saved:
                self.assertEqual(set(r["stages"]),set(run.STAGES))
                for stage in run.STAGES:
                    self.assertEqual(r["stages"][stage]["own"]["c"],r["cue_id"])


if __name__ == "__main__":
    unittest.main()
