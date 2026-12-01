"""Synthetic algebra and protocol fixtures. No checkpoint, private cache or qualification data."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

import qualify
import retention as rt


previous = Path(__file__).resolve().parents[1] / "read_v1_5" / "test_channel.py"
spec = importlib.util.spec_from_file_location("synthetic_read_channel",previous)
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)


class TinyWeb(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = toy.TinyBase(5)
        self.splices = nn.ModuleList(toy.TinySplice(5,4) for _ in range(5))
        self.register_buffer("initial_packets", torch.randn(4,5)*.01)
        self.packet_state = None
        self.last_metrics = {}

    def forward(self, tokens):
        banks = self.packet_state.unsqueeze(1)
        handles = []
        def boundary(splice):
            def hook(module, args, hidden):
                nonlocal banks
                residual, banks, _ = splice(hidden, banks)
                return residual
            return hook
        try:
            for layer,splice in zip(self.base.model.layers[:5],self.splices,strict=True):
                handles.append(layer.register_forward_hook(boundary(splice)))
            logits = self.base(tokens).logits
            self.packet_state = banks[:,-1].clone()
            return logits
        finally:
            for h in handles:
                h.remove()


def make_rows():
    result = []
    for rep,n in (("A",0),("B",4)):
        for i in range(2):
            keys = [89,90]
            cues = [n+i,32+n+i]
            result.append(dict(replicate=rep,context_id=0,trial_id=i,lane=i,donor_trial_id=i^1,
                               histories=[[80,keys[j],cues[j]] for j in (0,1)],queries=[[x] for x in keys],
                               cues=cues,candidates=[list(reversed(range(32))),list(range(32,64))],
                               unrelated=[[85,86,87] if j in rt.DELAYS else [86] for j in range(1,33)],
                               competing={str(j):[84,88,91] for j in rt.DELAYS if j}))
    return result


class TestRetention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(16)
        torch.set_num_threads(1)
        self.web = TinyWeb().eval().requires_grad_(False)

    def test_beta_and_empty_slot(self):
        p = torch.tensor([[[1.,0.],[0.,0.],[1.,0.],[1.,0.],[0.,1.]]])
        d = torch.tensor([[[1.,0.],[1.,0.],[0.,0.],[-1.,0.],[.5,.5]]])
        b = rt.blending(p,d,"gated")[0,:,0]
        torch.testing.assert_close(b[:4],torch.tensor([0.,.1,0.,.1]))
        self.assertTrue(0<b[-1]<.1)
        self.assertTrue(torch.equal(rt.advance(p,d,"frozen")[0],p))
        for _ in range(160):
            p,_ = rt.advance(p,d,"gated")
        self.assertLessEqual(float(p.norm(dim=-1).max()),1+1e-6)

    def test_differential_recurrence_and_donor_sign(self):
        p,d = torch.rand(6,4,5)*.25,torch.rand(6,4,5)*.25
        for rule in rt.RULES:
            q,beta = rt.advance(p,d,rule)
            parts = rt.split_terms(p,d,beta)
            torch.testing.assert_close(sum(parts), q[::2]-q[1::2])
            swap = torch.arange(len(p)) ^ 1
            reversed_terms = rt.split_terms(p[swap], d[swap], beta[swap])
            for a,b in zip(parts,reversed_terms,strict=True):
                torch.testing.assert_close(a,-b)

    def test_conditional_contraction_and_fork(self):
        p = torch.randn(2,3,4)*.1
        d = torch.randn(1,3,4).clamp(-.2,.2).repeat(2,1,1)
        trace = rt.TwinTrace(p)
        before = trace.fork()
        actual = trace.push(p,[d]*10,"ordinary")
        self.assertEqual(before.count,0)
        torch.testing.assert_close(actual[0]-actual[1],.9**10*(p[0]-p[1]))
        obs = trace.records(actual)[0]
        self.assertEqual(obs["differential_gate_norm"],0)
        self.assertEqual(obs["differential_deposit_norm"],0)
        self.assertAlmostEqual(obs["survival_mean"],.9**10,places=6)
        self.assertLess(obs["closure_max_abs"],rt.ATOL)

    def test_crossed_fact_interference(self):
        a, b = torch.randn(2,3,4)*.1
        x,y,z,w = torch.randn(4,3,4)*.1
        bank = torch.stack([a+x,b+y,a+y,b+x])
        obs = rt.factorial(bank)[0]
        self.assertAlmostEqual(obs["first_main_norm"],float((a-b).norm()),places=6)
        self.assertAlmostEqual(obs["second_main_norm"],float((x-y).norm()),places=6)
        self.assertLess(obs["interaction_norm"],1e-6)
        self.assertLess(rt.factorial(torch.stack([a,b,a,b]))[0]["second_main_norm"],1e-7)

    def test_mixed_closed_loop_matches_separate_and_restores(self):
        ids = torch.tensor([[4,5,7],[6,7,8]])
        p = torch.randn(2,4,5)*.1
        old_metrics = self.web.last_metrics
        ordinary, _ = rt.capture_chunk(self.web,ids,p,"ordinary")
        gated,_ = rt.capture_chunk(self.web,ids,p,"gated")
        packed,d = rt.capture_chunk(self.web,ids.repeat(2,1),p.repeat(2,1,1),torch.tensor([False]*2+[True]*2))
        torch.testing.assert_close(packed,torch.cat([ordinary,gated]))
        self.assertFalse(torch.allclose(ordinary,gated))
        self.assertIsNone(self.web.packet_state)
        self.assertIs(self.web.last_metrics,old_metrics)
        self.assertEqual(len(d),5)
        self.assertTrue(all(not m._forward_hooks for m in self.web.modules()))

    def test_distinct_selected_interface_is_scored(self):
        class Candidate:
            def project(self, mix, original):
                return original + 2.0
        rows = make_rows()
        banks = torch.randn(4,4,5)*.05
        # A changed residual should reach a genuinely different frozen native head output.
        ids = torch.tensor([r["queries"][0] for r in rows])
        results = qualify.native_outputs(self.web,Candidate(),banks,ids)
        self.assertFalse(torch.allclose(results["original"],results["selected"]))
        self.assertIsNone(self.web.packet_state)

    def test_full_closed_loop_and_language_receipts(self):
        rows = make_rows()
        lang = [dict(trial_id=9,replicate="A",tokens=[4,6,7,8,11,9,10,14],split=4)]
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            dev = rt.run_development(self.web.base,self.web,rows,dest)
            self.assertEqual(dev["rows"],2*4*7)
            result = qualify.run(self.web.base,self.web,None,rows,lang,dest)
            self.assertEqual(result["native_rows"],4*2*2*4*7)
            raw = [json.loads(line) for line in (dest/"qualification_predictions.jsonl").read_bytes().splitlines()]
            by = {(r["replicate"],r["trial_id"],r["fact"],r["delay"],r["condition"],r["write"],r["read"]):r for r in raw}
            for key,r in by.items():
                rep,i,f,d,c,w,name = key
                own = r["arms"]["own"]
                self.assertEqual(own["scores"],by[(rep,i^1,f,d,c,w,name)]["arms"]["swapped"]["scores"])
                self.assertEqual(r["arms"],by[(rep,i,f,d,c,w,"original")]["arms"])
                if w=="frozen_after_both":
                    self.assertEqual(own,by[(rep,i,f,0,"immediate","ordinary",name)]["arms"]["own"])
            self.assertEqual(result["language_rows"],3)
            langraw = [json.loads(x) for x in (dest/"language_predictions.jsonl").read_bytes().splitlines()]
            self.assertEqual(langraw[1]["arms"]["untouched"],langraw[2]["arms"]["untouched"])
            self.assertEqual(result["geometry_rows"],2*4*7)

    def test_within_twin_candidate_mismatch_is_rejected(self):
        rows = make_rows()
        rows[1]["candidates"][0].reverse()
        with self.assertRaises(ValueError):
            rt.validate_pairs(rows)


if __name__ == "__main__":
    unittest.main()
