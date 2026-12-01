"""Tensor-only runner integration tests. Fixtures load neither the local GGUF nor adapter."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


def source(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner=source("read_runner_fixture","run.py")
fixture=source("read_fixture_module","test_channel.py")
ch=fixture.ch


class RunnerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(236)
        self.web=fixture.TinyWeb().eval().requires_grad_(False)
        self.bank=torch.randn(4,4,5)
        self.own=ch.capture(self.web,self.bank)
        self.z=ch.capture(self.web,torch.zeros_like(self.bank[:1]))
        self.anchor=ch.zero_anchor(self.z)
        rows=[dict(replicate="A",domain="familiar",lane=i%2,trial_id=i,donor_trial_id=i^1,
                   cue_id=i,context_id=i//2) for i in range(4)]
        self.c=runner.Choices(rows)
        self.donor=runner.expanded(self.own,indices=self.c.twin)
        self.zobs=runner.expanded(self.z,count=len(rows))
        g=("A","familiar")
        self.book={g:torch.arange(32)%4}
        self.readers={(g,name):(torch.zeros(5,dtype=torch.float64),
                                torch.nn.functional.normalize(torch.randn(32,5,dtype=torch.float64)),
                                1.25) for name in ("mix","projected","injected")}

    def test_exact_logits_partitions_and_broadcast(self):
        global_logits=torch.arange(120).view(1,-1).float()
        records=runner.head_records(global_logits,self.c)
        for i,r in enumerate(records):
            self.assertEqual((r["a"],r["b"]),(i-i%2,i-i%2+1))
            self.assertEqual(r["c"],31)
            self.assertEqual(r["v"],119)
            self.assertEqual(r["scores"],list(range(32)))
            self.assertAlmostEqual(r["logsumexp"],global_logits.double().logsumexp(1).item(),places=5)

    def test_target_conditioned_oracle_and_label_free_donor(self):
        zero_cache=runner.cache_zero_paths(self.web,self.z,ch,self.anchor)
        patch_vector=torch.randn(4,5)
        native,scored=runner.native_interventions(self.web,ch,self.own,self.zobs,self.donor,self.book,self.readers,
                                                   self.c,self.anchor,patch_vector,zero_cache)
        self.assertEqual(set(native),{m+"_"+s for m,s in runner.MODE_SCALE})
        self.assertEqual(set(native),set(scored))
        for k,results in native.items():
            self.assertTrue(all(set(x)==set(runner.ARMS) for x in results))
            if not k.startswith("oracle"):
                for i,row in enumerate(results):
                    self.assertEqual(row["swapped"],results[i^1]["own"])
        # Recipient 0's slot is held fixed on its donor. A reciprocal own forward selects slot 1.
        slots=runner.oracle_slot_ids(self.c,self.book)
        dv=ch.interventions(self.web,self.donor,self.anchor,slots)
        dl=ch.native_paths(self.web,self.donor["pre"],dv,[("oracle","raw")])["oracle","raw"]
        self.assertEqual(native["oracle_raw"][0]["swapped"],runner.head_records(dl,self.c)[0])
        self.assertNotEqual(native["oracle_raw"][0]["swapped"],native["oracle_raw"][1]["own"])
        for i in range(4):
            self.assertEqual(scored["patch_raw"][i]["control_norms"]["zero"],0)
            self.assertAlmostEqual(scored["patch_raw"][i]["norm"],patch_vector[i].double().norm().item())
        orig=runner.head_records(self.own["logits"],self.c)
        self.assertEqual([x["own"] for x in native["ordinary_raw"]],orig)

    def test_geometry_signed_terms_and_actual_routing(self):
        c,g=runner.decompose_controls(self.web,ch,self.own,self.zobs,self.readers,self.c)
        self.assertEqual(set(c),{"content","routing"})
        for r in g["donor"]+g["zero"]:
            for p in ("","projected_"):
                self.assertAlmostEqual(r["linear_"+p+"content_margin"]+r["linear_"+p+"routing_margin"],
                                       r["linear_"+p+"mix_margin"],places=12)
        for i,a in enumerate(runner.routing_records(self.own,3.)):
            self.assertEqual(len(a["alpha"]),4)
            self.assertEqual(len(a["selected_slots"]),2)
            self.assertAlmostEqual(sum(a["selected_weights"]),1.,places=6)
            self.assertAlmostEqual(sum(a["alpha"]),1.,places=6)
            for raw,scaled in zip(a["write_logits"],a["write_logits_scaled"],strict=True):
                self.assertAlmostEqual(raw/3.,scaled,places=6)
            self.assertEqual(a["selected_slots"],self.own["selected"][i].tolist())
        checks=runner.numeric_checks(self.own,self.donor)
        self.assertTrue(all(r["prefix_max_abs"]==0 and r["projection_cast_delta_max_abs"]==0 and
                            r["residual_delta_reconstruction_max_abs"]<1e-6 for r in checks))

    def test_genuine_delay_chunks_and_reset(self):
        banks=torch.randn(4,4,5)
        tokens=torch.arange(8).view(4,2)+10
        seen=[]
        web=SimpleNamespace(packet_state=None)
        def reset(): web.packet_state=None
        web.reset_state=reset
        def readonly(model,bank,t):
            seen.append(("frozen",t.tolist()))
            return None,bank
        def capture(model,t):
            seen.append(("updated",t.tolist()))
            return model.packet_state+t.view(-1,1,1)
        with patch.object(runner.v11,"readonly_query",readonly),patch.object(runner.v1,"capture",capture):
            frozen,updated,steps=runner.delay_banks(web,banks,tokens)
        self.assertEqual([label for label,_ in seen],["frozen","updated","frozen","updated"])
        self.assertEqual([data for _,data in seen],[tokens[:,i:i+1].tolist() for i in (0,0,1,1)])
        self.assertIsNone(web.packet_state)
        self.assertTrue(torch.equal(frozen,banks))
        torch.testing.assert_close(updated,banks+tokens.sum(1)[:,None,None])
        self.assertEqual(len(steps),2)

    def test_reference_only_recipes_and_scale_chronology(self):
        # Four codebooks each use exactly two prototype banks. Every role includes all 32 labels.
        refs=[]
        for rep,domain in runner.CUES:
            first=runner.CUES[rep,domain]
            for j in range(3):
                for k in range(32):
                    refs.append(dict(replicate=rep,domain=domain,ref_id=str(j),role="prototype" if j<2 else "calibration",
                                     cue_id=first+k,history=[k,j]))
        self.web.initial_packets=torch.zeros(4,5)
        def history(web,t):
            bank=(t[:,:1,None]+torch.arange(4)[None,:,None]+torch.arange(5)[None,None,:]+1).float()
            return {"first":torch.nn.functional.normalize(bank.sum(1),dim=1)},bank,[]
        with patch.object(runner.old,"history",history),patch.object(runner.v1,"report"):
            read,book,cal=runner.refs_and_oracle(self.web,refs,self.z,ch,"fixture")
        self.assertEqual((len(read),len(book)),(4*len(runner.STAGES),4))
        self.assertEqual(len(cal["readers"]),len(read))
        for row in cal["readers"]:
            self.assertEqual([r["role"] for r in row["references"]],["prototype","prototype","calibration"])
        for x in cal["oracle"]:
            self.assertEqual(x["reference_ids"],["0","1"])

if __name__=="__main__":
    unittest.main()
