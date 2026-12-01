"""Tiny tensor fixtures. No model assets or measurements."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
import torch.nn.functional as F

spec=importlib.util.spec_from_file_location("channel_fixture",Path(__file__).with_name("channel.py"))
ch=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)


class TinySplice(nn.Module):
    def __init__(self,d,slots):
        super().__init__()
        self.write=nn.ModuleDict({"address":nn.Linear(d,slots,bias=False),"value":nn.Linear(d,d,bias=False)})
        self.read=nn.ModuleDict({"output":nn.Linear(d,d,bias=False),"query":nn.Linear(d,d,bias=False)})
        self.temperature,self.top_k=3.,2

    def forward(self,h,p):
        a=self.write["address"](h)/self.temperature
        val,idx=a.topk(self.top_k,dim=-1)
        weight=torch.zeros_like(a).scatter(-1,idx,val.softmax(-1))
        dep=weight.unsqueeze(-1)*self.write["value"](h).unsqueeze(-2)
        b=.9*p+.1*dep/dep.norm(dim=-1,keepdim=True).clamp_min(1.)
        q=self.read["query"](h).unsqueeze(-2)
        alpha=(q@b.transpose(-2,-1)/math.sqrt(h.size(-1))).softmax(-1)
        mixed=(alpha@b).squeeze(-2)
        return h+self.read["output"](mixed),b,alpha


class TinyBase(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.embedding=nn.Embedding(120,d)
        self.model=nn.Module()
        self.model.layers=nn.ModuleList(nn.Identity() for _ in range(8))
        self.W=nn.Linear(d,120,bias=False)

    def forward(self,input_ids,use_cache=False):
        h=self.embedding(input_ids).cumsum(dim=1)
        for layer in self.model.layers: h=layer(h)
        return SimpleNamespace(logits=self.W(h))


class TinyWeb(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=TinyBase(5)
        self.splices=nn.ModuleList([TinySplice(5,4),TinySplice(5,4)])
        self.packet_state=None
        self.last_metrics={}
        self.max_batch=0

    def forward(self,input_ids):
        self.max_batch=max(self.max_batch,len(input_ids))
        h=self.base.embedding(input_ids)
        p=self.packet_state[:,None]
        for s in self.splices:
            h,p,_=s(h,p)
        self.packet_state=p[:,-1].clone()
        return self.base.W(h)


class ChannelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(231)
        self.web=TinyWeb().eval().requires_grad_(False)
        self.banks=torch.randn(4,4,5)
        self.own=ch.capture(self.web,self.banks)
        self.z=ch.capture(self.web,torch.zeros_like(self.banks[:1]))
        self.anchor=ch.zero_anchor(self.z)
        self.ids=torch.tensor([0,1,2,3])

    def test_observe_actual_write_mix_and_read(self):
        obs=self.own
        self.assertEqual(set(ch.features(obs)),set(ch.STAGES))
        self.assertTrue(torch.equal(obs["injected"]+obs["h"],obs["residual"]))
        torch.testing.assert_close(obs["alpha"],obs["read_logits"].softmax(-1))
        torch.testing.assert_close(obs["post"],.9*self.banks+.1*obs["deposit"])
        self.assertTrue((obs["mask"].sum(1)==2).all())
        torch.testing.assert_close(obs["mix"],torch.einsum("ns,nsd->nd",obs["alpha"],obs["post"]))
        fast=ch.capture_first(self.web,self.banks,self.z["h"])
        for key in obs.keys()-{"logits"}: torch.testing.assert_close(fast[key],obs[key])

    def test_symmetric_decomposition_and_reversal(self):
        twin={k:v.flip(0) for k,v in self.own.items()}
        terms,rows=ch.decompose(self.web,self.own,twin)
        reverse,_=ch.decompose(self.web,twin,self.own)
        for k in ch.TERMS: torch.testing.assert_close(terms[k],-reverse[k])
        for j,r in enumerate(rows):
            self.assertAlmostEqual(r["delta_mix_norm"]**2,r["content_norm"]**2+r["routing_norm"]**2+2*r["mix_cross_dot"],places=5)
            self.assertLess(r["projected_max_abs_error"],1e-6)
        zero_terms,_=ch.decompose(self.web,self.own,self.z)
        self.assertEqual(zero_terms["content"].shape,self.own["h"].shape)

    def test_paired_read_paths_and_common_norm(self):
        v=ch.interventions(self.web,self.own,self.anchor,self.ids)
        for mode,x in v.items():
            torch.testing.assert_close(x["matched"].norm(dim=1),torch.full((4,),self.anchor["norm"]))
            torch.testing.assert_close(x["matched_residual"],self.own["h"]+x["matched"])
        proj=self.web.splices[0].read["output"]
        torch.testing.assert_close(v["identity"]["raw"],self.own["mix"])
        torch.testing.assert_close(v["oracle"]["raw"],proj(self.own["post"][torch.arange(4),self.ids]))
        torch.testing.assert_close(v["shared"]["raw"],proj(torch.einsum("s,nsd->nd",self.z["alpha"][0],self.own["post"])))
        torch.testing.assert_close(v["uniform"]["raw"],proj(self.own["post"].mean(dim=1)))
        torch.testing.assert_close(v["no_write"]["outgoing"],self.banks)

    def test_native_ordinary_equivalence_side_state_and_chunking(self):
        v=ch.interventions(self.web,self.own,self.anchor,self.ids)
        paths=[(m,s) for m in v for s in ("raw","matched")]
        self.web.max_batch=0
        logits=ch.native_paths(self.web,self.banks,v,paths,max_lanes=3)
        self.assertLessEqual(self.web.max_batch,3)
        torch.testing.assert_close(logits["ordinary","raw"],self.own["logits"])
        # Hand-compute both parts of the no-write path to test the downstream bank.
        h=self.own["h"]+v["no_write"]["raw"]
        final,_,_=self.web.splices[1](h[:,None],self.banks[:,None])
        torch.testing.assert_close(logits["no_write","raw"],self.web.base.W(final[:,0]))
        self.assertIsNone(self.web.packet_state)
        self.assertFalse(any(m._forward_hooks for m in self.web.modules()))

    def test_labeled_prototype_oracle_is_fixed_and_ties_are_canonical(self):
        x=torch.zeros(32,4,5)
        for c in range(32): x[c,c%4,c%5]=3
        slots=ch.derive_oracle(x,x+7.)
        torch.testing.assert_close(slots,torch.arange(32)%4)
        torch.testing.assert_close(ch.derive_oracle(x*0,x*0),torch.zeros(32,dtype=torch.long))

    def test_intact_patch_zero_control_and_native_path(self):
        hist=torch.tensor([[3,6],[5,7],[4,8],[4,3]])
        patch,intact,reset=ch.intact_displacement(self.web.base,hist)
        torch.testing.assert_close(patch,self.web.base.embedding(hist).sum(1))
        self.assertEqual(intact.shape,(4,120))
        self.assertEqual(reset.shape,(1,120))
        z=ch.capture_first(self.web,torch.zeros_like(self.banks),self.z["h"])
        v=ch.interventions(self.web,z,self.anchor,self.ids,patch)
        torch.testing.assert_close(v["patch"]["raw"],patch)
        for name in ("raw","matched"):
            logits=ch.native_paths(self.web,torch.zeros_like(self.banks),v,[("patch",name)])[("patch",name)]
            h=self.z["h"]+v["patch"][name]
            h2,_,_=self.web.splices[1](h[:,None],z["post"][:,None])
            torch.testing.assert_close(logits,self.web.base.W(h2[:,0]))
        torch.testing.assert_close(ch.norm_match(torch.zeros_like(patch),self.anchor["norm"]),torch.zeros_like(patch))
        with self.assertRaisesRegex(ValueError,"zero side state"):
            ch.interventions(self.web,self.own,self.anchor,self.ids,patch)

    def test_full_native_arm_matrix_in_runner(self):
        path=Path(__file__).with_name("run.py")
        run_spec=importlib.util.spec_from_file_location("channel_smoke_read_runner",path)
        run=importlib.util.module_from_spec(run_spec)
        run_spec.loader.exec_module(run)
        rows=[dict(lane=i%2,domain="familiar",replicate="A",cue_id=i,context_id=i//2,
                   trial_id=i,donor_trial_id=i^1) for i in range(4)]
        choices=run.Choices(rows)
        pair=choices.twin
        donor=run.expanded(self.own,indices=pair)
        zeros=run.expanded(self.z,count=len(rows))
        book={("A","familiar"):torch.arange(32)%4}
        templates=F.normalize(torch.randn(32,5),dim=1).double()
        readers={(("A","familiar"),k):(torch.zeros(5).double(),templates,1.)
                 for k in ("mix","projected","injected")}
        patches=torch.randn(4,5)
        cache=run.cache_zero_paths(self.web,self.z,ch,self.anchor)
        native,features=run.native_interventions(self.web,ch,self.own,zeros,donor,book,readers,choices,
                                                 self.anchor,patches,cache)
        self.assertEqual(len(native),14)
        self.assertEqual(set(native),set(features))
        for arm in run.ARMS:
            self.assertEqual(len(native["ordinary_raw"][0][arm]["scores"]),32)
        # Compare the recipient-conditioned oracle donor with an explicit single-path call.
        alt=ch.interventions(self.web,donor,self.anchor,self.ids)
        scored=ch.native_paths(self.web,self.banks[pair],alt,[("oracle","raw")])[("oracle","raw")]
        for i,r in enumerate(native["oracle_raw"]):
            torch.testing.assert_close(torch.tensor(r["swapped"]["scores"]),scored[i,:32])
        for k in ("raw","matched"):
            null=native["patch_"+k][0]["zero"]
            torch.testing.assert_close(torch.tensor(null["scores"]),cache["patch_zero"][0,:32])
            self.assertEqual(features["no_write_"+k][0]["control_norms"]["zero"],0.)
        comps,details=run.decompose_controls(self.web,ch,self.own,zeros,readers,choices)
        self.assertEqual(set(comps),{"content","routing"})
        for item in details["donor"]:
            self.assertAlmostEqual(item["linear_mix_margin"],
                                   item["linear_content_margin"]+item["linear_routing_margin"])

    def test_hook_error_cleanup_with_nonzero_saved_bank(self):
        self.web.packet_state=self.banks.clone()
        saved=self.web.packet_state
        with self.assertRaises(RuntimeError):
            ch.capture_first(self.web,self.banks,torch.zeros(1,8))
        self.assertIs(self.web.packet_state,saved)
        self.assertFalse(any(m._forward_hooks for m in self.web.modules()))


if __name__=="__main__":
    unittest.main()
