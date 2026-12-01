"""Small untrained frozen tensor fixtures. No checkpoint or sealed streams."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F


spec=importlib.util.spec_from_file_location("bridge_kernel",Path(__file__).with_name("bridge17.py"))
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)


class Splice(nn.Module):
    def __init__(self,d,s):
        super().__init__()
        self.top_k=2;self.temperature=2.
        self.write=nn.ModuleDict(dict(address=nn.Linear(d,s,bias=False),value=nn.Linear(d,d,bias=False)))
        self.read=nn.ModuleDict(dict(query=nn.Linear(d,d,bias=False),output=nn.Linear(d,d,bias=False)))
    def forward(self,h,bank):
        dep=b._original_deposit(self,h)
        stored=.9*bank+.1*dep
        mix,attention=b._original_read(self,h,stored)
        return h+self.read["output"](mix),stored,attention


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(128,8)
        self.head=nn.Linear(8,128,bias=False)
        self.model=nn.Module(); self.model.layers=nn.ModuleList(nn.Identity() for _ in range(6))
    def forward(self,input_ids,use_cache=False):
        x=self.emb(input_ids).cumsum(1)
        for layer in self.model.layers: x=layer(x)
        return SimpleNamespace(logits=self.head(x))


class Web(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Base()
        self.splices=nn.ModuleList(Splice(8,8) for _ in range(5))
        self.initial_packets=torch.zeros(8,8);self.packet_state=None;self.last_metrics={}
    def reset_state(self): self.packet_state=None
    def forward(self,ids):
        h=self.base.emb(ids).cumsum(1)
        prior=self.packet_state if self.packet_state is not None else self.initial_packets.expand(len(ids),-1,-1)
        bank=prior[:,None]
        for i,splice in enumerate(self.splices): h,bank,_=splice(self.base.model.layers[i](h),bank)
        self.packet_state=bank[:,-1].clone()
        return self.base.head(self.base.model.layers[-1](h))


def panel(name,offset):
    rows=[]
    for i in range(4):
        a,bval=offset+2*i,offset+2*i+1
        k1,k2=80+2*i,80+2*i+1
        forms={}
        for f,values in (("A",[a,bval]),("C",[bval,a]),("single",[a]),("single_donor",[bval])):
            forms[f]=dict(answers=values+[None]*(2-len(values)),
                          histories=[[k,v,98] for k,v in zip((k1,k2),values)])
        rows.append(dict(context_id=i,key_names=[name+str(k1),name+str(k2)],queries=[[k1,97],[k2,97]],form=forms))
    return dict(contexts=rows,split=name,candidates=list(range(offset,offset+32)))


class BridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(108)
        self.web=Web().eval().requires_grad_(False)
        self.cfg=b.configs()
        self.banks=torch.randn(2,8,8)*.1
        self.ids=torch.tensor([[7,3,4],[8,3,6]])

    def test_delta_exact_target_and_collateral(self):
        for rho in (0.,.6,1.):
            k=torch.tensor([[1.,0.]])
            j=torch.tensor([[rho,(1-rho*rho)**.5]])
            bank=torch.tensor([[[.2,.1],[.4,-.2]]])
            v=torch.tensor([[.8,-.4]])
            new,_,err,raw=b.delta_update(bank,k,v,beta=.6,cap=False)
            torch.testing.assert_close(v-(k[:,None]@new).squeeze(1),.4*err)
            torch.testing.assert_close((j[:,None]@(new-bank)).squeeze(1),.6*rho*err)
            self.assertTrue(torch.equal(new,raw))
        clipped,_,_,raw=b.delta_update(bank,k,20*v,beta=.8,cap=True,forget=.9)
        self.assertLessEqual(clipped.norm(dim=-1).max(),1.000001)
        self.assertGreater(raw.norm(dim=-1).max(),1)
        torch.testing.assert_close(clipped[:,1],.9*bank[:,1])
        with self.assertRaisesRegex(ValueError,"Nonunit"): b.delta_update(bank,.2*k,v)

    def test_key_geometry_and_causality(self):
        f=self.web.splices[0]
        h=torch.randn(3,6,8)
        k,v,q=b.key_features(h)
        torch.testing.assert_close(k[:,-1],h[:,:-2].mean(1))
        torch.testing.assert_close(v[:,-1],h[:,-2:].mean(1))
        h[:,5]+=8
        k2,_,_=b.key_features(h)
        torch.testing.assert_close(k2,k)
        key,dense=b.address_code(f,k)
        torch.testing.assert_close(key.norm(dim=-1),torch.ones_like(key[...,0]))
        self.assertTrue((key.ne(0).sum(-1)==2).all())
        self.assertTrue((dense>0).all())

    def test_historical_equivalence_causal_restore_and_unmodified_writer(self):
        w=self.web
        w.packet_state=self.banks
        native=w(self.ids)[:,-1].clone(); bank=w.packet_state.clone()
        w.reset_state()
        res=b.query(w,self.banks,self.ids,self.cfg["historical"])
        torch.testing.assert_close(native,res["logits"])
        torch.testing.assert_close(bank,res["bank"])
        trained=b.Config("projection_only",torch.randn(16))
        stored=b.store(w,self.banks,self.ids,trained)
        torch.testing.assert_close(stored,bank)
        rc=b.query(w,self.banks,self.ids,trained)
        other=b.query(w,self.banks.flip(0),self.ids,trained,restore=rc["injection"])
        self.assertEqual(other["logits"].shape,(2,128))
        same=b.query(w,self.banks,self.ids,trained,restore=rc["injection"])
        torch.testing.assert_close(same["logits"],rc["logits"])
        self.assertIsNone(w.packet_state)
        self.assertTrue(all(not m._forward_hooks for m in w.modules()))

    def test_primary_write_comparison_uses_same_dense_native_attention(self):
        cfg=self.cfg["delta"]
        res=b.batch_run(self.web,self.banks,self.ids,[cfg,cfg],True,trace=True)
        for row in res["trace"]:
            self.assertTrue((row["query_code"]>0).all())
            self.assertTrue((row["associative_query_code"].ne(0).sum(1)==2).all())
            torch.testing.assert_close(row["directional_beta"],torch.full((2,),.1))
            self.assertLess(float(row["contraction_defect"].max()),1.e-6)
        for n in ("writer_only","combined"):
            sim=b.query(self.web,self.banks,self.ids,self.cfg[n])
            torch.testing.assert_close(sim["logits"],res["logits"])
        for n in ("historical","novelty","plain","delta"):
            bank,trace=b.store(self.web,self.banks,self.ids,self.cfg[n],trace=True)
            self.assertEqual(len(trace),5)
            self.assertEqual(bank.shape,self.banks.shape)

    def test_paired_margin_and_zero_gates(self):
        rr=[dict(context_id=0,assignment=i,fact=0,endpoint="0/immediate",true=3-i,foil=1-i,
                 target=i,other=i^1,partition=8.,candidate_winner=i,winner=99) for i in (0,1)]
        result=b._metrics(rr)
        self.assertEqual(result["margin"],2.)
        self.assertEqual(result["candidate"],1.)
        self.assertEqual(result["swapped_candidate"],0.)
        self.assertEqual(result["full"],0.)

    def test_complete_fixed_basic_development_without_checkpoint(self):
        t,d=panel("train",0),panel("dev",32)
        lang=[dict(tokens=[71,72,74],split=2,trial_id=i) for i in range(4)]
        before={k:x.detach().clone() for k,x in self.web.named_parameters()}
        with TemporaryDirectory() as tmp:
            choice,r=b.train_select(self.web.base,self.web,t,d,lang,Path(tmp))
            self.assertEqual(r["trained_tiers"],["single"])
            self.assertEqual(r["gates"]["crossed"]["status"],"BLOCKED")
            self.assertEqual(len(r["intact_development_controls"]["crossed"]),16)
            loaded=b.load_selected(Path(tmp)/"selection.json")
            self.assertEqual(loaded.digest(),choice.digest())
            self.assertEqual(len(b.load_all(Path(tmp)/"selection.json")),7)
            self.assertEqual(len((Path(tmp)/"bridge_updates.jsonl").read_bytes().splitlines()),2)
            self.assertTrue((Path(tmp)/"bridge_geometry.jsonl").stat().st_size>0)
        self.assertTrue(all(torch.equal(before[k],x) and not x.requires_grad and x.grad is None
                            for k,x in self.web.named_parameters()))
        with self.assertRaisesRegex(ValueError,"Development-only"):b._checks(t,t,lang)

if __name__=="__main__":
    unittest.main()
