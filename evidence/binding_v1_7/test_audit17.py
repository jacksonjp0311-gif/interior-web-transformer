"""Synthetic tensors and labels only. These tests never load a checkpoint or a real study split."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import audit17 as audit
import verify17 as verify


class Splice(nn.Module):
    def __init__(self,width,slots):
        super().__init__()
        self.top_k,self.temperature=2,2.
        self.write=nn.ModuleDict({n:nn.Linear(width,d,bias=False) for n,d in (("address",slots),("value",width))})
        self.read=nn.ModuleDict({n:nn.Linear(width,width,bias=False) for n in ("query","output")})

    def forward(self,h,p):
        t=torch.arange(1,h.shape[1]+1)[None,:,None]
        x=h.cumsum(1)/t
        a=self.write["address"](x)/self.temperature
        top,ix=a.topk(self.top_k,dim=-1)
        mass=torch.zeros_like(a).scatter(-1,ix,top.softmax(-1))
        v=self.write["value"](x)
        dep=mass.unsqueeze(-1)*v.unsqueeze(-2)
        bank=.9*p+.1*dep/dep.norm(dim=-1,keepdim=True).clamp_min(1.)
        q=self.read["query"](h).unsqueeze(-2)
        prob=(q @ bank.transpose(-1,-2)/h.shape[-1]**.5).softmax(-1)
        mix=(prob @ bank).squeeze(-2)
        return h+self.read["output"](mix),bank,prob


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(420,10)
        self.head=nn.Linear(10,420,bias=False)
        self.model=nn.Module()
        self.model.layers=nn.ModuleList([nn.Identity()])
    def get_input_embeddings(self):
        return self.embed


class Web(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Base()
        self.splices=nn.ModuleList(Splice(10,8) for _ in range(5))
        self.register_buffer("initial_packets",torch.randn(8,10)*1e-4)
        self.packet_state=None
        self.last_metrics={}
    def forward(self,ids):
        p=self.packet_state[:,None].expand(-1,len(ids[0]),-1,-1)
        h=self.base.embed(ids).cumsum(1)
        for s in self.splices:h,p,_=s(h,p)
        self.packet_state=p[:,-1].clone()
        return self.base.head(self.base.model.layers[-1](h))


def panel(name,start):
    cids=list(range(start,start+32));contexts=[]
    for i in range(4):
        a,b,c,d=cids[i*4:i*4+4]
        keys=(205+i*2,206+i*2)
        order=([0,1] if i%2==0 else [1,0])
        forms={}
        for form,v in (("A",[a,b]),("C",[b,a]),("change1",[c,b]),("change2",[a,d]),("reverse",[a,b])):
            o=order[::-1] if form=="reverse" else order
            forms[form]=dict(answers=v,key_order=o,histories=[[305,keys[j],v[j],303] for j in o])
        contexts.append(dict(context_id=i,queries=[[302,keys[j],304] for j in (0,1)],values=[a,b,c,d],form=forms))
    return dict(split=name,candidates=cids,contexts=contexts)


class AuditTests(unittest.TestCase):
    def test_crossed_outer_product_and_delta_invariants(self):
        gen=torch.Generator().manual_seed(3)
        values=F.normalize(torch.randn(5,7,generator=gen,dtype=torch.double),dim=1)
        for rho in (0.,.6,1.):
            keys=torch.tensor([[1.,0.],[rho,(1-rho*rho)**.5]],dtype=torch.double)
            A,_=audit.outer_control(keys,keys,values,[0,1],[0,1])
            C,_=audit.outer_control(keys,keys,values,[1,0],[1,0])
            torch.testing.assert_close(A-C,torch.outer(keys[0]-keys[1],values[0]-values[1]))
            torch.testing.assert_close((A-C).T@keys[0],(1-rho)*(values[0]-values[1]))
            old=torch.randn(2,7,dtype=torch.double,generator=gen)
            e=values[1]-old.T@keys[0]
            for beta in (0.,.3,1.):
                new=audit.delta_update(old,keys[0],values[1],beta)
                torch.testing.assert_close(values[1]-new.T@keys[0],(1-beta)*e)
                torch.testing.assert_close((new-old).T@keys[1],beta*rho*e)

    def test_D_cancels_main_effects_even_when_accuracy_changes(self):
        rng=np.random.default_rng(91)
        bs=rng.normal(size=(4,2,1,32))
        qs=rng.normal(size=(4,1,2,32))
        ys=np.array([[0,1,2,3],[4,5,6,7],[8,9,10,11],[12,13,14,15]])
        h=verify.crosses(bs+qs,ys)
        np.testing.assert_allclose(h["D"],0,atol=1e-14)
        x=np.zeros((4,2,2,32))
        for i,(a,b,_,_) in enumerate(ys):
            x[i,0,0,a]=x[i,1,0,b]=x[i,0,1,b]=x[i,1,1,a]=2.
        np.testing.assert_allclose(verify.crosses(x+bs+qs,ys)["D"],2)
        self.assertEqual(verify.packed(h["D"])["ci95"][0]<1e-14,True)
        self.assertEqual(len(verify.FOUR_DRAWS),256)

    def test_reference_generalization_and_coherence(self):
        q=torch.eye(3,dtype=torch.double)
        p=audit.Probe(torch.eye(3),q,torch.eye(3))
        out=p.scores(torch.eye(3),q,torch.cat((q,-q),0))
        self.assertEqual(out.shape,(3,6))
        self.assertEqual(out.argmax(1).tolist(),[0,1,2])
        u=audit.key_stats(torch.tensor([[1.,0.],[0.,1.]]))
        self.assertAlmostEqual(u["effective_rank"],2)
        self.assertEqual(audit.key_stats(torch.ones(2,2))["effective_rank"],1.)

    def test_five_splice_crossed_archive_fixture(self):
        torch.manual_seed(81)
        web=Web().eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as dest,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(dest)
            r=audit.run(web.base,web,panel("train",0),[panel("A",40),panel("B",80)],folder)
            self.assertIs(web.packet_state,None)
            self.assertEqual(r["replicated_diagnostic"]["orthogonal"],True)
            self.assertEqual(r["replicated_diagnostic"]["bag"],False)
            for g in r["replicates"].values():
                self.assertAlmostEqual(g["query_only"]["own"]["D"]["mean"],0.)
                self.assertAlmostEqual(g["order_only"]["own"]["D"]["mean"],0.)
            audit_receipt=verify.verify(folder)
            self.assertEqual(audit_receipt["raw_rows"],80)
            self.assertEqual(audit_receipt["five_site_geometry_records"],300)
            self.assertEqual(audit_receipt["analytic_arm_score_vectors"],1088)
            text=(folder/"audit_predictions.jsonl").read_text().splitlines()
            import json
            bad=json.loads(text[0]);bad["scores"]["orthogonal"]["own"][0]+=1.
            (folder/"audit_predictions.jsonl").write_text("\n".join([json.dumps(bad),*text[1:]])+"\n")
            with self.assertRaises(ValueError):verify.verify(folder)


if __name__=="__main__":unittest.main()
