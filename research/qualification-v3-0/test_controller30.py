"""End-to-end software fixtures without checkpoint files or registered panel inputs."""
import json
import unittest
from types import SimpleNamespace
import torch
import paths30
from ordered25 import Interface, Scratch
from test_interface30 import Reader, Selector, MARKERS
from test_audit26 import book
from panels26 import record
from plan30 import cases
from interface30 import Memory
from controller30 import Controller, calibration, objective, component_logits, read_rows, rank
from native30 import recall
from measure30 import matched, language, rejections
from independent30 import check_active, language_summary


class Native:
    def __init__(self):
        self.head_weight = torch.eye(900,2048)
        self.base = SimpleNamespace(config=SimpleNamespace(eps=1e-6),
                                    embed=lambda ids:self.head_weight[ids])
        self.base.output_norm = torch.ones(2048)

    def head(self,h):
        return (h*(h.square().mean(1,keepdim=True)+1e-6).rsqrt()) @ self.head_weight.T

    def features(self,rows):
        return [SimpleNamespace(last=self.head_weight[0 if 3 in r or 6 in r else 1],
                                anchored=self.head_weight[list(r)]) for r in rows]


class Legacy(Reader):
    def blend(self,r,h):
        return h+r,None,None


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data=book("A")
        cls.data["markers"]=dict(MARKERS,nl={})
        cls.data["language"]=[dict(ids=[41,42,43,44]) for _ in range(32)]
        for g in cls.data["groups"]:
            g.update(ambiguous=[43,42,41],irrelevant=[45,46,47],
                     invalid=[1,g["K"],2,g["R"],7,3]+[50]*5)
        cls.rt=Native()
        cls.reader=Legacy()
        cls.root=Memory(cls.rt,cls.reader,cls.data["markers"])

    def test_analytic_logits_and_grad(self):
        h=torch.randn(7,2048)
        r=torch.randn_like(h)
        at,err=component_logits(self.rt,h,r)
        a=torch.rand(7,requires_grad=True)
        y=at(a)
        self.assertLess(err,.005)
        self.assertTrue(torch.allclose(y,self.rt.head(h+a[:,None]*r),atol=1e-5))
        y.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_labels_never_calibrate_from_holdout(self):
        with self.assertRaises(ValueError):
            calibration(self.rt,self.reader,self.data,Scratch(self.rt))
        fixture=dict(self.data,split="train")
        dev=calibration(self.rt,self.reader,fixture,Scratch(self.rt))
        net=Controller()
        n=len(dev["labels"])
        net.calibrate(dev["h"][:n],dev["h"][n:])
        objective(net,dev)[0].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(sum(p.numel() for p in net.parameters()),8)

    def test_empty_abstention_and_bounded_gain(self):
        net=Controller()
        self.assertIsNone(recall(self.root,net,[1,23,2,29,3]))
        h=torch.ones(2,2048)*1e5
        z,g,a,on=read_rows(net,h,torch.ones_like(h),torch.tensor([True,False]),
                           torch.ones(2),0)
        self.assertTrue((a<=16).all())
        self.assertTrue(torch.equal(z[1],h[1]))
        self.assertEqual(float(g[1].detach()),0)

    def test_stress_applies_actual_donor_strength(self):
        plans=[x for x in cases(self.data) if x["task"]=="reverse"]
        prior=Interface(self.rt,self.reader,Selector(),"shared")
        scratch=Scratch(self.rt)
        net=Controller()
        rows,_,donors,_=matched(self.rt,self.root,net,prior,self.data,plans,scratch,lambda _:None)
        for r in rows:
            check_active(r)
        lang=list(language(self.rt,self.root,net,self.data,donors,scratch))
        result=language_summary(self.data,lang,{k:r for k,(_,r) in donors.items()})
        self.assertEqual(result["changed_residuals"],32)
        self.assertEqual(result["routed"],0)
        self.assertEqual(len(rejections(self.rt,self.root,net,self.data,donors,scratch)),72)
        json.dumps(rows+lang,allow_nan=False)

    def test_development_qualification_precedes_kl(self):
        base=dict(hit=9,n=10,false_positive=0,forced_kl=3.,loss=3.)
        self.assertLess(rank(dict(dev=base,step=8)),rank(dict(dev=dict(base,hit=8,loss=.2),step=0)))
