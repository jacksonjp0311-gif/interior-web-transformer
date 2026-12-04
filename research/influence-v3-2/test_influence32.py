"""Software-only exercising both native policies, actual donor capture and scoring."""
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import paths32
from test_readers31 import Legacy
import test_controller30 as fixture
from ordered25 import Scratch, Interface
from interface30 import Memory
from controller30 import Controller
from development32 import evaluate
from verify32 import check_force, check_shared, select, check_delta
from influence32 import Influence, metric, POLICIES
from measure32 import run
from plan30 import cases
from termination32 import ordered_summary


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Tests.setUpClass()
        cls.rt=fixture.Tests.rt
        cls.rt.check_deadline=lambda:None
        cls.reader=Legacy()
        cls.data=fixture.Tests.data
        cls.root=Memory(cls.rt,cls.reader,cls.data["markers"])
        cls.policies={key:Influence(key,torch.eye(2048)) for key in POLICIES}

    def test_bounded_geometry(self):
        gen=torch.Generator().manual_seed(3201)
        rt=SimpleNamespace(head_weight=torch.randn(113,25,generator=gen),
            base=SimpleNamespace(output_norm=torch.ones(25),config=SimpleNamespace(eps=1.e-6)),
            check_deadline=lambda:None)
        rt.head=lambda x:(x*(x.square().mean(1,keepdim=True)+rt.base.config.eps).rsqrt())@rt.head_weight.T
        factor=metric(rt)
        h,r=torch.randn(2,40,25,generator=gen)
        on=torch.arange(len(h))>0
        for name in POLICIES:
            d,t=Influence(name,factor).apply(rt,h,r,on)
            self.assertTrue((d.norm(dim=1)<=.300001*h.norm(dim=1)).all())
            self.assertTrue((t[1:]>0).all() and torch.equal(h[0]+d[0],h[0]))
            if name=="span":
                excess=rt.head(h).log_softmax(1)-rt.head(h+d).log_softmax(1)
                self.assertLess(float(excess.max()),.25)

    def test_development_and_transplant(self):
        book=dict(self.data,split="dev",language=self.data["language"][:16])
        rec=evaluate(self.rt,self.root,Controller(),book,self.policies)
        dev={201:rec,202:dict(rec,seed=202)}
        with patch("verify32.read",return_value=book):
            report=select(json.loads(json.dumps(dev,allow_nan=False),object_hook=lambda x:
                          {int(k) if k in ("201","202") else k:v for k,v in x.items()}))
            self.assertIn(report["selected"],POLICIES)
        source=rec["records"]["contrast"]["rows"][0]["active_steps"][0]
        lang=rec["records"]["contrast"]["language"][0]
        check_force(lang,source)
        with self.assertRaises(ValueError):
            check_force(dict(lang,force_sha256="0"*64),source)
        with self.assertRaises(ValueError):
            evaluate(self.rt,self.root,Controller(),self.data,self.policies)

    def test_actual_matched_and_ordered(self):
        plans=[c for c in cases(self.data) if c["task"]=="reverse"]
        earlier=Interface(self.rt,self.reader,fixture.Selector(),"shared")
        scratch=Scratch(self.rt)
        def call(net,ref=None):
            return run(self.rt,self.root,net,self.data,plans,scratch,earlier,lambda _:None,ref)
        base=call(self.reader)
        new=call(self.policies["contrast"],base[:2])
        for idx in (0,3,4):
            for a,b in zip(base[idx],new[idx],strict=True):
                check_shared(a,b)
                self.assertEqual(a["query"],b["query"])
        for x in ordered_summary(self.data,new[4]).values():
            self.assertEqual(x["n"],x["signed_at_target"])
        json.dumps(new,allow_nan=False)
