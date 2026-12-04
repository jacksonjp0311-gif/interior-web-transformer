"""Small non-Qwen regression fixtures for the matched runner."""
import json
import unittest
import torch
import paths31
import test_controller30 as fixture
from reader31 import generate, mix, Reader
from measure31 import matched, language, rejections
from ordered25 import Interface, Scratch
from mutable26 import Mutable, generate as original
from bank26 import Bank
from interface30 import Memory, locate
from plan30 import cases
from native30 import generate as original30
from controller30 import Controller


class Legacy(Reader):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.gate = torch.tensor([-1.2, 1.])
        self.width, self.arm, self.key_dim = 2048,"B_gate",62
        self.seed, self.value_norm = 201,2048**.5


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Tests.setUpClass()
        cls.rt,cls.data = fixture.Tests.rt,fixture.Tests.data
        cls.reader = Legacy()
        cls.root = Memory(cls.rt,cls.reader,cls.data["markers"])

    def test_original_lookup_and_termination(self):
        markers = self.data["markers"]
        class SameGrammar:
            def select(self, rt, ids, query):
                return locate(ids,markers,query)
        old = Mutable(self.rt,self.reader,SameGrammar())
        net = Controller()
        for c in list(cases(self.data))[:9]:
            m,b = self.root.empty(),Bank()
            for x in c["history"]:
                d = bool(x.get("delete"))
                self.assertEqual(old.update(b,x["ids"],d),(m.delete if d else m.store)(x["ids"]))
            qs=[q["ids"] for q in c["queries"]]
            ms=[m]*len(qs)
            ours,steps = generate(self.rt,self.reader,ms,qs)
            expected,trace = original(self.rt,qs,old,[b]*len(qs))
            self.assertEqual(ours,expected)
            for new,prev in zip(steps,trace,strict=True):
                for x,y in zip(new,prev,strict=True):
                    # Missing v2.6 addresses can still yield an unused ridge vector.
                    # The v3.0 wrapper suppresses that vector before either reader.
                    keys = y.keys() if y["member"] else ("winner","runner","lead","member","active")
                    for key in keys:
                        self.assertEqual(x[key],y[key])
            self.assertEqual(generate(self.rt,net,ms,qs),original30(self.rt,net,ms,qs))

    def test_matched_donor_and_reset(self):
        plans=[x for x in cases(self.data) if x["task"]=="reverse"]
        prior=Interface(self.rt,self.reader,fixture.Selector(),"shared")
        scratch=Scratch(self.rt)
        for net in (self.reader,Controller()):
            rows,_,donors,_=matched(self.rt,self.root,net,prior,self.data,plans,scratch,lambda _:None)
            self.assertTrue(all(x["reset"]==x["zero"] and x["reset_verified"] for x in rows))
            lang=list(language(self.rt,self.root,net,self.data,donors,scratch))
            for x in lang:
                s=donors[x["donor_group"],x["donor_a"]][1]["active_steps"][0]
                self.assertEqual(x["force_gain"],s["alpha"])
                self.assertEqual(x["force_background"],s.get("background",1.))
                self.assertTrue(x["injected"] and not x["routed"])
            stress=rejections(self.rt,self.root,net,self.data,donors,scratch)
            self.assertEqual(len(stress),72)
            json.dumps(rows+lang+stress,allow_nan=False)
