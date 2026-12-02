"""Model-free checks on the registered manifests, targets, bootstrap and residual hooks."""
import json
import sys
import types
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from teacher19 import Engine, group_summary, make_cases

HERE=Path(__file__).resolve().parent


class TeacherTests(unittest.TestCase):
    def test_targets_follow_names_in_every_split(self):
        past_words=set()
        for name,count in (("train",16),("dev",12),("A",24),("B",24)):
            book=json.loads((HERE/"panels"/(name+".json")).read_bytes())
            self.assertEqual(len(book["groups"]),count)
            words=set()
            for g in book["groups"]:
                words.update(g["candidate_words"])
                for assignment in (0,1):
                    for j, key in enumerate(g["keys"]):
                        hist=g["prompts"][str(assignment)]["crossed"].splitlines()[1:]
                        statement,=[s for s in hist if key in s]
                        self.assertIn(" "+g["words"][assignment^j]+".",statement)
                        self.assertNotIn(g["values"][assignment^j],g["questions"][j])
                for d in (2,8,32):
                    self.assertEqual(len(g["competing"][str(d)]),len(g["unrelated"][d-1]))
            self.assertTrue(past_words.isdisjoint(words))
            past_words.update(words)
            cases=list(make_cases(book))
            self.assertEqual(len(cases),6*count)
            for c in cases:
                c.update(winner=c["y"] if c["task"]=="single" else c["foil"],winner32=c["y"],margin=0.)
            m=group_summary(cases,book)
            self.assertEqual(m["status"],"HOLD")
            self.assertTrue(m["tasks"]["single"]["pass"])
            self.assertEqual(m["tasks"]["crossed"]["hits"],0)

    def test_last_token_and_patch_use_native_module(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.model=nn.Module()
                self.model.layers=nn.ModuleList(nn.Identity() for _ in range(40))
                self.config=types.SimpleNamespace(eps=1e-6)
                self.output_norm=1.
            def forward(self,ids):
                h=torch.nn.functional.one_hot(ids,3).float()
                for layer in self.model.layers:h=layer(h)
                return types.SimpleNamespace(logits=h)
        from time import monotonic
        engine=Engine(Toy(),None,monotonic()+30)
        with patch.dict(sys.modules,{"qwen_gguf":types.SimpleNamespace(rms=lambda z,*args:z)}):
            ids=torch.tensor([[2,1,0],[1,2,0]])
            base,state=engine.call(ids,capture=True)
            self.assertEqual(tuple(state[34].shape),(2,3,3))
            new=state[34][:,[0]]
            z,_=engine.call(ids,{"L34.post_mlp":{"positions":[2],"values":new}})
            self.assertTrue(torch.equal(z,new[:,0]))
            self.assertTrue(torch.equal(base,state["z"]))
            self.assertEqual(engine.count["native_token_positions"],12)
