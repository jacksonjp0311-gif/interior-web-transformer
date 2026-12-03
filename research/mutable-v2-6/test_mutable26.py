"""Model-free interface, scheduling and audit regression fixtures."""
import json
from types import SimpleNamespace
import unittest
import torch

import paths26
from ordered25 import Interface, Scratch
from mutable26 import Mutable, Stream, generate
from measure26 import measure, audit_roles, language, challenge, references, timing
from tasks26 import cases
from audit26 import check_steps, replay_stratum
from saturation26 import stress


class Toy:
    def __init__(self):
        self.head_weight = torch.eye(512, 2048)
        self.base = SimpleNamespace(output_norm=torch.ones(2048), embed=lambda idx:self.head_weight[idx])
        self.prompts = []

    def features(self, rows):
        self.prompts.extend(map(tuple, rows))
        return [SimpleNamespace(last=self.head_weight[0], anchored=self.head_weight[list(row)]) for row in rows]

    def head(self, z):
        return z @ self.head_weight.T

    def native(self, prompts):
        return self.head(torch.stack([f.last for f in self.features(prompts)]))


class Reader:
    arm, seed, key_dim, width = "B_gate", 201, 62, 2048
    value_norm = 2048**.5

    def blend(self, r, h):
        return h+r, None, None


class Selector:
    shared_bytes = 0

    def select(self, rt, ids, query):
        if not {1, 2, 3}.issubset(ids):
            return None
        value = () if query else tuple(i for i in range(ids.index(3)+1, len(ids)) if ids[i]!=6)
        return ids.index(1)+1, ids.index(2)+1, value


def fixture():
    group = dict(group=0, variant=3, K=12, R=13, J=14, T=15, absent=16, delay_order=list(range(32)),
                 A=[21, 21], B=[22, 23], C=[24], E=[25], U=[26], D=[27], X=[28], Y=[29])
    return dict(split="A", markers=dict(store=[[], []], query=[[], []], today=6, fields=[[1,2,3]]*2),
                groups=[group], competitors=[dict(K=40+i, R=150+i, A=[230+i], variant=i%8) for i in range(61)],
                language=[dict(ids=[31,32,33]) for _ in range(32)])


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.rt, self.book = Toy(), fixture()
        self.m = Mutable(self.rt, Reader(), Selector())
        self.old = Interface(self.rt, Reader(), Selector(), "shared")
        self.scratch = Scratch(self.rt)

    def test_real_prefix_and_reset(self):
        s = Stream(self.m)
        q = [1,12,2,13,3]
        self.assertEqual(s.store([2,13,1,12,3,21,21,24]), "ok")
        self.assertEqual(s.recall(q), [21,21,24])
        self.assertEqual(self.rt.prompts, [tuple(q), tuple(q+[21]), tuple(q+[21,21])])
        self.assertEqual(s.store(q+[22]), "ok")
        self.assertEqual(s.bank.n, 1)
        self.assertEqual(s.recall(q), [22])
        before = s.bank.packed.clone()
        self.assertEqual(s.store([4, 5]), "selector")
        self.assertTrue(torch.equal(s.bank.packed, before))
        self.assertEqual(s.delete(q), "ok")
        self.assertEqual(s.recall(q), [0]*4)
        s.reset()
        self.assertEqual(s.bank.n, 0)

    def test_native_mistake_fed_back(self):
        s = Stream(self.m)
        q = [1,12,2,13,3]
        s.store(q+[21,22])
        self.m.reader.blend = lambda r,h: (h*100+r, None, None)
        outputs, traces = generate(self.rt, [q], self.m, [s.bank])
        self.assertEqual(outputs, [[0,0]])
        self.assertEqual(traces[0][0]["raw"], 21)
        self.assertEqual(self.rt.prompts[-1], tuple(q+[0]))

    def test_order_is_permutation(self):
        x,y = cases(self.book, True)
        self.assertEqual(x["history"], [y["history"][i] for i in (0,2,1)])
        self.assertEqual(x["queries"], y["queries"])
        self.assertNotEqual(x["targets"][0], y["targets"][0])

    def test_separate_controls_and_replay(self):
        plans = list(cases(self.book))[:18]
        parsed = list(audit_roles(self.m, self.book, plans, self.scratch))
        rows, tx, _ = measure(self.m,self.old,self.book,plans,self.scratch,lambda _:None)
        decoded = json.loads(json.dumps(parsed))
        replay_stratum(plans,rows,decoded,{})
        self.assertEqual(len(tx), 18)
        self.assertEqual(rows[0]["active"], [22,23])
        self.assertEqual(rows[0]["symbolic"], [22,23])
        self.assertTrue(all(r["empty_verified"] for r in rows))
        refs,_ = references(self.rt,self.book,plans)
        self.assertEqual(len(refs),8)
        self.assertEqual(timing(self.m,self.book)["state_bytes"],515636)
        probes = list(language(self.m,self.old,self.book,self.scratch))
        self.assertTrue(all(x["injected"] and not x["routed"] for x in probes))
        extra = challenge(self.m,self.old,self.book,self.scratch)
        self.assertEqual(extra[1]["first"],[14])
        self.assertEqual(extra[1]["second"],[28])

    def test_full_sweep(self):
        result = stress(self.m,self.book,self.scratch)
        self.assertEqual(result["writes"][-1],["full",61,61])
        for arm, j in (("reject",-1),("fifo",0)):
            self.assertFalse(result[arm]["steps"][j][0]["active"])
            self.assertTrue(result[arm]["steps"][0 if j else -1][0]["active"])
