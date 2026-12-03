"""Run the real measurement path end to end on invented streams."""
import io
import json
import unittest

import torch

from measure25 import disabled, trials, language, unique_roles
from secondary25 import absent, challenge, references, timing
from ordered25 import Scratch
from test_engine25 import model


def record(k, *value):
    return {"ids":[1,k,2,8,3,*value],"key":1,"relation":3,"value":list(range(5,5+len(value)))}


def fixture():
    item = {"questions":[record(4),record(5)],
            "facts":{str(a):[record(4,13,11+a),record(5,13,12-a)] for a in (0,1)}}
    groups = [dict(group=j,variants=[item]*8,values=[[13,11],[13,12]],order=[1,0],
                   absent=record(6),delay_order=list(range(32)),
                   other=dict(fact=record(9,14),question=record(9))) for j in range(4)]
    return dict(split="dev",groups=groups,competitors=[record(i+10,23) for i in range(32)],
                language=[dict(ids=[7,6,5,4]) for i in range(32)])


class Campaign(unittest.TestCase):
    def test_end_to_end_small_records(self):
        torch.set_num_threads(1)
        m = model()
        m.rt.native = lambda rows:m.rt.head(torch.stack([f.last for f in m.rt.features(rows)]))
        cache = Scratch(m.rt)
        log = io.StringIO()
        b = fixture()
        self.assertTrue(unique_roles(b,m,cache,log))
        z = disabled(m.rt,b,cache,True)
        rows,cost = trials(m,"shared",b,cache,z,log,True)
        self.assertEqual(len(rows),48)
        self.assertEqual(cost["rows"],48)
        self.assertTrue(all(r["generated"]==r["target"] for r in rows if not r["delay"]))
        self.assertEqual(language(m,"shared",b,cache,log)["carried"]["mean"],0.)
        absent(m,"shared",b,cache,log)
        self.assertTrue(timing(m,b)["cursor_reset"])
        self.assertEqual(references(m.rt,b,log,m.size)["rows"],20)
        self.assertEqual(challenge(m,b,cache,log),72)
        self.assertTrue(all(json.loads(s) for s in log.getvalue().splitlines()))
