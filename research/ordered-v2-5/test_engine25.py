"""Synthetic end-to-end fixtures for actual packed state, native winners and cursor logic."""
from types import SimpleNamespace
import unittest

import torch

from measure25 import disabled, locate, strip_addresses, verify_zero, write_batch
from ordered25 import CAP, Interface, Scratch, Stream, generate


class Toy:
    """Unit basis head. The ordinary query predicts token 0 at each step."""
    def __init__(self):
        self.head_weight = torch.eye(48)
        self.base = SimpleNamespace(output_norm=torch.ones(48),embed=lambda idx:self.head_weight[idx])
        self.prompts = []

    def features(self, rows):
        self.prompts.extend(map(tuple,rows))
        return [SimpleNamespace(last=self.head_weight[0],anchored=self.head_weight[list(row)]) for row in rows]

    def head(self, z):
        return z @ self.head_weight.T


class Reader:
    arm, seed, key_dim, width = "B_gate", 201, 62, 48
    value_norm = 48**.5

    def blend(self,r,h):
        return h + r, None, None


class MarkerFixture:
    """Stand-in for the trained selector. Only the provided chunk is visible."""
    def select(self,rt,ids,query):
        if not {1,2,3}.issubset(ids):
            return None
        value = tuple(range(ids.index(3)+1,len(ids))) if not query else ()
        return ids.index(1)+1, ids.index(2)+1, value


def model(family="shared",mode="learned"):
    return Interface(Toy(), Reader(), MarkerFixture(), family, mode=mode)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_order_stop_repetition_and_no_cursor_leak(self):
        for family in ("shared","partitioned"):
            m = model(family)
            stream = Stream(m)
            q = [1,4,2,8,3]
            answer = [13,13,11,12]
            stream.store([2,8,1,4,3]+answer)
            stream.store([1,5,2,8,3,13,10])
            snapshot = stream.bank.clone()
            self.assertEqual(stream.recall(q),answer)
            self.assertEqual(m.rt.prompts,[tuple(q+answer[:j]) for j in range(CAP)])
            self.assertEqual(stream.recall([2,8,1,5,3]),[13,10])
            self.assertEqual(stream.recall([27,26,25]),[0]*CAP)
            self.assertEqual(stream.recall(q),answer)
            self.assertEqual(set(vars(stream)),{"model","bank"})
            self.assertTrue(torch.equal(snapshot,stream.bank))
            stream.reset()
            self.assertEqual(stream.recall(q),[0]*CAP)

    def test_dynamic_prefix_tracks_actual_head_and_not_raw_direction(self):
        m = model()
        stream = Stream(m)
        q = [1,4,2,8,3]
        stream.store(q+[13,11])
        # Deliberately make native output disagree with the first raw read.
        m.reader = Reader()
        m.reader.blend = lambda r,h:(h*100+r,None,None)
        got,events = generate(m.rt,[q],m,stream.bank)
        self.assertEqual(events[0][0]["raw"],13)
        self.assertEqual(got,[[0,0]])
        self.assertEqual(m.rt.prompts,[tuple(q),tuple(q+[0])])
        self.assertLess(events[0][0]["stop"],0)
        self.assertGreater(events[0][1]["stop"],0)

    def test_reciprocal_banks_across_batches_and_repeated_prefixes(self):
        m = model()
        mem = Scratch(m.rt)
        q = [1,4,2,8,3]
        answers = [[10],[10,11],[10,11,12],[10,11,12,13]]*9
        # Incorrect label metadata cannot change deployed inference.
        records = [dict(ids=q+ans,key=-1,relation=-1,value=[]) for ans in answers]
        state = m.initial(len(records))
        traces = write_batch(m,state,records,mem,False)
        self.assertEqual(len(mem.query),0)
        queries = [q]*len(records)
        generated,events = generate(m.rt,queries,m,state,scratch=mem)
        self.assertEqual(generated,answers)
        self.assertEqual(len(mem.query),4)
        for row,trace in zip(events,traces,strict=True):
            strip_addresses(row,trace)
            self.assertTrue(all(abs(step["alignment"]-1)<1e-5 for step in row))
        donor = [i^1 for i in range(len(records))]
        swapped,_ = generate(m.rt,queries,m,state[donor],scratch=mem)
        self.assertEqual(swapped,[answers[i] for i in donor])
        self.assertTrue(all(x!=y for x,y in zip(generated,swapped,strict=True)))
        zero,_ = generate(m.rt,queries,m,m.initial(len(queries)),scratch=mem)
        self.assertEqual(zero,[[0]*CAP]*len(answers))

    def test_all_zero_prefixes_and_oracle_boundary(self):
        m = model()
        scratch = Scratch(m.rt)
        record = dict(ids=[1,4,2,8,3],key=1,relation=3,value=[])
        book = dict(groups=[dict(group=0,variants=[dict(questions=[record])])])
        zero = disabled(m.rt,book,scratch,True)
        self.assertEqual(verify_zero(m,book,zero,scratch,True),4)
        oracle = model(mode="oracle")
        self.assertEqual(locate(oracle,record,True,scratch,True),(1,3,()))
        with self.assertRaises(ValueError):
            locate(oracle,record,True,scratch,False)
        with self.assertRaises(ValueError):
            Stream(oracle)
        with self.assertRaises(ValueError):
            Stream(model(mode="fixed"))


if __name__ == "__main__":
    unittest.main()
