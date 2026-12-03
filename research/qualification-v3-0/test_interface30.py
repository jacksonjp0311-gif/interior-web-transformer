"""CPU-only synthetic protocol tests. No model assets or qualification books."""
from hashlib import sha256
from types import SimpleNamespace
import unittest

import torch

from interface30 import Memory, locate, STATE_BYTES
from panels26 import record
from bank26 import BYTES, V_START
from mutable26 import Mutable


MARKERS = dict(fields=[[1, 2, 3], [4, 5, 6]], today=7, query=[[], []], store=[[], []],
               nl=dict(query=[[[8], "relation", [9], "key", [10]]],
                       store=[[[11], "value", [12], "key", [13], "relation", [14]]],
                       ambiguous=[[[15], "key", [16], "other", [17], "relation", [18]]]))
BOOK = dict(markers=MARKERS)


def prompt(k, r=25, value=(), v=0):
    return record(BOOK, k, r, value, v)["ids"]


class Reader:
    width, arm, key_dim, seed, value_norm = 2048, "B_gate", 62, 201, 2048**.5


class Selector:
    def select(self, rt, ids, query):
        return locate(ids, MARKERS, query)


class Fixture:
    def __init__(self):
        self.head_weight = torch.eye(320, 2048)
        self.base = SimpleNamespace(output_norm=torch.ones(2048),
                                    embed=lambda idx: self.head_weight[idx])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rt, cls.reader = Fixture(), Reader()
        cls.template = Memory(cls.rt, cls.reader, MARKERS)

    def setUp(self):
        self.stream = self.template.empty()

    def test_relocated_and_repeated_roles(self):
        for v in range(8):
            for y in ([], [41], [40, 40], [40, 41, 42, 43]):
                row = record(BOOK, 22, 25, y, v)
                self.assertEqual(locate(row["ids"], MARKERS, not y),
                                 (row["key"], row["relation"], tuple(row["value"])))
        q = prompt(22)
        for bad in (q+q, [99]+q, q+[99], [], [1, 2, 2, 24, 3], [1, 22, 5, 25, 6]):
            self.assertIsNone(locate(bad, MARKERS, True))
        self.assertIsNone(locate(prompt(22, value=[40, 41, 2]), MARKERS, False))
        self.assertIsNone(locate(q, dict(MARKERS, fields=[MARKERS["fields"][0]]*2), True))

    def test_legacy_numeric_parity(self):
        legacy = Mutable(self.rt, self.reader, Selector())
        old = self.template.empty().bank
        for row in (prompt(21, value=[41], v=3), prompt(22, value=[42,42,40], v=4),
                    prompt(21, value=[40,44], v=7)):
            self.assertEqual(self.stream.store(row), "ok")
            self.assertEqual(legacy.update(old, row), "ok")
        self.assertTrue(torch.equal(self.stream.bank.packed, old.packed))
        for k, n in ((21, 2), (22, 3)):
            q = prompt(k)
            role = locate(q, MARKERS, True)
            for p in range(n):
                prior = old.read(legacy.identity(q, role), legacy.addresses([q],[role],p)[0], p)
                actual = self.stream.read(q,p)
                self.assertTrue(torch.equal(actual[0], prior[0]))
                self.assertEqual(actual[1:], (*prior[1:], "ok"))

    def test_rejection_quarantine_persistence_and_repair(self):
        m = self.stream
        m.store(prompt(21, value=[52, 43]))
        m.store(prompt(22, value=[41, 41, 40]))
        m.store(prompt(23, value=[45]))
        old = m.bank.packed.clone()
        self.assertEqual(m.store([2,25,1,22,3]+[46]*5+[7]), "selector")
        self.assertTrue(torch.equal(old, m.bank.packed))
        self.assertEqual(m.read(prompt(22),0)[-1], "quarantined")
        control = self.template.empty()
        control.store(prompt(21, value=[52, 43]))
        control.store(prompt(23, value=[45]))
        self.assertTrue(torch.equal(m.read(prompt(23),0)[0], control.read(prompt(23),0)[0]))
        # A preceding group shrinks, moves the bit and is then deleted.
        self.assertEqual(m.store(prompt(21, value=[46])), "ok")
        self.assertEqual(m.delete(prompt(21)), "ok")
        self.assertEqual(m.read(prompt(22),1)[-1], "quarantined")
        other = Memory.loads(self.rt, self.reader, MARKERS, m.dumps())
        self.assertEqual(other.dumps(),m.dumps())
        self.assertEqual(other.read(prompt(22),0)[-1], "quarantined")
        self.assertEqual(other.store(prompt(22, value=[55])), "ok")
        self.assertEqual(other.read(prompt(22),0)[0].argmax().item(), 55)
        self.assertEqual(other.read(prompt(22),1)[-1], "missing")
        self.assertEqual(m.read(prompt(22),0)[-1], "quarantined")
        self.assertEqual(m.delete(prompt(22)), "ok")
        self.assertEqual(m.read(prompt(22),0)[-1], "missing")
        self.assertEqual(m.read(prompt(23),0)[-1], "ok")

    def test_natural_grammar_and_ambiguous_input(self):
        m = self.stream
        q = [8,25,9,21,10]
        self.assertEqual(m.store([11,41,41,40,12,21,13,25,14]), "ok")
        self.assertEqual(m.read(q,1)[0].argmax().item(), 41)
        self.assertEqual(m.read(prompt(21),2)[0].argmax().item(), 40)
        self.assertEqual(m.read([15,21,16,22,17,25,18],0)[-1], "selector")
        self.assertEqual(m.read(q+[10],0)[-1], "selector")
        self.assertEqual(m.read([8,26,9,21,10],0)[-1], "missing")
        self.assertEqual(m.store([11,41,42,43,44,45,12,21,13,25,14]), "selector")
        self.assertEqual(m.read(q,0)[-1], "quarantined")

    def test_full_growth_and_unattributable_failure(self):
        m = self.stream
        for k in range(61):
            self.assertEqual(m.store(prompt(100+k, value=[41])), "ok")
        full = m.dumps()
        self.assertEqual(m.store(prompt(80, value=[41])), "full")
        self.assertEqual(m.dumps(),full)
        self.assertEqual(m.store(prompt(160, value=[41,42])), "full")
        self.assertEqual(m.read(prompt(160),0)[-1], "quarantined")
        self.assertEqual(m.read(prompt(159),0)[-1], "ok")
        self.assertEqual(m.delete(prompt(100)), "ok")
        self.assertEqual(m.store(prompt(160, value=[41,42])), "ok")
        self.assertEqual(m.read(prompt(160),1)[-1], "ok")
        self.assertEqual(m.store([1,2,3]), "selector")
        for k in (101, 133, 160):
            self.assertEqual(m.read(prompt(k),0)[-1], "quarantined")
        self.assertEqual(m.store(prompt(133, value=[42])), "ok")
        self.assertEqual(m.read(prompt(133),0)[-1], "ok")
        self.assertEqual(m.read(prompt(160),0)[-1], "quarantined")

    def test_integrity_and_isolation(self):
        m = self.stream
        m.store(prompt(21, value=[42]))
        other = m.clone()
        m.store(prompt(21, value=[43]))
        self.assertEqual(m.read(prompt(21),0)[0].argmax().item(), 43)
        self.assertEqual(other.read(prompt(21),0)[0].argmax().item(), 42)
        data = m.dumps()
        self.assertEqual(len(data), BYTES+48)
        self.assertEqual(len(data), STATE_BYTES)
        self.assertLessEqual(STATE_BYTES+1, 515964)
        alt = Reader()
        alt.seed = 202
        with self.assertRaises(ValueError):
            Memory.loads(self.rt, alt, MARKERS, data)
        invalid = [data[:-1], data+b"x"]
        for i in (0, 8, 16, 16+V_START, len(data)-1):
            a = bytearray(data)
            a[i] ^= 1
            invalid.append(bytes(a))
        # Even a correctly checksummed frame must pass the structural checks.
        bad = bytearray(data[:-32])
        bad[15] |= 128
        invalid.append(bytes(bad)+sha256(bad).digest())
        for payload in invalid:
            with self.assertRaises(ValueError):
                Memory.loads(self.rt, self.reader, MARKERS, payload, m.core)
        m.bank.packed[V_START] ^= 1
        self.assertEqual(m.read(prompt(21),0)[-1], "corrupt")
        self.assertEqual(m.delete(prompt(21)), "corrupt")
        self.assertEqual(m.store(prompt(21, value=[42])), "corrupt")
        with self.assertRaises(ValueError):
            m.dumps()
        m.reset()
        self.assertEqual(m.read(prompt(21),0)[-1], "missing")
