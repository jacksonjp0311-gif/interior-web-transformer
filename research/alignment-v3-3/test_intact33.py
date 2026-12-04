"""No model, private checkpoint or sealed panel is accessed."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import torch

import intact33 as ref
from plan30 import cases
from test_audit26 import book as fixture


def book():
    b = fixture("A")
    b["split"] = "dev"
    b["markers"]["nl"] = {}
    return b


class Scripted:
    """Fixture logits produce fixed sequences independent of prefixes."""
    def __init__(self, outputs):
        self.outputs = outputs
        self.seen = []

    def features(self, chunks):
        self.seen.append(deepcopy(chunks))
        return [SimpleNamespace(last=torch.tensor([float(j), -1.])) for j in range(len(chunks))]

    def _logits(self, step):
        logits = torch.zeros(len(self.outputs), 900)
        for i, seq in enumerate(self.outputs):
            logits[i, seq[step]] = 2.
        return logits

    def head(self, h):
        if h.dtype != torch.float32 or h[:, 0].tolist() != list(range(len(self.outputs))):
            raise AssertionError("Wrong intact representation")
        return self._logits(0)

    def native(self, chunks):
        step = len(self.seen)
        self.seen.append(deepcopy(chunks))
        return self._logits(step)


def scripts(b):
    return [(y + [ref.NEWLINE] + [23]*4)[:5] for c in cases(b)
            if c["task"] == "reverse" for y in c["targets"]]


class Tests(unittest.TestCase):
    def test_literal_full_prefix_eligibility_and_real_emissions(self):
        b = book()
        seq = scripts(b)
        seq[0][0] = 885
        j = next(i for i, s in enumerate(seq) if s[1] != ref.NEWLINE)
        seq[j][1] = 884
        rt = Scripted(seq)
        ticks = []
        rows, h = ref.extract(rt, b, ticks.append)
        stats = ref.recount(b, json.loads(json.dumps(rows, allow_nan=False)))
        self.assertEqual((len(ticks), len(rt.seen), len(h)), (4, 4, 46))
        self.assertEqual((stats["first_correct"], stats["prefix_correct"]), (47, 46))
        self.assertTrue(rows[j]["first_correct"] and not rows[j]["eligible"])
        self.assertNotIn((rows[j]["group"], rows[j]["a"], rows[j]["q"]), h)
        self.assertNotIn((0, 0, 0), h)
        self.assertEqual(h[0, 0, 1].tolist(), [1., -1.])
        for k, c in enumerate(c for c in cases(b) if c["task"] == "reverse"):
            for q, query in enumerate(c["queries"]):
                prompt = sum((w["ids"] for w in c["history"]), []) + query["ids"]
                for p in range(4):
                    self.assertEqual(rt.seen[p][k*2+q], prompt + seq[k*2+q][:p])

    def test_canonical_chronological_syntax_and_newline(self):
        b = book()
        seq = scripts(b)
        seq[0][1] = 887
        rt = Scripted(seq)
        rows, h = ref.extract(rt, b, canonical=True)
        self.assertEqual(len(rt.seen), 5)
        self.assertEqual(len(h), 48)
        self.assertEqual(rows[0]["intact"], seq[0])
        stats = ref.recount(b, rows, canonical=True)
        self.assertEqual(stats["newline_observed"], 48)
        self.assertEqual(stats["content_then_newline"], 47)
        self.assertEqual(stats["exact_four"], 12)
        self.assertFalse(rows[0]["newline_at_length"])
        self.assertTrue(rows[0]["eligible"])
        for k, c in enumerate(c for c in cases(b) if c["task"] == "reverse"):
            def line(x):
                ids = x["ids"]
                return [1, ids[x["key"]], 2, ids[x["relation"]], 3]
            history = sum((line(w) + [w["ids"][i] for i in w["value"]] + [ref.NEWLINE]
                           for w in c["history"]), [])
            for j, q in enumerate(c["queries"]):
                self.assertEqual(rows[2*k+j]["prompt"], history + line(q))

    def test_invalid_receipts_are_rejected(self):
        b = book()
        rows, _ = ref.extract(Scripted(scripts(b)), b)
        for field, different in (("eligible", False), ("target", [888]), ("prompt", []),
                                 ("first_correct", False), ("intact", [888]*4)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ref.recount(b, [dict(rows[0], **{field: different})] + rows[1:])

    def test_reject_sealed_split_before_any_forward(self):
        b = book()
        rt = Scripted([])
        with self.assertRaises(ValueError):
            ref.extract(rt, dict(b, split="A"))
        self.assertEqual(rt.seen, [])
