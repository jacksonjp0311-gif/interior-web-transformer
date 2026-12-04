"""Finite software checks and a portable v3.1 trace recount. No model files."""
from copy import deepcopy
from unittest.mock import Mock
import unittest

import torch
from termination32 import archive_report, ordered_cases, ordered_summary, stop_signal
from bank26 import solve
from interface30 import Memory
from test_interface30 import Fixture, Reader, MARKERS, prompt


class TerminationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_negative_ridge_stop_with_only_singletons(self):
        # Four orthogonal rows plus a negative sum direction. All five
        # stores have positive end markers, including the queried first one.
        axes = torch.eye(4, 62)
        u = torch.cat([-.5*axes.sum(0, keepdim=True), axes])
        v = torch.zeros(5, 2049)
        v[:, -1] = 1.
        y, conf = solve(u, v, u[0])
        self.assertAlmostEqual(float(y[-1]), -4/9)
        self.assertAlmostEqual(1-conf, 4/9)
        self.assertAlmostEqual(float(y[-1])-(1-conf), -8/9)
        self.assertGreater(conf, 0)

    def test_stop_follows_membership_and_mutation_is_excluded(self):
        m = Memory(Fixture(), Reader(), MARKERS)
        q = prompt(21)
        for n in (1, 4, 2, 3, 1):
            self.assertEqual(m.store(prompt(21, value=[55]*n)), "ok")
            packed = m.dumps()
            for j in range(n):
                self.assertTrue(m.read(q, j)[3])
                for incorrect in (-1., 1.):
                    self.assertEqual(stop_signal(m, q, j, True, incorrect), 1. if j==n-1 else -1.)
            self.assertEqual(m.dumps(), packed)
        self.assertEqual(m.delete(q), "ok")
        self.assertEqual(stop_signal(m, q, 0, m.read(q,0)[3], 1.), 0.)

    def test_missing_lookahead_fails_closed(self):
        m = Mock()
        for reason in ("missing", "ambiguous", "quarantined", "corrupt", "confidence", "selector"):
            m.read.return_value = (None, 1., -.1, False, reason)
            self.assertEqual(stop_signal(m, [45], 0, True, -1.), 1.)
            m.read.assert_called_with([45], 1)
        m.read.reset_mock()
        self.assertEqual(stop_signal(m, [45], 3, True, -1.), 1.)
        self.assertEqual(stop_signal(m, [45], 0, False, 1.), 0.)
        m.read.assert_not_called()

    def test_v31_inputs_and_errors(self):
        r = archive_report()
        for arm, first, exact in (("v26", 488, 478), ("v30", 169, 168)):
            record = r[arm]
            self.assertEqual((record["n"], record["raw_first"]), (488, 488))
            self.assertEqual((record["first"], record["exact"]), (first, exact))
            self.assertEqual(record["distinct_affected_addresses"], 5)
            self.assertEqual(len(record["errors"]), 10)
            for e in record["errors"]:
                self.assertLess(e["cross_term"], -e["self_term"])
                self.assertGreater(e["self_term"], 0.)

    def test_paired_layout_truth_and_termination(self):
        book = dict(split="fixture", markers=MARKERS, competitors=[
            dict(K=35+i, R=106+i, A=[200+i], variant=i%8) for i in range(61)])
        rows = []
        seen = {}
        for c in ordered_cases(book):
            load = int(c["task"][7:])
            m = Memory(Fixture(), Reader(), MARKERS)
            for store in c["history"]:
                self.assertEqual(m.store(store["ids"]), "ok")
            self.assertEqual(m.bank.n, load)
            self.assertEqual(m.bank.facts, len(c["queries"]))
            for j,(q,y,w) in enumerate(zip(c["queries"],c["targets"],c["history"],strict=True)):
                self.assertEqual([w["ids"][k] for k in w["value"]], y)
                if c["a"]:
                    other_q, other_y = seen[load,j]
                    self.assertEqual(other_q, q["ids"])
                    self.assertNotEqual(other_y, y)
                else:
                    seen[load,j] = q["ids"], y
                trace = []
                for p,t in enumerate(y):
                    _,s,_,member,_ = m.read(q["ids"], p)
                    stop = stop_signal(m, q["ids"], p, member, s)
                    self.assertEqual(stop, 1. if p==len(y)-1 else -1.)
                    trace.append(dict(member=member, active=member, stop=stop, winner=t, raw=t))
                rows.append(dict(task=c["task"], a=c["a"], q=j, split=book["split"],
                                 group=0, seed=201, query=q["ids"], target=y, active=y[:],
                                 active_steps=trace, abstain=False, zero=[1], reset=[1],
                                 empty_verified=True, reset_verified=True))
        stats = ordered_summary(book,rows)
        self.assertEqual(len(rows), 82)
        for x in stats.values():
            self.assertEqual((x["exact"],x["signed_at_target"]), (x["n"],x["n"]))
            self.assertEqual(x["swapped"] + x["empty"] + x["reset"], 0)
        altered = deepcopy(rows)
        altered[0]["target"] = [0]
        with self.assertRaises(ValueError):
            ordered_summary(book, altered)
        with self.assertRaises(ValueError):
            ordered_summary(book, rows[:-1])
        altered = deepcopy(rows)
        altered[1]["active_steps"][0]["stop"] = 1.
        with self.assertRaises(ValueError):
            ordered_summary(book, altered)
