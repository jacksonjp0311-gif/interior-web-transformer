"""Read-only archived replay and intentionally corrupted miniature records."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

import historical33 as h


def fixture():
    prompt = [1, 7, 2, 8]
    query = dict(ids=prompt, key=1, relation=3, value=[])
    writes = [dict(query, ids=prompt + [token], value=[4]) for token in (42, 45)]
    plans, rows = [], []
    for a in (0, 1):
        token = writes[a]["ids"][-1]
        plan = dict(group=2, task="reverse", a=a, history=[writes[1-a], writes[a]],
                    queries=[query], targets=[[token]])
        step = dict(winner=token, active=True, member=True, raw=token, stop=1.)
        rows.append(dict(group=2, task="reverse", a=a, q=0, query=prompt, target=[token],
                         active=[token], active_steps=[step], zero=[11], zero_steps=[{"winner": 11}],
                         reset=[11], reset_verified=True, empty_verified=True))
        plans.append(plan)
    return plans, rows


class HistoryTests(unittest.TestCase):
    def test_label_is_derived_from_writes(self):
        plans, _ = fixture()
        plans[0]["targets"] = [[45]]
        with self.assertRaises(ValueError):
            h.schedule({}, lambda _: plans)

    def test_reciprocal_and_inactive_controls(self):
        plans, rows = fixture()
        grid = h.schedule({}, lambda _: plans)
        full = h.counts(rows, grid)
        self.assertEqual((full["n"], full["hits"], full["swapped"]), (2, 2, 0))
        for row in rows:
            other = rows[1-row["a"]]["target"][0]
            row["active"] = [other]
            row["active_steps"][0]["winner"] = other
        swapped = h.counts(rows, grid)
        self.assertEqual((swapped["hits"], swapped["swapped"]), (0, 2))
        for key in ("query", "target", "reset", "active"):
            altered = deepcopy(rows)
            altered[1][key] = [888]
            with self.assertRaises(ValueError):
                h.counts(altered, grid)
        with self.assertRaises(ValueError):
            h.counts(rows + [rows[0]], grid)

    def test_early_stop_and_bad_manifest(self):
        _, rows = fixture()
        rows[0]["active_steps"][0]["stop"] = -1.
        with self.assertRaises(ValueError):
            h.trace(rows[0])
        with self.assertRaises(ValueError):
            h.manifest(h.V32 / "evidence_sha256.json", sha256(b"x").hexdigest(), h.V32)

    def test_original_and_matched_archives(self):
        result = h.recount()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["v26"]["primary"]["hits"], 1629)
        self.assertEqual(result["v26"]["decision"], "HOLD")
        self.assertEqual(result["v31_replay"], dict(queries=1824, positive=1632,
                                                   correct=1629, disagreements=[]))
        arms = result["v32"]["arms"]
        for arm, n, ordered in (("v26", 1632, 307), ("v30", 1050, 111), ("candidate", 1477, 282)):
            data = arms[arm]
            self.assertEqual(data["primary"]["hits"], n)
            self.assertEqual(data["ordered"]["hits"], ordered)
            self.assertEqual(data["primary"]["n"], 1632)
            for k in ("swapped", "disabled", "reset"):
                self.assertEqual(data["primary"][k], 0)
            self.assertEqual(data["forced_injections"], 128)
            self.assertFalse(data["passed"])
        self.assertEqual(result["v32"]["status"]["release"], "HOLD")


if __name__ == "__main__":
    unittest.main()
