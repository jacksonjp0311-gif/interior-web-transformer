"""Structural checks on sealed records, with no access to model predictions."""

from collections import Counter
import json
import unittest

import panels26 as p


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = p.HERE / "panels"
        cls.books = {s: json.loads((cls.folder / f"{s}.json").read_bytes()) for s in p.SEEDS}

    def test_integrity(self):
        claimed = json.loads((self.folder / "sha256.json").read_bytes())
        self.assertEqual(claimed, {s+".json": p.digest(self.folder / f"{s}.json") for s in p.SEEDS})
        for s, b in self.books.items():
            self.assertEqual((b["split"], b["seed"]), (s, p.SEEDS[s]))
            self.assertEqual(len(b["groups"]), 8 if s.startswith("extra") else 12)
            self.assertEqual([g["group"] for g in b["groups"]], list(range(len(b["groups"]))))

    def test_no_identity_reuse(self):
        seen = p.excluded()
        for b in self.books.values():
            seen.update(t for row in b["language"] for t in row["ids"])
            m = b["markers"]
            seen.add(m["today"])
            seen.update(t for kind in ("fields", "store", "query") for seq in m[kind] for t in seq)
        for b in self.books.values():
            identity, targets = [], set()
            for g in b["groups"]:
                identity.extend(g[x] for x in p.ROLES)
                targets.update(t for label in p.ANSWERS for t in g[label])
            for c in b["competitors"]:
                identity.extend((c["K"], c["R"]))
                targets.update(c["A"])
            self.assertEqual(len(identity), len(set(identity)))
            self.assertTrue(set(identity).isdisjoint(targets))
            self.assertTrue(seen.isdisjoint(set(identity) | targets))
            seen.update(identity)
            seen.update(targets)

    def test_balanced_revision(self):
        for b in self.books.values():
            groups = b["groups"]
            self.assertEqual(Counter(len(g["A"]) for g in groups), {n: len(groups)//4 for n in range(1,5)})
            self.assertEqual({g["variant"] for g in groups}, set(range(8)))
            self.assertEqual(sum(len(g["C"]) > len(g["A"]) for g in groups), len(groups)//2)
            for g in groups:
                self.assertEqual(len(g["C"]) + len(g["A"]), 5)
                for x, y in (("A","B"), ("C","E"), ("U","D"), ("X","Y")):
                    self.assertEqual(len(g[x]), len(g[y]))
                    self.assertNotEqual(g[x][-1], g[y][-1])
                    self.assertIn(len(g[x]), range(1,5))
            self.assertTrue(any(g["A"][0] == g["B"][0] for g in groups))
            self.assertTrue(any(len(g["A"]) != len(set(g["A"])) for g in groups))

    def test_capacity_and_language(self):
        lines = set()
        for name in ("A", "B"):
            b = self.books[name]
            comp = b["competitors"]
            self.assertEqual(len(comp), 61)
            self.assertTrue(all(len(c["A"]) == 1 for c in comp))
            self.assertEqual(len({c["A"][0] for c in comp}), 61)
            for g in b["groups"]:
                order = g["delay_order"]
                self.assertTrue(set(order) <= set(range(61)))
                self.assertEqual(len(order), 32)
                self.assertEqual(len(set(order)), 32)
            self.assertEqual(len(b["language"]), 32)
            for line in b["language"]:
                self.assertNotIn(tuple(line["ids"]), lines)
                self.assertGreater(len(line["ids"]), 1)
                lines.add(tuple(line["ids"]))
        for name in ("extraA", "extraB"):
            b = self.books[name]
            self.assertEqual((b["competitors"], b["language"]), ([], []))

    def test_render(self):
        for name, b in self.books.items():
            pad = 2 if name.startswith("extra") else 0
            for g in b["groups"]:
                for variant in range(8):
                    for v in ([], *[g[label] for label in p.ANSWERS]):
                        rec = p.record(b, g["K"], g["R"], v, variant)
                        ids = rec["ids"]
                        self.assertEqual(rec["key"], pad + (3 if variant & 4 else 1))
                        self.assertEqual(rec["relation"], pad + (1 if variant & 4 else 3))
                        self.assertEqual((ids[rec["key"]], ids[rec["relation"]]), (g["K"], g["R"]))
                        self.assertEqual([ids[j] for j in rec["value"]], v)
                        self.assertEqual(len(ids), pad + 5 + len(v) + bool(v))
                        if v:
                            self.assertEqual(rec["value"][0], pad + (5 if variant & 2 else 6))
                        else:
                            self.assertEqual(ids[-1], b["markers"]["fields"][variant & 1][-1])
        for layout in (-1, 8, True, 2.5):
            with self.assertRaises(ValueError):
                p.record(b, 1, 2, [3], layout)
        with self.assertRaises(ValueError):
            p.record(b, 1, 2, [3]*5)


if __name__ == "__main__":
    unittest.main()
