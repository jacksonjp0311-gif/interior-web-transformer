"""Model-free checks of the frozen design, never of model predictions."""
from collections import Counter
import unittest
import books30 as b


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = b.HERE / "panels"
        cls.books = {s: b.read(cls.folder/(s+".json")) for s in b.SEEDS}

    def test_integrity(self):
        self.assertEqual(b.read(self.folder/"sha256.json"),
                         {s+".json": b.digest(self.folder/(s+".json")) for s in b.SEEDS})
        for name, book in self.books.items():
            self.assertEqual((book["split"],book["seed"]), (name,b.SEEDS[name]))
            self.assertEqual([g["group"] for g in book["groups"]],list(range(12)))
            self.assertEqual(book["markers"],self.books["train"]["markers"])

    def test_disjoint(self):
        seen = b.excluded() | b.literals(self.books["train"]["markers"])
        seen.update(t for x in self.books.values() for item in x["language"] for t in item["ids"])
        for x in self.books.values():
            labels, answers = b.identities(x)
            self.assertEqual(len(labels),len(set(labels)))
            self.assertTrue(set(labels).isdisjoint(answers))
            self.assertTrue(seen.isdisjoint(labels+answers))
            seen.update(labels+answers)

    def test_language(self):
        seen = {tuple(row["ids"]) for name in b.previous.SEEDS
                for row in b.read(b.V26/"panels"/(name+".json"))["language"]}
        for name, x in self.books.items():
            self.assertEqual(len(x["language"]),16 if name in ("train","dev") else 32)
            for row in x["language"]:
                self.assertGreater(len(row["ids"]),1)
                self.assertNotIn(tuple(row["ids"]),seen)
                seen.add(tuple(row["ids"]))

    def test_design(self):
        for x in self.books.values():
            groups = x["groups"]
            self.assertEqual({g["variant"] for g in groups},set(range(8)))
            self.assertEqual(Counter(len(g["A"]) for g in groups), {n:3 for n in range(1,5)})
            self.assertTrue(any(len(g["A"]) > len(set(g["A"])) for g in groups))
            self.assertTrue(any(g["A"][0] == g["B"][0] for g in groups))
            self.assertEqual(len(x["competitors"]),61)
            self.assertEqual(len({tuple(c["A"]) for c in x["competitors"]}),61)
            for g in groups:
                self.assertEqual(len(g["delay_order"]),32)
                self.assertEqual(len(set(g["delay_order"])),32)
                self.assertTrue(set(g["delay_order"]) <= set(range(61)))
                self.assertEqual(len(g["C"])+len(g["A"]),5)
                for i,j in (("A","B"),("C","E"),("X","Y"),("U","D")):
                    self.assertEqual(len(g[i]),len(g[j]))
                    self.assertNotEqual(g[i][-1],g[j][-1])

    def test_marked_and_natural_render(self):
        for name, x in self.books.items():
            nl = name.startswith("natural")
            make = b.natural if nl else b.record
            for g in x["groups"]:
                k, r, j = g["K"],g["R"],g["J"]
                q = make(x,k,r,(),g["variant"]^5)["ids"]
                self.assertIn(k,g["ambiguous"])
                self.assertIn(j,g["ambiguous"])
                self.assertIn(r,g["ambiguous"])
                self.assertEqual(g["irrelevant"],x["markers"]["ignore"]+q)
                self.assertEqual(len(g["invalid"]),len(make(x,k,r,[j],g["variant"])["ids"])+4)
                self.assertTrue({k,r} <= set(g["invalid"]))
                positions = set()
                for v in range(8):
                    for vals in ([],g["A"],g["B"],[j]):
                        rec = make(x,k,r,vals,v)
                        ids = rec["ids"]
                        self.assertEqual((ids[rec["key"]],ids[rec["relation"]]),(k,r))
                        self.assertEqual([ids[i] for i in rec["value"]],vals)
                        if vals:
                            positions.add((rec["key"],rec["value"][0]))
                self.assertGreaterEqual(len(positions),4)
        for v in (8,-1,False,1.2):
            with self.assertRaises(ValueError):
                b.natural(self.books["naturalA"],1,2,[3],v)


if __name__ == "__main__":
    unittest.main()
