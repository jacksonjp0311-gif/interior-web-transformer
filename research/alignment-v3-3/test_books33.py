"""Design-only checks. No model imports, answer scoring or held-out tuning."""
import random
import unittest

import books33 as b


class Books33Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = b.HERE / "panels"
        cls.books = {s: b.read(cls.root/(s+".json")) for s in b.SEEDS}
        cls.prior = {s: b.read(b.V30/"panels"/(s+".json")) for s in b.old.SEEDS}

    def test_integrity(self):
        self.assertEqual(b.read(self.root/"sha256.json"),
                         {s+".json": b.digest(self.root/(s+".json")) for s in b.SEEDS})
        for name, x in self.books.items():
            self.assertEqual((x["split"], x["seed"]), (name, b.SEEDS[name]))
            self.assertEqual(x["markers"], self.prior[name]["markers"])
            self.assertEqual(set(x), set(self.prior[name]))
            self.assertEqual([g["group"] for g in x["groups"]], list(range(12)))

    def test_disjoint_identities(self):
        seen = b.old.excluded() | b.old.literals(self.prior["train"]["markers"])
        old31 = [b.read(b.V31/"panels"/(s+".json")) for s in b.SEEDS]
        old32 = [b.read(b.V32/"panels"/(s+".json")) for s in b.SEEDS]
        for prior in list(self.prior.values()) + old31 + old32:
            for ids in b.old.identities(prior):
                seen.update(ids)
        seen.update(t for x in b.earlier() for row in x.get("language", []) for t in row["ids"])
        seen.update(t for x in self.books.values() for row in x["language"] for t in row["ids"])
        for x in self.books.values():
            labels, answers = b.old.identities(x)
            self.assertEqual(len(labels), len(set(labels)))
            self.assertEqual((len(set(labels)),len(set(answers))), (182,283))
            self.assertTrue(b.excluded().isdisjoint(labels+answers))
            self.assertTrue(set(labels).isdisjoint(answers))
            self.assertTrue(seen.isdisjoint(labels + answers))
            seen.update(labels + answers)
            used = set()
            for g in x["groups"]:
                values = {i for f in b.old.ANSWERS for i in g[f]}
                self.assertTrue(used.isdisjoint(values))
                used.update(values)
            for c in x["competitors"]:
                self.assertEqual(len(c["A"]), 1)
                self.assertNotIn(c["A"][0], used)
                used.add(c["A"][0])

    def test_language(self):
        seen = {tuple(r["ids"][:-1]) for x in b.earlier() for r in x.get("language", [])}
        for name, x in self.books.items():
            self.assertEqual(len(x["language"]), 32)
            self.assertEqual([r["text"] for r in x["language"]], b.LANG[name])
            for row in x["language"]:
                self.assertGreater(len(row["ids"]), 1)
                self.assertNotIn(tuple(row["ids"][:-1]), seen)
                seen.add(tuple(row["ids"][:-1]))

    def test_train_dev_and_conditional_books_remain_disjoint(self):
        for name in ("train", "dev", "naturalA", "naturalB"):
            old = self.prior[name]
            old_ids = set().union(*b.old.identities(old))
            old_prompts = {tuple(x["ids"][:-1]) for x in old["language"]}
            for book in self.books.values():
                self.assertTrue(old_ids.isdisjoint(set().union(*b.old.identities(book))))
                self.assertTrue(old_prompts.isdisjoint(tuple(x["ids"][:-1]) for x in book["language"]))

    def test_design_matches_previous(self):
        def pattern(g):
            # Replace each token by its order of first occurrence. This checks
            # lengths, repeated positions and shared prefixes across all fields.
            ids = {}
            return [[ids.setdefault(i, len(ids)) for i in g[f]] for f in b.old.ANSWERS]

        for name, x in self.books.items():
            previous = b.read(b.V32/"panels"/(name+".json"))
            rng = random.Random(x["seed"])
            self.assertEqual(len(x["competitors"]), 61)
            self.assertEqual([c["variant"] for c in x["competitors"]], [i%8 for i in range(61)])
            self.assertEqual({g["variant"] for g in x["groups"]}, set(range(8)))
            for g, before in zip(x["groups"], previous["groups"], strict=True):
                self.assertEqual(set(g), set(before))
                self.assertEqual(g["variant"], before["variant"])
                self.assertEqual(pattern(g), pattern(before))
                self.assertEqual(g["delay_order"], rng.sample(range(61), 32))
                self.assertNotEqual(g["delay_order"], before["delay_order"])

    def test_ambiguous_invalid_and_ignored(self):
        for x in self.books.values():
            for g in x["groups"]:
                v, k, j, r = g["variant"], g["K"], g["J"], g["R"]
                q = b.record(x, k, r, (), v^5)["ids"]
                self.assertEqual(g["ambiguous"], q + b.record(x, j, r, (), v^2)["ids"])
                self.assertEqual(g["irrelevant"], x["markers"]["ignore"] + q)
                valid = b.record(x, k, r, g["A"], v)
                start, end = valid["value"][0], valid["value"][-1]+1
                self.assertEqual(g["invalid"],
                                 valid["ids"][:start] + (g["A"]*5)[:5] + valid["ids"][end:])
                with self.assertRaises(ValueError):
                    b.record(x, k, r, (g["A"]*5)[:5], v)


if __name__ == "__main__":
    unittest.main()
