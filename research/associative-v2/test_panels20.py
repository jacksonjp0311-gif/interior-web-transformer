"""Static checks of the committed design and assignment semantics. No model calls."""
import hashlib
import json
from pathlib import Path
import unittest

DIRECTORY = Path(__file__).resolve().parent / "panels"

class PanelTests(unittest.TestCase):
    def test_panel_integrity_and_separation(self):
        pools, keys, prompts = set(), set(), set()
        manifest = json.loads((DIRECTORY/"sha256.json").read_bytes())
        for split,n in (("train",16),("dev",8),("A",16),("B",16)):
            name = split+".json"
            data = (DIRECTORY/name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),manifest[name])
            book = json.loads(data)
            self.assertEqual((book["split"],len(book["groups"])),(split,n))
            pool = set(book["groups"][0]["candidates"])
            self.assertEqual(len(pool),32)
            names = {f[1] for g in book["groups"] for f in g["facts"]["0"]}
            language = {tuple(row["ids"]) for row in book["language"]}
            self.assertEqual(len(language),8)
            self.assertTrue(pools.isdisjoint(pool) and keys.isdisjoint(names) and prompts.isdisjoint(language))
            pools.update(pool)
            keys.update(names)
            prompts.update(language)
            for group in book["groups"]:
                self.assertEqual(sorted(group["order"]),list(range(4)))
                self.assertEqual(set(group["candidates"]),pool)
                for a in (0,1):
                    for j,f in enumerate(group["facts"][str(a)]):
                        self.assertEqual(f[1],group["questions"][j][1])
                        self.assertEqual(f[-1],group["values"][j^a if j<2 else j])
                        self.assertTrue(pool.isdisjoint(group["questions"][j]))
                for arm in ("unrelated","competing"):
                    self.assertEqual(len({tuple(t) for t in group[arm]}),32)
                    for t in group[arm]:
                        self.assertTrue(pool.isdisjoint(t))
                        self.assertNotIn(t[1],names)

if __name__ == "__main__":
    unittest.main()
