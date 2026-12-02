import hashlib
import json
from pathlib import Path
import unittest

P=Path(__file__).resolve().parent/"panels"

class PanelTests(unittest.TestCase):
    def test_isolation_assignment_and_manifest(self):
        hashes=json.loads((P/"sha256.json").read_bytes())
        pools, languages, keys=set(),set(),set()
        for split,n in (("train",32),("dev",12),("A",24),("B",24)):
            name=split+".json"
            raw=(P/name).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),hashes[name])
            b=json.loads(raw)
            self.assertEqual(len(b["groups"]),n)
            utterances={tuple(p["ids"]) for p in b["language"]}
            self.assertEqual(len(utterances),32)
            self.assertTrue(languages.isdisjoint(utterances))
            languages.update(utterances)
            pool={w for g in b["groups"] for w in g["candidates"]}
            address={f[1] for g in b["groups"] for f in g["facts"]["0"]}
            self.assertTrue(pools.isdisjoint(pool) and keys.isdisjoint(address))
            pools.update(pool);keys.update(address)
            self.assertEqual(len({v for g in b["groups"] for v in g["values"][:2]}),2*n)
            for g in b["groups"]:
                self.assertEqual(len(set(g["candidates"])),32)
                for k,q in enumerate(g["questions"]):
                    self.assertTrue(set(q).isdisjoint(g["candidates"]))
                    for a in (0,1):
                        f=g["facts"][str(a)][k]
                        self.assertEqual((f[1],f[-1]),(q[1],g["values"][k^a if k<2 else k]))
                for arm in ("unrelated","competing"):
                    self.assertEqual(len({tuple(x) for x in g[arm]}),32)
                    self.assertTrue(all(address.isdisjoint([x[1]]) and pool.isdisjoint(x) for x in g[arm]))
                if "extension" in g:
                    self.assertIn(split,("A","B"))
                    self.assertTrue(all(len(x)==2 for x in g["extension"]["two_token"]["targets"]))
                    self.assertTrue(all(len(x)==1 for x in g["extension"]["position"]["targets"]))
        for split in ("train","dev","A","B"):
            b=json.loads((P/(split+".json")).read_bytes())
            self.assertTrue(all(pools.isdisjoint(x) for x in (p["ids"] for p in b["language"])))
