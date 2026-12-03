import hashlib
import json
from pathlib import Path
import unittest

from paths24 import HERE, V21, V22, V23

def book(directory,s):
    return json.loads((directory/"panels"/(s+".json")).read_bytes())

class Panels(unittest.TestCase):
    def test_disjoint_identities_contexts_and_language(self):
        used=set()
        old=set()
        for name in ("causal-v1-9","associative-v2","interference-v2-1","expression-v2-2","reliable-v2-3"):
            for s in ("train","dev","A","B"):
                for g in book(HERE.parent/name,s)["groups"]:
                    old.update(g["candidates"])
        phrases=set()
        for s,n in (("train",64),("dev",32),("A",24),("B",24)):
            b=book(HERE,s)
            ids={t for g in b["groups"] for t in g["candidates"]}
            primary=[t for g in b["groups"] for t in g["values"][:2]]
            self.assertEqual(len(b["groups"]),n)
            self.assertEqual(len(set(primary)),2*n)
            self.assertFalse(old.intersection(ids) or used.intersection(ids));used.update(ids)
            lang={p["text"] for p in b["language"]}
            self.assertEqual(len(lang),32)
            self.assertFalse(phrases.intersection(lang));phrases.update(lang)
            self.assertFalse(lang.intersection(p["text"] for v in (V21,V22,V23) for t in ("train","dev","A","B") for p in book(v,t)["language"]))
    def test_recipient_and_donor_match_actual_fact_tokens(self):
        for s in ("train","dev","A","B"):
            for g in book(HERE,s)["groups"]:
                inds=g["candidates"]
                self.assertEqual(len(set(inds)),32)
                for q in (0,1):
                    toks=g["questions"][q]
                    self.assertTrue(set(inds).isdisjoint(toks))
                    for a in (0,1):
                        fact=next(v for v in g["facts"][str(a)] if v[1]==toks[1])
                        self.assertEqual(fact[-1],g["values"][a^q])
                for kind in ("unrelated","competing"):
                    self.assertEqual(len(g[kind]),32)
                    self.assertTrue(all(set(c).isdisjoint(inds) for c in g[kind]))
    def test_panel_hashes(self):
        m=book(HERE,"sha256")
        self.assertEqual(set(m),{"train.json","dev.json","A.json","B.json"})
        for name,h in m.items():
            self.assertEqual(hashlib.sha256((HERE/"panels"/name).read_bytes()).hexdigest(),h)
if __name__=="__main__":unittest.main()
