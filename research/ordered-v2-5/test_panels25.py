"""Fixture checks on the fixed token books. No transformer, logits or scorers."""
from collections import Counter
import json
import unittest

from panels25 import GRID, HERE, LANG, MARKERS, PUNCTUATION, SEEDS, SIZES, digest, old_answer_ids, records


def book(split):
    return json.loads((HERE/"panels"/(split+".json")).read_bytes())


def identity(rec):
    return (rec["ids"][rec["key"]], rec["ids"][rec["relation"]])


def target(rec):
    return [rec["ids"][j] for j in rec["value"]]


class PanelTests(unittest.TestCase):
    def test_checksum_and_sizes(self):
        sums = book("sha256")
        self.assertEqual(set(sums),{s+".json" for s in SIZES})
        for name,value in sums.items():
            self.assertEqual(digest(HERE/"panels"/name),value)
        for s,n in SIZES.items():
            b = book(s)
            self.assertEqual((b["split"],b["seed"]),(s,SEEDS[s]))
            self.assertEqual([g["group"] for g in b["groups"]], list(range(n)))
            self.assertEqual(Counter(g["length"] for g in b["groups"]),{i:n//4 for i in range(1,5)})

    def test_no_overlap_or_cue_in_prompt(self):
        seen = old_answer_ids()
        lang = set()
        ordinary = set()
        markers = set()
        for s in SIZES:
            b = book(s)
            self.assertEqual([t["text"] for t in b["language"]],LANG[s])
            for prompt in b["language"]:
                self.assertGreater(len(prompt["ids"]),1)
                self.assertNotIn(tuple(prompt["ids"]),lang)
                lang.add(tuple(prompt["ids"]))
                ordinary.update(prompt["ids"])
            keys, relations, values = set(),set(),set()
            for rec in records(b):
                k,r = identity(rec)
                keys.add(k)
                relations.add(r)
                values.update(target(rec))
                self.assertEqual(len(rec["ids"]),len(rec["text"].split()))
                markers.update(t for t,w in zip(rec["ids"],rec["text"].split(),strict=True) if w in MARKERS)
            self.assertEqual(len(keys),3*SIZES[s]+32)
            self.assertEqual(len(relations),4)
            self.assertEqual(len(keys|relations|values),len(keys)+len(relations)+len(values))
            used = keys|relations|values
            self.assertFalse(seen & used)
            seen.update(used)
            for rec in records(b):
                self.assertEqual([i for i,t in enumerate(rec["ids"]) if t in values],rec["value"])
            self.assertFalse(used & markers)
        self.assertEqual(len(lang),192)
        for name in ("associative-v2","interference-v2-1","expression-v2-2","reliable-v2-3","alignment-v2-4"):
            for split in ("train","dev","A","B"):
                earlier = json.loads((HERE.parent/name/"panels"/(split+".json")).read_bytes())
                for prompt in earlier["language"]:
                    self.assertNotIn(tuple(prompt["ids"]),lang)
        self.assertEqual(len(markers),len(MARKERS))
        self.assertFalse((seen-old_answer_ids()) & ordinary)

    def test_crossed_roles_and_position_interventions(self):
        for s in SIZES:
            b = book(s)
            offset = int(s.startswith("extra"))
            for g in b["groups"]:
                self.assertEqual(sorted(g["order"]),[0,1])
                self.assertEqual(sorted(g["delay_order"]),list(range(32)))
                self.assertEqual([len(v) for v in g["values"]],[g["length"]]*2)
                self.assertNotEqual(g["values"][0][-1],g["values"][1][-1])
                reference = [identity(r) for r in g["variants"][0]["questions"]]
                self.assertNotEqual(reference[0][0],reference[1][0])
                self.assertEqual(reference[0][1],reference[1][1])
                self.assertEqual(identity(g["absent"])[1],reference[0][1])
                self.assertFalse(g["absent"]["value"])
                for (k,v,w),cell in zip(GRID,g["variants"],strict=True):
                    self.assertEqual((cell["key_pos"],cell["value_pos"],cell["wording"]),(k,v,w))
                    self.assertEqual(cell["questions"],g["variants"][4*k+w]["questions"])
                    self.assertEqual([identity(r) for r in cell["questions"]],reference)
                    for q,query in enumerate(cell["questions"]):
                        self.assertEqual(query["key"],offset+1+2*k)
                        self.assertEqual(query["relation"],offset+3-2*k)
                        self.assertEqual(query["value"],[])
                        for a in (0,1):
                            f = cell["facts"][str(a)][q]
                            self.assertEqual(identity(f),identity(query))
                            self.assertEqual(f["key"],query["key"])
                            self.assertEqual(f["relation"],query["relation"])
                            self.assertEqual(f["value"],list(range(offset+6-v,offset+6-v+g["length"])))
                            self.assertEqual(target(f),g["values"][q^a])
                            self.assertEqual(len(f["ids"]),offset+6+g["length"])
                            self.assertEqual(f["value"][-1],len(f["ids"])-1-v)

    def test_stress_cases_and_competitors(self):
        for s in SIZES:
            b = book(s)
            c = b["competitors"]
            self.assertEqual(len(c),32)
            self.assertEqual(len({identity(f)[0] for f in c}),32)
            self.assertEqual(len({target(f)[0] for f in c if len(target(f))==1}),32)
            self.assertTrue(any(g["values"][0][0]==g["values"][1][0] for g in b["groups"]))
            self.assertTrue(any(len(set(v))<len(v) for g in b["groups"] for v in g["values"]))
            self.assertTrue(any(PUNCTUATION[s] in f["text"].split() for f in records(b)))
            for g in b["groups"]:
                if s.startswith("extra"):
                    f,q = g["other"]["fact"],g["other"]["question"]
                    original = identity(g["variants"][0]["questions"][0])
                    self.assertEqual(identity(f),identity(q))
                    self.assertEqual(identity(f)[0],original[0])
                    self.assertNotEqual(identity(f)[1],original[1])
                    self.assertEqual(target(f),g["values"][1])
                else:
                    self.assertNotIn("other",g)


if __name__=="__main__":
    unittest.main()
