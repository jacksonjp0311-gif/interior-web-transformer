"""Invented embeddings and records only. No Qwen evaluation or token books."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from selector25 import fit, load, _parse, KEY, RELATION, VALUE, BOUNDARY


def record(k, r, values, flip, internal, wording, prefix=False):
    keymark, relmark, valmark = (1, 2, 3) if not wording else (4, 5, 6)
    fields = [keymark, k, relmark, r] if not flip else [relmark, r, keymark, k]
    ids = ([8] if prefix else []) + fields
    ki, ri = ids.index(keymark)+1, ids.index(relmark)+1
    if values and not internal:
        ids.append(7)
    ids.append(valmark)
    start = len(ids)
    ids.extend(values)
    if values and internal:
        ids.append(7)
    return dict(ids=ids, key=ki, relation=ri, value=list(range(start,start+len(values))))


def fixture():
    raw = torch.randn(160, 512, generator=torch.Generator().manual_seed(2508))
    rt = SimpleNamespace(base=SimpleNamespace(embed=torch.nn.Embedding.from_pretrained(raw)))
    groups = []
    for i in range(5):
        vs = []
        for flip in (False,True):
            for internal in (False,True):
                for wording in (False,True):
                    def row(which, seq):
                        return record(10+i+which, 24+i, seq, flip, internal, wording)
                    pairs = [[40+2*i+b]*(1+i%4) for b in (0,1)]
                    vs.append(dict(facts={str(a):[row(q,pairs[a^q]) for q in (0,1)] for a in (0,1)},
                                   questions=[row(q,[]) for q in (0,1)]))
        groups.append(dict(variants=vs, absent=record(35,24+i,[],0,0,0)))
    return rt, dict(split="train", groups=groups, competitors=[],
                    language=[dict(ids=[52,53,54,55,56]),dict(ids=[1,59,60,61])])


class RoleSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_new_positions_identities_and_contexts(self):
        rt, book = fixture()
        frozen = rt.base.embed.weight.clone()
        for seed in (201,202):
            tagger, rec = fit(rt, book, seed)
            self.assertEqual(rec["train_store_exact"],rec["store_records"])
            self.assertEqual(rec["train_query_exact"],rec["query_records"])
            self.assertEqual(rec["train_language_rejected"],2)
            self.assertEqual(rec["state_bytes"],0)
            for f in (0,1):
                for v in (0,1):
                    for w in (0,1):
                        for seq in ([],[81],[81,81],[81,90,82],[81,90,82,81]):
                            r = record(75,76,seq,f,v,w,prefix=True)
                            self.assertEqual(tagger.select(rt,r["ids"],not seq),
                                             (r["key"],r["relation"],tuple(r["value"])))
            self.assertIsNone(tagger.select(rt,[91,92,93,94],True))
            self.assertIsNone(tagger.select(rt,[],True))
        self.assertTrue(torch.equal(frozen,rt.base.embed.weight))

    def test_checkpoint_and_reproducibility(self):
        rt, book = fixture()
        model, receipt = fit(rt, book, 201)
        self.assertEqual(fit(rt,book,201)[1],receipt)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"tagger.pt"
            model.save(path)
            restored = load(path)
            with self.assertRaises(FileExistsError):
                model.save(path)
            self.assertEqual(restored.shared_bytes,512*12+256*4*4)
            self.assertEqual(set(vars(restored)),{"seed","order","sign","weight"})
            self.assertTrue(torch.equal(restored.weight,model.weight))
            data = torch.load(path,weights_only=True)
            data["weight"][0,1] = float("nan")
            torch.save(data,path)
            with self.assertRaises(ValueError):
                load(path)

    def test_reject_ambiguous_missing_and_invalid_chunks(self):
        for tags in ([KEY,0,KEY,0,RELATION,0,VALUE,0], [KEY,RELATION,0,VALUE,0],
                     [KEY,0,RELATION,0,VALUE], [KEY,0,RELATION,0,VALUE]+[0]*5,
                     [KEY,0,RELATION,0,VALUE,BOUNDARY]):
            self.assertIsNone(_parse(tags,False))
        self.assertIsNone(_parse([KEY,0,RELATION,0,VALUE,0],True))
        self.assertIsNone(_parse([KEY,0,VALUE],True))

    def test_sealed_or_invalid_training_forbidden(self):
        rt, book = fixture()
        for split in ("dev","A","B","extraA","extraB"):
            with self.assertRaises(ValueError):
                fit(rt,{**book,"split":split},201)
        with self.assertRaises(ValueError):
            fit(rt,book,203)
        book["groups"][0]["variants"][0]["facts"]["0"][0]["value"] = [5,7]
        with self.assertRaises(ValueError):
            fit(rt,book,201)


if __name__ == "__main__":
    unittest.main()
