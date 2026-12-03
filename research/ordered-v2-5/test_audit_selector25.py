"""Fictitious token books and decision records for the portable role recount."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from audit_selector25 import GRID, recount


def fixture(path, seal):
    dest = path/("seal" if seal else "fit")
    books = path/"panels"
    dest.mkdir()
    books.mkdir()
    manifest = {}
    rows = []
    for split in (("A","B") if seal else ("dev",)):
        pool = {"apple":1, "red":2}
        observed = {}
        def record(k,v,combo):
            f,p,w = combo
            km,rm,vm = ("owner","field","value") if w == 0 else ("user","slot","entry")
            s = [rm,"badge",km,k] if f else [km,k,rm,"badge"]
            if v and not p:
                s.append("today")
            s.append(vm)
            idx = len(s)
            if v:
                s.append(v)
                if p:
                    s.append("today")
            ids = [pool.setdefault(t,len(pool)+1) for t in s]
            expected = [s.index(k),s.index("badge"),[idx] if v else []]
            observed[not v,tuple(ids)] = expected
            return dict(text=" ".join(s),ids=ids,key=expected[0],relation=expected[1],value=expected[2])
        g = dict(group=0,length=1,values=[[1],[2]],variants=[],absent=record("absent",None,(0,0,0)))
        for combo in sorted(GRID):
            keys = ("Alpha","Beta")
            facts = {str(a):[record(k,("apple","red")[i^a],combo) for i,k in enumerate(keys)]
                     for a in (0,1)}
            g["variants"].append(dict(key_pos=combo[0],value_pos=combo[1],wording=combo[2],
                                      questions=[record(k,None,combo) for k in keys],facts=facts))
        d = dict(split=split,groups=[g],competitors=[record("gamma","cheese",(0,0,0))])
        content = json.dumps(d).encode()
        (books/(split+".json")).write_bytes(content)
        manifest[split+".json"] = hashlib.sha256(content).hexdigest()
        for seed in (201,202):
            for (q,ids),truth in observed.items():
                rows.append(dict(split=split, seed=seed, query=q, ids=ids,
                                 expected=truth,predicted=truth))
    (books/"sha256.json").write_text(json.dumps(manifest))
    if seal:
        summary = {"structural":{f"{s}/{i}":True for s in ("A","B") for i in (201,202)}}
        (dest/"summary.json").write_text(json.dumps(summary))
    return dest, books, rows


def replay(dest, books, rows):
    (dest/"roles.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return recount(dest,books)


class RoleAudit(unittest.TestCase):
    def test_unique_gate_and_repeated_strata(self):
        with tempfile.TemporaryDirectory() as d:
            dest, books, rows = fixture(Path(d),True)
            r = replay(dest,books,rows)
            self.assertEqual(r["role_rows"],4*(9+33))
            a = r["results"]["A/201"]
            self.assertEqual(a["unique"]["store"]["n"],33)
            self.assertEqual(a["unique"]["query"]["n"],9)
            by = a["repeated_variant_strata"]
            self.assertEqual(by["query/length/1"]["n"],16)
            self.assertEqual(by["query/value_pos/0"]["n"],8)
            self.assertEqual(by["query/value_pos/1"]["n"],8)
            rows[0]["predicted"] = None
            with self.assertRaisesRegex(ValueError,"Structural decision"):
                replay(dest,books,rows)

    def test_incomplete_duplicate_or_modified_roles(self):
        with tempfile.TemporaryDirectory() as d:
            dest,books,rows = fixture(Path(d),False)
            self.assertTrue(all(replay(dest,books,rows)["structural"].values()))
            for bad in (rows[1:],rows+rows[:1],[r for r in rows if r["seed"]==201]):
                with self.assertRaises(ValueError):
                    replay(dest,books,bad)
            rows[0]["expected"] = [3,1,[]]
            with self.assertRaisesRegex(ValueError,"annotation mismatch"):
                replay(dest,books,rows)

    def test_failed_gate_and_panel_hash(self):
        with tempfile.TemporaryDirectory() as d:
            dest,books,rows = fixture(Path(d),False)
            rows[0]["predicted"] = None
            gates = replay(dest,books,rows)["structural"]
            self.assertEqual(gates,{"dev/201":False,"dev/202":True})
            with (books/"dev.json").open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ValueError,"digest"):
                replay(dest,books,rows)


if __name__ == "__main__":
    unittest.main()
