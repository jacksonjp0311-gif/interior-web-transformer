"""Offline independent recount tests. All fixtures are fabricated; no native activities."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from verify23 import (V22_HASHES, check_extension, check_provenance, compare_tables,
                      paired_joint, prev, reference_comparison)


def lane(hit):
    return ({"correct":{"full":hit,"restricted":hit}},)


def write(p, obj):
    p.write_text(json.dumps(obj), encoding="utf8")


class RecountTest(unittest.TestCase):
    def test_marginal_and_joint_differ(self):
        def rows(fn):
            return {(g,a,q):lane(int(fn(g,a,q))) for g,a,q in itertools.product((0,1),repeat=3)}
        own=rows(lambda g,a,q: q==0)
        other=rows(lambda g,a,q: a==0)
        self.assertEqual(paired_joint(own,[0,1]).tolist(),[0,0])
        diff=compare_tables(own,other)
        self.assertEqual(diff["full"],{"mean":-.5,"ci95":[-.5,-.5]})
        rr={(0,a,q):{"intact":1,"replay":1} for a,q in itertools.product((0,1),repeat=2)}
        result=reference_comparison(own,rr)
        self.assertEqual(result["intact"]["rows"],4)
        self.assertEqual(result["intact"]["selected_minus_reference"]["mean"],-.5)
        self.assertEqual(result["intact"]["joint_selected_minus_reference"]["mean"],-1)
        del other[0,0,0]
        with self.assertRaises(ValueError):
            compare_tables(own,other)
        del rr[0,1,1]
        with self.assertRaises(ValueError):
            reference_comparison(own,rr)

    def test_frozen_checkpoint_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fit=root/"fit"
            fit.mkdir()
            seal=root/"seal"
            selection={"ready_for_seal":True,"selected_width":8,"selected_distill":True,
                       "selected_arm":"w8_region","opposite_arm":"w8_plain",
                       "checkpoints":{},"opposite_checkpoints":{}}
            pr={}
            for s,digest in V22_HASHES.items():
                trained="a"*64
                other="b"*64
                selection["checkpoints"][s]={"sha256":trained}
                selection["opposite_checkpoints"][s]={"sha256":other}
                pr[s]={"directions":8,"selected_sha256":trained,"matched_sha256":other,
                       "v21_sha256":prev.V21_HASHES[s],"v22_sha256":digest}
            path=fit/"selection.json"
            write(path,selection)
            check_provenance(seal,{"provenance":pr})
            pr["201"]["matched_sha256"]="c"*64
            with self.assertRaises(ValueError):
                check_provenance(seal,{"provenance":pr})
            pr["201"]["matched_sha256"]="b"*64
            selection["opposite_arm"]="w16_plain"
            write(path,selection)
            with self.assertRaises(ValueError):
                check_provenance(seal,{"provenance":pr})

    def test_extension_block_and_full_exact_replay(self):
        books={}
        for split in ("A","B"):
            groups={g:{"extension":{"position":{"targets":[[2],[3]]},
                                    "two_token":{"targets":[[4,2],[5,3]]}}} for g in range(8)}
            books[split]=({},groups)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write(folder/"extension.json",{"status":"blocked","trials":0})
            self.assertEqual(check_extension(folder,"HOLD",books)["trials"],0)
            rows=[]
            hits={}
            for (s,(_,groups)),seed,g,a,task,bank in itertools.product(books.items(),(201,202),range(8),
                       (0,1),("position","two_token"),("correct","swapped","zero")):
                targets=groups[g]["extension"][task]["targets"]
                tokens=targets[a] if bank=="correct" else targets[1-a] if bank=="swapped" else [0]*len(targets[a])
                rows.append(dict(split=s,seed=seed,group=g,assignment=a,task=task,bank=bank,generated=tokens,
                                 target=targets[a],exact=tokens==targets[a]))
                key=f"{s}/{seed}/{task}/{bank}"
                hits[key]=hits.get(key,0)+int(tokens==targets[a])
            raw=folder/"extended_predictions.jsonl"
            def flush():
                raw.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
            flush()
            with self.assertRaises(ValueError):
                check_extension(folder,"HOLD",books)
            write(folder/"extension.json",dict(status="complete",trials=len(rows),hits=hits))
            summary=check_extension(folder,"FULL",books)
            self.assertEqual(summary["trials"],384)
            self.assertEqual(summary["contrasts"]["A/201/two_token"]["correct_minus_swapped"]["mean"],1)
            rows[0]["exact"]=False
            flush()
            with self.assertRaises(ValueError):
                check_extension(folder,"FULL",books)


if __name__=="__main__":
    unittest.main()
