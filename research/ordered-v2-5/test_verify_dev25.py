"""Portable verifier tests. All predictions below are invented."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import verify_dev25 as audit


def trial(arm,g,a,q,n,d):
    true = [100+g*2+(a^q)]*(1+g%4)
    old = arm=="v24"
    emitted = [true[0]]*4 if old else list(true)
    return dict(split="dev",seed=201,arm=arm,group=g,variant=g%8,facts=n,delay=d,a=a,q=q,
                target=true,generated=emitted,zero=[10]*4,
                steps=[dict(winner=y,runner=9,lead=1.,raw=y,active=True,alignment=None,
                            confidence=None if old else 1.,
                            stop=None if old else (1. if j==len(true)-1 else -1.))
                       for j,y in enumerate(emitted)])


def data():
    groups = []
    for g in range(16):
        values = [trial("shared",g,a,0,1,0)["target"] for a in (0,1)]
        groups.append(dict(values=values,variants=[dict(questions=[dict(ids=[g,q]) for q in range(2)])]*8))
    rows = [{**trial(arm,g,a,q,n,d),"seed":s} for s in audit.SEEDS for arm in audit.ARMS
            for n,d in audit.CONDITIONS for g in range(16) for a in (0,1) for q in range(n)]
    return groups,rows


def read_native(path,groups,rows):
    with gzip.open(path,"wt",encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row)+"\n")
    return audit.native(path,groups)


class VerifyDev(unittest.TestCase):
    def test_reciprocal_targets_and_stops(self):
        groups,rows = data()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"predictions.jsonl.gz"
            cells, unique = read_native(p,groups,rows)
            self.assertEqual((len(cells),len(unique)),(56,32))
            result = audit.summarize(cells[201,"shared",2,32],2)
            self.assertEqual(result["counts"]["assignments"],32)
            self.assertEqual(result["estimates"]["swap_gain"]["ci95"],[1.,1.])
            old = audit.summarize(cells[202,"v24",2,32],2)
            self.assertEqual(old["estimates"]["exact"]["mean"],.25)
            for field,value in (("target",[101]),("variant",1),("split","A")):
                with self.assertRaises(ValueError):
                    read_native(p,groups,[{**rows[0],field:value}])
            rows[0]["steps"][0]["stop"] = -1.
            with self.assertRaisesRegex(ValueError,"cursor"):
                read_native(p,groups,rows[:1])

    def test_ranking_precedence_and_preservation(self):
        reports = {(s,a,n,d):dict(counts=dict(exact=100,questions=100),
                                   estimates={"joint":{"mean":1.}})
                   for s in audit.SEEDS for a in audit.CANDIDATES for n,d in audit.CONDITIONS}
        langs = {(s,a):{k:{"ci95":[0.,.25]} for k in ("zero","carried")}
                 for s in audit.SEEDS for a in audit.CANDIDATES}
        self.assertEqual(audit.choose(reports,langs)[0],"shared")
        reports[202,"partitioned",2,0]["counts"]["exact"] = 50
        reports[201,"shared",2,32]["estimates"]["joint"]["mean"] = .95
        self.assertEqual(audit.choose(reports,langs)[0],"partitioned")
        langs[202,"partitioned"]["carried"]["ci95"][1] = .251
        self.assertEqual(audit.choose(reports,langs)[0],"shared")

    def test_invalid_time_and_zero_prefix_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = [f"dev/{s}/{a}" for s in audit.SEEDS for a in audit.ARMS]
            stats = {k:dict(rows=192, zero_prefixes=128, seconds=50.,
                            state_bytes=523280 if k.endswith("v24") else 4*(2049*62+1953),
                            cursor_bytes=int(not k.endswith("v24"))) for k in jobs}
            stats["dev"] = {}
            (root/"progress.jsonl").write_text("".join(json.dumps(dict(key=k,rows=192,remaining_seconds=1000-i))
                                                        +"\n" for i,k in enumerate(jobs)))
            (root/"resources.json").write_text(json.dumps(stats))
            self.assertEqual(audit.timing(root,range(32)),14)
            stats[jobs[0]]["zero_prefixes"] = 4
            (root/"resources.json").write_text(json.dumps(stats))
            with self.assertRaisesRegex(ValueError,"resource"):
                audit.timing(root,range(32))


if __name__=="__main__":
    unittest.main()
