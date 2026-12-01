"""Offline integration and analysis checks with synthetic predictions only."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import native17 as n
import analyze17 as a
import panels17

class Native(unittest.TestCase):
    def test_query_reciprocity_and_control_labels(self):
        p=panels17.load("A");ctx=p["contexts"][0]
        book=p["candidates"];seq=ctx["queries"][0]
        z=lambda v:dict(c=book[v],v=999999,logsumexp=7.,scores=[2. if j==v else 0. for j in range(32)])
        def fake(web,configs,jobs,query,restore=False):
            return {j["id"]:(z(int(j["bank"].flatten()[0])%32),torch.zeros(3)) for j in jobs}
        def bare(base,jobs):return {j["id"]:z(0) for j in jobs}
        web=SimpleNamespace(initial_packets=torch.ones(2,3))
        configs={"historical":None};forms=n.FORMS["single"]
        banks={("historical",f):torch.full((2,3),float(i+2)) for i,f in enumerate(forms)}
        with tempfile.TemporaryDirectory() as folder,patch.object(n,"web_batch",side_effect=fake),patch.object(n,"plain_batch",side_effect=bare):
            dest=Path(folder)
            competence=n.intact_controls(None,[p],dest)
            self.assertEqual(len(a.records(dest/"competence.jsonl")),24)
            with (dest/"raw.jsonl").open("w") as raw,(dest/"base.jsonl").open("w") as ctrl:
                n.observe(web,None,configs,"historical",ctx,book,"single",0,"immediate",banks,[],raw,ctrl,{},competence)
            rows=a.records(dest/"raw.jsonl")
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]["arms"]["swapped"],rows[1]["arms"]["own"])
            self.assertEqual(rows[0]["target"],rows[1]["foil"])
            self.assertIn("donor_restore_recipient",rows[0]["arms"])
    def test_full_and_restricted_scopes_are_distinct(self):
        book=list(range(32))
        x=a.row_scores(dict(candidates=book,target=2,foil=7),
                       dict(c=2,v=199,logsumexp=6.,scores=[2. if i==2 else 0. for i in book]))
        self.assertEqual((x["restricted"],x["unrestricted"],x["margin"],x["nll"]),(1,0,2.,4.))
    def test_cluster_interval_and_dual_main_effect(self):
        self.assertEqual(a.summary([.5]*4)["ci95"],[.5,.5])
        # Own signed preferences for A1,A2,C1,C2; double-difference cancels item/query baselines.
        for bias in (0,3):
            for query in (0,7):
                pref=np.array([[bias+query+2,bias-query-2],[-bias+query-2,-bias-query+2.]])
                signed=pref*np.array([[1,-1],[-1,1]])
                self.assertEqual(signed.mean(),2.)
    def test_empty_archive_holds_and_keeps_unavailable_gates(self):
        with tempfile.TemporaryDirectory() as t:r=a.analyze(Path(t))
        self.assertEqual(r["decision"],"HOLD")
        self.assertEqual(r["gates"]["B/crossed/32/competing/unrestricted"],"BLOCKED")
    def test_batches_preserve_prompt_length_and_order_within_group(self):
        jobs=[dict(id=i,ids=[1]*(i%3+1)) for i in range(160)]
        bs=list(n.groups(jobs))
        self.assertEqual(sorted(r["id"] for b in bs for r in b),list(range(160)))
        self.assertTrue(all(len({len(x["ids"]) for x in b})==1 and len(b)<=24 for b in bs))
