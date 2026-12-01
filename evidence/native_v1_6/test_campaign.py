"""Model-free checks for input separation, cluster inference, and the independent native gates."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import panels
import analyze as a

HERE=Path(__file__).resolve().parent
class Campaign(unittest.TestCase):
    def test_inputs_are_pinned_and_separate(self):
        pins=json.loads((HERE/"manifest_sha256.json").read_bytes())
        regenerated=panels.manifests()
        for name,source in regenerated.items():
            raw=panels.encoded(source)
            self.assertEqual(hashlib.sha256(raw).hexdigest(),pins[name])
            self.assertEqual(raw,(HERE/name).read_bytes())
        splits=[regenerated["development.json"][x] for x in ("train","dev","retention_dev")]
        splits+=list(regenerated["holdout.json"]["replications"].values())
        seen=set(); fillers=set()
        for rows in splits:
            cues=set();context_tokens=set()
            for r in rows:
                book=r["candidates"]
                if isinstance(book[0],int): book=[book]
                self.assertTrue(all(len(set(options))==32 for options in book))
                cues.update(v for options in book for v in options)
                history=r.get("histories",[r.get("history",[])])
                context_tokens.update(t for chunk in history for t in chunk if t not in panels.KEYS and t not in set(r.get("cues",[r.get("cue_id")])))
                delay=[v for chunk in r.get("unrelated",[]) for v in chunk]+[v for chunk in r.get("competing",{}).values() for v in chunk]
                self.assertTrue(set(delay).isdisjoint(cues))
                self.assertEqual(r["donor_trial_id"],r["trial_id"]^1)
            self.assertTrue(seen.isdisjoint(cues))
            self.assertTrue(fillers.isdisjoint(context_tokens))
            seen.update(cues);fillers.update(context_tokens)

    def test_exact_pairing_and_ties(self):
        w=a.weights(6,200)
        self.assertTrue(np.allclose(w.sum(axis=1),1))
        self.assertEqual(a.stat([0]*6,w)["ci95"],[0.,0.])
        targets=list(reversed(range(32))); values=np.zeros(32);values[4]=3
        rec=dict(scores=values.tolist(),c=targets[4],v=73000,logsumexp=8.,true_logit=3.,donor_logit=0.,other_logit=.4)
        row=dict(cue=targets[4],candidates=targets,arms={arm:rec for arm in a.ARMS})
        scored=a.lane(row)
        self.assertEqual((scored["own/c"],scored["own/v"],scored["own-swapped/v"]),(1,0,0))
        self.assertAlmostEqual(scored["own/nll"],5.)
        self.assertGreater(scored["own/nll"],scored["own/ce"])

    def test_native_thresholds_require_both_controls_and_scopes(self):
        w=a.weights(6,200)
        all_hits={k:np.ones(6) for k in ("own/c","own/v","own-swapped/c","own-zero/c","own-swapped/v","own-zero/v")}
        cells={("A",0,"immediate","gated","selected","all"):dict(all_hits)}
        get=lambda:a.evaluate(cells,w,{},{} )["A/native/0/immediate"]["status"]
        self.assertEqual(get(),"PASS")
        cells[next(iter(cells))]["own-zero/v"]=np.zeros(6)
        self.assertEqual(get(),"FAIL")
        self.assertEqual(a.evaluate(cells,w,{},{} )["B/native/0/immediate"]["status"],"INCOMPLETE")
