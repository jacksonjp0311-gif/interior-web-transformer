"""Small deterministic CPU fixtures. No checkpoint, external files or model inference."""
from copy import deepcopy
import unittest

import numpy as np
import torch

import qualification21 as q
import verify21 as v


class NativeScores(unittest.TestCase):
    def test_unrestricted_outside_candidate_and_tie(self):
        z=torch.full((41,),-3.); z[40]=5; z[7]=z[5]=4
        candidates=list(reversed(range(32)))
        s=q.native_score(z,candidates,7)
        self.assertEqual((s["winner"],s["rank"],s["rival"],s["restricted_winner"]),(40,3,40,7))
        m=v.check_score(s,7,5,candidates)
        self.assertEqual(m["full_margin"],-1)
        self.assertEqual(m["cue_margin"],0)
        tampered={**s,"rank":1}
        with self.assertRaises(ValueError):
            v.check_score(tampered,7,5,candidates)
        z[40]=-5
        s=q.native_score(z,candidates,5)
        self.assertEqual((s["winner"],s["rank"],s["rival"],s["full_margin"]),(5,1,7,0.))
        v.check_score(s,5,7,candidates)

    def test_independent_statistics(self):
        for vals in ([0,1,0,1],[.3,-1,.05],[1.2]*24):
            v.same(q.paired(vals),v.interval(vals),"cluster bootstrap")

    def test_cap_trace_recount_includes_only_later_writes(self):
        row={"facts":2,"delay":2,"query":1,"writer":"additive64","state_bytes":524288,
             "storage":{"cap_product_applicable":True,"fact_step":1,"alphas":[.2,.3,.5,.25],"local_scales":[1]*4,"betas":[1]*4,
                        "abs_overlap_query":[1,0,.5,.2],"later_abs_overlap_target_key":[.2,.1],
                        "later_log_cap_product":float(np.log(.125)),"cap_product":.125,"read_norm":3.,
                        "state_norm":4.,"read_anchor_cosine":.8}}
        v.check_storage(row,{"order":[0,1]})
        row["storage"]["cap_product"]*=.3
        with self.assertRaises(ValueError):
            v.check_storage(row,{"order":[0,1]})


def crossed_rows():
    cs=list(range(32))
    out=[]
    for g in range(3):
        for a in (0,1):
            for key in (0,1):
                y,f=(1,2) if key==a else (2,1)
                correct=torch.zeros(40);correct[y]=4
                swapped=torch.zeros(40);swapped[f]=4
                if g==2 and key==1:
                    correct[39]=swapped[39]=5
                zero=torch.zeros(40)
                row={"group":g,"assignment":a,"query":key,"facts":2,"target":y,"foil":f,
                     "v0":1,"v1":2,"candidates":cs,"scores":{k:q.native_score(z,cs,y) for k,z in
                     (("correct",correct),("swapped",swapped),("zero",zero),("none",zero))}}
                out.append(row)
    return out


class PairedQualification(unittest.TestCase):
    def test_reciprocal_definition_and_recount(self):
        rows=crossed_rows()
        observed=q.summarize(rows)
        self.assertAlmostEqual(observed["own_full"]["mean"],10/12)
        self.assertAlmostEqual(observed["joint"]["mean"],2/3)
        self.assertEqual(observed["D"]["mean"],4.)
        lanes={}
        for r in rows:
            ms={b:v.check_score(s,r["target"],r["foil"],r["candidates"]) for b,s in r["scores"].items()}
            lanes[r["group"],r["assignment"],r["query"]]=v.compact(r,ms)
        v.same(observed,v.rebuild_cell(lanes),"crossed fixture")
        t=lanes[0,0,0]
        lanes[0,0,0]=(t[0],t[1],t[2],("wrong donor",0,0))
        with self.assertRaisesRegex(ValueError,"Swapped"):
            v.rebuild_cell(lanes)

    def test_delayed_floor_and_binding_gates_are_independent(self):
        raw=crossed_rows()
        c=q.summarize(raw)
        c["joint"]={"mean":1.,"ci95":[1.,1.]}
        panel={"cells":{}, "language":{"selected.201":{"pass":True}}}
        for facts in (1,2):
            for delay in q.DELAYS:
                for noise in (("immediate",) if not delay else ("unrelated","competing")):
                    panel["cells"][q.cell_id(facts,delay,noise)]={"selected.201":deepcopy(c)}
        self.assertTrue(q.evaluate_gates(panel,201)["pass"])
        late=panel["cells"]["2/32/competing"]["selected.201"]
        late["own_full"]={"mean":.64,"ci95":[.60,.69]};late["group_full"]=[.64]*3
        late["joint"]["mean"]=.73
        gate=q.evaluate_gates(panel,201)
        self.assertFalse(gate["pass"])
        gate=gate["cells"]["2/32/competing"]
        self.assertFalse(gate["binding_pass"])
        self.assertFalse(gate["accuracy_pass"])
        self.assertFalse(gate["retention_pass"])

    def test_model_fingerprint_binds_writer_and_weights(self):
        from memory21 import Memory
        from memory20 import Memory as Old
        old=Old(32,"additive-gated",201,rank=4)
        a=Memory.from_v20(old,"additive64","original")
        b=Memory.from_v20(old,"additive64","original")
        self.assertEqual(q.model_fingerprint(a),q.model_fingerprint(b))
        with torch.no_grad():
            b.gain.add_(.1)
        self.assertNotEqual(q.model_fingerprint(a),q.model_fingerprint(b))


if __name__=="__main__":
    unittest.main()
