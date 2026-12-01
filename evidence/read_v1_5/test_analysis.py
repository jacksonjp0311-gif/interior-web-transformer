"""Prescoring mathematical, intervention and pairing fixtures. No model calls."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import unittest
import numpy as np

sp=importlib.util.spec_from_file_location("read_stats_fixture",Path(__file__).with_name("analyze.py"))
s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)


def score(index,cues,start=0,full=False):
    v=[0.0]*32
    if index is not None:v[index]=1
    out=dict(a=v[cues[0]],b=v[cues[1]],c=start+int(np.argmax(v)),scores=v)
    if full:out.update(v=34567,logsumexp=float(np.logaddexp.reduce(v))+1.)
    return out


def make_geom():
    return dict(content_norm=2.,routing_norm=1.,delta_mix_norm=1.,mix_cross_dot=-2.,mix_max_abs_error=0.,
                projected_content_norm=3.,projected_routing_norm=4.,delta_projected_norm=5.,
                projected_cross_dot=0.,projected_max_abs_error=0.)


def create_panel(positive=False):
    inp=[];rows=[]
    for rep in s.REPS:
        for j in range(16):
            for d in (("familiar",) if positive else s.DOMAINS):
                start=0 if d=="familiar" else 32000+32*(rep=="B")
                for lane in (0,1):
                    n=len(rows);k=2*j+lane;cues=(2*j,2*j+1)
                    base=dict(trial_id=n,donor_trial_id=n^1,lane=lane,replicate=rep,domain=d,
                              context_id=j,cue_id=start+k)
                    inp.append(base)
                    def arms(full):
                        return dict(own=score(k,cues,start,full),swapped=score(k^1,cues,start,full),
                                    zero=score(None,cues,start,full))
                    if positive:
                        rows.append(dict(base,scores=arms(False)));continue
                    f=arms(False);g=arms(True)
                    feat=dict(f,D=1.,norm=2.,control_norms={"own":2.,"swapped":2.,"zero":0.})
                    dl={k:dict(bank=feat,native=g,intact=g["own"]) for k in s.DELAY}
                    row=dict(base,stages=dict.fromkeys(s.STAGES,feat),
                             components=dict.fromkeys(("routing","content"),feat),
                             intervention_stages=dict.fromkeys(s.VARIANTS,feat),native=dict.fromkeys(s.VARIANTS,g),
                             geometry=dict(donor=make_geom(),zero=make_geom()),delays=dl,
                             intact=g["own"],reset=g["zero"])
                    # Recipient-aware oracle own/donor distances may differ within a twin.
                    row["intervention_stages"]["oracle_raw"]=dict(feat,D=1+2*lane)
                    rows.append(row)
    return rows,inp


class AnalysisTests(unittest.TestCase):
    def test_stable_logloss(self):
        a=np.arange(32,dtype=float)*20+1000
        self.assertAlmostEqual(s.cross_entropy(a,31),s.cross_entropy(a-2000,31))
        self.assertAlmostEqual(s.cross_entropy(np.zeros(32),0),math.log(32))
        self.assertGreater(s.cross_entropy(a,0),600)
        with self.assertRaises(ValueError):s.cross_entropy([0]*31,0)

    def test_fano_limits(self):
        self.assertAlmostEqual(s.fano(1.),5.)
        self.assertAlmostEqual(s.fano(1/32),0.)
        self.assertAlmostEqual(s.fano(0),5-math.log2(31))
        self.assertGreater(s.fano(.75),s.fano(.5))

    def test_full_and_restricted(self):
        rec=score(1,(0,1),0,True)
        z=s.lane(rec,1,0,False,list(range(32)),True)
        self.assertEqual((z["c"],z["v"],z["two"]),(1.,0.,1.))
        self.assertAlmostEqual(z["full_ce"]-z["ce"],1.)
        self.assertEqual(s.lane(score(None,(0,1)),0,1,True,list(range(32)),False)["two"],.5)

    def test_geometry_alignment_and_cancellation(self):
        rows=[dict(geometry=dict(donor=make_geom(),zero=make_geom()))]*2
        u={};s.geometry(u,"familiar",rows)
        g={r:{i:u for i in range(16)} for r in s.REPS}
        report=s.extra(g,31)["A"]["geometry_ratios"]
        for field,value in (("alignment",-1.),("cancellation",2/3),("projected_alignment",0.)):
            self.assertAlmostEqual(report["familiar/geometry/donor/"+field]["value"],value)
        self.assertAlmostEqual(u["familiar/geometry/donor/projected_cancellation_num"],2.)

    def test_bootstrap_entropy_is_not_uniform(self):
        rows,inp=create_panel(True)
        groups=s.units(rows,inp,True)
        rep=s.extra(groups,400)["A"]["bounds"]["ridge/own"]
        self.assertAlmostEqual(rep["fano_bits"]["value"],5.)
        self.assertAlmostEqual(rep["fano_bits"]["ci95"][1],5.)
        self.assertLess(rep["fano_bits"]["empirical_resample_ci95"][1],5.)
        self.assertAlmostEqual(rep["logloss_bits"]["value"],5-s.cross_entropy(rows[0]["scores"]["own"]["scores"],0)/np.log(2))

    def test_matched_scoring_and_oracle_distances(self):
        rows,inp=create_panel()
        units=s.units(rows,inp)
        u=units["A"][0]
        self.assertEqual(u["unseen/intervention_stages/oracle_raw/D"],2.)
        self.assertEqual(u["familiar/intervention_stages/oracle_raw/relative_D"],1.)
        self.assertEqual(u["unseen/stages/pre/own-swapped/M"],2.)
        self.assertEqual(u["unseen/native/ordinary_raw/own-swapped/true_logit"],1.)
        self.assertEqual(u["familiar/geometry/donor/cancellation_den"],3.)
        self.assertEqual(u["unseen/vs_ordinary/native/patch_matched/v"],0.)
        self.assertEqual(u["unseen/delay_delta/frozen2-update2/native/v"],0.)
        fam={"writer":s.prior.family(units,16,9)}
        tests,diag=s.gates(fam)
        self.assertEqual(tests["reader_rescue/unseen/patch_matched"]["status"],"BLOCKED")
        self.assertEqual(tests["native_bank/unseen/patch_matched/v"]["status"],"FAIL")
        self.assertIsNone(diag["familiar"]["earliest_replicated_drop"])

    def test_rejects_bad_donor_or_unsealed_id(self):
        rows,inp=create_panel(True)
        rows[1]["scores"]["swapped"]=rows[1]["scores"]["own"]
        with self.assertRaises(ValueError):s.units(rows,inp,True)
        rows,inp=create_panel(True)
        with self.assertRaises(ValueError):s.units(rows[:-1],inp,True)

    def test_excludes_label_dependent_oracle_bounds(self):
        vals={f"dom/native/{m}/own/{k}":v for m in ("oracle_raw","ordinary_raw")
              for k,v in (("ce",0.5),("c",1.))}
        groups={r:{j:vals for j in range(16)} for r in s.REPS}
        result=s.extra(groups,19)["pooled"]["bounds"]
        self.assertEqual(set(result),{"dom/native/ordinary_raw/own"})


if __name__=="__main__":unittest.main()
