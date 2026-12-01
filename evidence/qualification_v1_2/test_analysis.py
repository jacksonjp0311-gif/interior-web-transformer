"""Tests for score orientation, clustering, exclusions, and independent decisions."""
import unittest

from analyze import STAGES, family, gates, mqar_units, outcomes, writer_units


class AnalysisTests(unittest.TestCase):
    def test_ties_and_orientation(self):
        x={"a":2.,"b":0.,"c":11,"v":200}
        y={"a":1.,"b":1.,"c":11,"v":12}
        self.assertEqual(outcomes(x,y,11,12),{"M":1.,"two":.75,"c":.5,"v":.5})
        self.assertEqual(outcomes(y,x,11,12)["M"],-1.)
        self.assertEqual(outcomes(x,x,11,12)["two"],.5)

    def test_stratified_draws(self):
        data={"A":{0:{"delta":1.},1:{"delta":1.}},"B":{0:{"delta":-1.},1:{"delta":-1.}}}
        result=family(data,2,100)
        self.assertEqual(result["pooled"]["metrics"]["delta"]["ci95"],[0.,0.])
        self.assertEqual(result["A"]["metrics"]["delta"]["ci95"],[1.,1.])

    def test_mqar_targets_and_memory(self):
        cases=[dict(replicate="A",context_id=0,fact_count=2,labels=[-100]*4+[40,41])]
        rows=[]
        for delay in (0,1):
            for i,t in enumerate((40,41),4):
                arms={k:dict(c=t,v=t) for k in ("web16","web64","reset","intact","dictionary")}
                rows.append(dict(replicate="A",context_id=0,facts=2,delay=delay,position=i,target=t,
                                 arms=arms,boundary_bytes={"web16":131072,"web64":524288,"intact":32+16*delay}))
        stats=mqar_units(rows,cases,2)["A"][0]
        self.assertEqual(stats["d1/dictionary/v"],1.)
        self.assertEqual(stats["d0/web16-reset/c"],0.)
        with self.assertRaises(ValueError):
            mqar_units(rows+rows[:1],cases,2)

    def test_independent_gate_and_blocked_claims(self):
        names={"web-reset/nll","web-intact/nll","web-reset/acc","web-intact/acc",
               "web/reset/log_time_ratio","web/intact/log_time_ratio"}
        values={k:dict(mean=0.,ci95=[0.,0.]) for k in names}
        values.update({"web/boundary_bytes":{"mean":524288},"intact/boundary_bytes":{"mean":32}})
        checks,first=gates({"utility":{r:{"metrics":values} for r in ("A","B")}})
        self.assertEqual(checks["language_quality/reset"]["status"],"PASS")
        self.assertEqual(checks["language_latency/intact"]["status"],"PASS")
        self.assertEqual(checks["language_carry_bytes"]["status"],"FAIL")
        self.assertEqual(checks["native_transfer"]["status"],"BLOCKED")
        self.assertEqual(first["unseen"],"s1_input")

    def test_writer_transitions_and_shared_context_contrast(self):
        inputs=[]
        saved=[]
        for dom,base in (("familiar",0),("unseen",4096)):
            first=len(inputs)
            controls=[{"a":2.,"b":0.,"c":base},{"a":0.,"b":2.,"c":base+1}]
            zero={"a":1.,"b":1.,"c":base}
            for lane in range(2):
                info=dict(trial_id=first+lane, donor_trial_id=first+1-lane, lane=lane,domain=dom,
                          context_id=0,replicate="A",cue_id=base+lane)
                inputs.append(info)
                c={"own":controls[lane],"swapped":controls[1-lane],"zero":zero}
                absent={k:zero for k in c}
                stages={s:dict(D=1.,**(c if s=="s1_input" else absent)) for s in STAGES}
                n={name:dict(c[name] if name in c else zero,v=5000)
                   for name in ("own","swapped","zero","reset","intact")}
                saved.append(dict(info,stages=stages,transfer=c,native=n))
        one=writer_units(saved,inputs)["A"][0]
        self.assertEqual(one["familiar/s1_input-s1_deposit/two"],.5)
        self.assertEqual(one["unseen/s1_input/own-swapped/M"],4.)
        self.assertEqual(one["familiar-unseen/s1_input/two"],0.)
        with self.assertRaises(ValueError):
            writer_units(saved[:-1],inputs)


if __name__=="__main__":
    unittest.main()
