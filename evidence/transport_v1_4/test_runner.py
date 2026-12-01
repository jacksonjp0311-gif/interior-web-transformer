"""Small synthetic fixtures for the frozen history and matched query orchestrator."""
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE=Path(__file__).resolve().parent
r=load("transport_campaign_fixture",HERE/"run.py")
old=load("transport_tiny_writer",HERE.parent/"qualification_v1_2"/"test_writer.py")
torch=r.torch


def lanes():
    return [dict(trial_id=i, donor_trial_id=i^1, lane=i%2, replicate="A", context_id=0, domain=d,
                 cue_id=cue,history=[90,100,cue,91],query=[100])
            for i,(d,cue) in enumerate((("familiar",3),("familiar",2),("unseen",32771),("unseen",32770)))]


def fixture_history(web,ids):
    values=torch.nn.functional.one_hot(ids[:,2]%32,num_classes=32).float()
    return {s:values for s in r.HISTORY},values[:,None,:],[{} for _ in ids]


class FixtureQueries:
    def capture(self,web,banks,interventions=None):
        x=banks[:,0,:]
        full=torch.zeros((len(x),32832))
        for start in (0,32768,32800):
            full[:,start:start+32]=x
        return dict(post={s:x for s in r.SITES},injection={s:x/10 for s in r.SITES},z=x,logits=full)

    @staticmethod
    def tensors(n):
        return {s:{k:torch.zeros((n,32)) for k in ("clamp_delta","pred_delta","natural_delta")} for s in r.SITES}

    def fit(self,web,zero,posts,banks,center_posts):
        for s in r.SITES:
            assert posts[s].shape==(128,32)
            assert center_posts[s].shape==(2,32)
        assert banks.shape==(2,1,32)
        return {s:(torch.eye(32)[:4],torch.eye(32)[:4]) for s in r.SITES},[]

    def validation(self,web,banks,captured,z,models,starts):
        assert len(starts)==len(banks)==4
        return self.tensors(len(banks))

    def evaluate(self,web,banks,captured,z,models,starts):
        owned=dict(restricted_logits=captured["z"],full_winner=captured["logits"].argmax(1))
        empty=dict(restricted_logits=z["z"].expand(len(banks),-1),full_winner=z["logits"].argmax(1).expand(len(banks)))
        records=self.tensors(len(banks))
        for site in r.SITES:
            records[site].update(ordinary=owned,jacobian=owned,ordinary_zero=empty,jacobian_zero=empty)
        return dict(sites=records,native=owned,native_zero=empty)


class Tests(unittest.TestCase):
    def test_history_reproduces_first_direction_and_path_accounting(self):
        tokens=torch.tensor([[0,1,0,0],[1,1,2,2]])
        web=old.TinyWeb()
        with torch.inference_mode():
            hs,b,traces=r.history(web,tokens)
            old_obs,_=r.prior.observe_history(web,tokens)
        torch.testing.assert_close(hs["first"],old_obs["pooled_direction"],rtol=0,atol=0)
        torch.testing.assert_close(b.flatten(1),old_obs["commit"],rtol=0,atol=0)
        for i,trace in enumerate(traces):
            for j in range(1,6):
                t=trace[str(j)]
                self.assertEqual(t["local_recurrence_max_abs"],0)
                self.assertEqual(t["path_recurrence_max_abs"],0)
                self.assertAlmostEqual(t["first_contribution_norm"],trace["1"]["first_contribution_norm"]*.9**(j-1),places=6)
                self.assertAlmostEqual(hs[f"bank{j}"][i].norm().item(),1,places=6)

    def test_corrupt_intermediate_bank_rejected_and_hooks_removed(self):
        web=old.TinyWeb()
        web.splices[2].corrupt=True
        with self.assertRaisesRegex(ValueError,"recurrence mismatch"):
            r.history(web,torch.tensor([[0,1,0,0],[1,1,2,2]]))
        self.assertFalse(any(m._forward_hooks for m in web.modules()))

    def test_invalid_query_or_crossed_donor_rejected(self):
        rows=lanes()
        rows[1]["query"]=[101]
        with self.assertRaisesRegex(ValueError,"fixed-query"):
            r.Choices(rows)
        rows=lanes()
        rows[0]["donor_trial_id"]=2
        with self.assertRaisesRegex(ValueError,"fixed-query"):
            r.Choices(rows)

    def test_enrolled_zero_is_query_specific_when_feature_exists(self):
        pair=r.Choices(lanes())
        unit=torch.eye(32,dtype=torch.float64)
        readers={(g,"inj1"):(torch.zeros(32),unit,1.) for g in pair.groups}
        out=r.score_reader(unit[[3,2,3,2]],unit[6:7],"inj1",readers,pair)
        self.assertEqual([x["own"]["c"] for x in out],[3,2,32771,32770])
        self.assertEqual([x["zero"]["c"] for x in out],[6,6,32774,32774])
        self.assertEqual(out[0]["swapped"],out[1]["own"])
        self.assertEqual(out[0]["D"],out[1]["D"])

    def test_full_and_restricted_winners_and_twin_order(self):
        choices=r.Choices(lanes())
        logits=torch.zeros((4,32832)); logits[:,19]=9
        logits[:,[3,32770]]=4
        scored=r.full_raw(logits,choices)
        self.assertEqual([r["c"] for r in scored],[19,19,32770,32770])
        self.assertEqual([r["v"] for r in scored],[19]*4)
        self.assertEqual([scored[2]["a"],scored[2]["b"]],[0.,4.])
        self.assertEqual(scored[2]["scores"][2],4.)

    def test_singleton_vs_repeated_zero_null(self):
        web=SimpleNamespace(initial_packets=torch.zeros((1,32)))
        trans=FixtureQueries()
        control=r.zero_batch_control(web,trans.capture(web,web.initial_packets[None]),trans)
        self.assertEqual(control["full_max_abs"],0)
        self.assertEqual(control["full_winner_agreement_count"],32)
        self.assertTrue(all(v["winner_agreement_count"]==32 for v in control["candidates"].values()))

    def test_end_to_end_reference_seal_and_matching_without_model(self):
        refs=[dict(replicate=rep,domain=domain,ref_id=j,role="prototype" if j<2 else "calibration",
                   cue_id=start+i,history=[j,100,start+i,85])
              for (rep,domain),start in r.START.items() for j in range(3) for i in range(32)]
        web=SimpleNamespace(initial_packets=torch.zeros((1,32)),reset_state=lambda:None)
        panel=dict(references=refs,keyed=lanes())
        small=torch.zeros((1,32832))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def observe(net,tokens):
                if tokens[0,0]==90:
                    self.assertTrue((root/"calibration.json").is_file())
                return fixture_history(net,tokens)
            with ExitStack() as stack:
                stack.enter_context(patch.object(r,"history",side_effect=observe))
                stack.enter_context(patch.object(r.v1,"report"))
                stack.enter_context(patch.object(r.v1,"raw_last",side_effect=lambda b,t:small.expand(len(t),-1)))
                r.run_keyed(None,web,panel,"fixture",root,FixtureQueries())
            cal=json.loads((root/"calibration.json").read_bytes())
            self.assertEqual(len(cal["readers"]),48)
            self.assertEqual(len(cal["validation"]),16)
            self.assertEqual([x["replicate"] for x in cal["transport"]],["A","B"])
            rows=[json.loads(l) for l in (root/"writer_predictions.jsonl").read_bytes().splitlines()]
            self.assertEqual(len(rows),4)
            for i,row in enumerate(rows):
                self.assertEqual(set(row["stages"]),set(r.STAGES))
                self.assertEqual(set(row["fidelity"]),{"1","3","5"})
                for meth, arms in row["lenses"].items():
                    self.assertEqual(arms["own"]["c"],row["cue_id"])
                    self.assertEqual(arms["swapped"],rows[i^1]["lenses"][meth]["own"])
                    self.assertEqual(len(arms["own"]["scores"]),32)

if __name__=="__main__":
    unittest.main()
