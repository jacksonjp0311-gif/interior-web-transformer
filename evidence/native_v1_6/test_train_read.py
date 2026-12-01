"""Small frozen CPU fixtures. No GGUF, archived predictions or evaluation streams."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch


HERE=Path(__file__).resolve().parent


def local(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train=local("read_train_fixture",HERE/"train_read.py")
api=train.api
old=local("first_splice_tiny_net",HERE.parent/"read_v1_5"/"test_channel.py")


class Tiny(old.TinyWeb):
    def __init__(self):
        super().__init__()
        self.initial_packets=torch.full((4,5),.001)
        self.last_input=None

    def reset_state(self):
        self.packet_state=None

    def forward(self,input_ids):
        self.last_input=input_ids.clone()
        h=self.base.embedding(input_ids).cumsum(1)
        if self.packet_state is None: self.packet_state=self.initial_packets.expand(len(h),-1,-1)
        p=self.packet_state[:,None].expand(-1,h.size(1),-1,-1)
        for s in self.splices: h,p,_=s(h,p)
        self.packet_state=p[:,-1].clone()
        return self.base.W(h)


def material(offset):
    rows=[]
    for i in range(16):
        c=i+offset
        ctx=i//2
        rows.append(dict(context_id=ctx,trial_id=i,lane=i%2,cue_id=c,candidates=list(range(32)),query=[100],
                         history=[40+(offset//16)*8+ctx,100,c]))
    return rows


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(872)
        self.web=Tiny().eval().requires_grad_(False)
        self.left=torch.eye(5)[:4]
        self.reg=api.ReadAdapter("regularized",self.left,self.left,torch.zeros(4,4))
        self.id=api.ReadAdapter("identity",self.left,self.left,torch.zeros(4,4))
        self.banks=torch.randn(2,4,5)
        self.query=torch.tensor([[100],[101]])
        self.lang=[dict(trial_id=i,tokens=[80+i,3,90],split=2) for i in range(4)]

    def test_identity_and_zero_correction_preserve_orientation(self):
        mix=torch.tensor([[1.,2.,3.,4.,5.]])
        original=mix.flip(-1)
        torch.testing.assert_close(self.id.project(mix,original),mix)
        torch.testing.assert_close(self.reg.project(mix,original),original)
        theta=torch.zeros(4,4)
        theta[2,1]=.5
        torch.testing.assert_close(self.id.coefficients(theta).project(mix,original),torch.tensor([[1.,2.,4.,4.,5.]]))
        a,b=api.native_ensemble(self.web,[None,self.reg],self.banks,self.query)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        self.assertIsNone(self.web.packet_state)
        self.assertFalse(any(m._forward_hooks for m in self.web.modules()))

    def test_final_position_only_and_failure_cleanup(self):
        tokens=torch.tensor([[3,9,100],[4,5,101]])
        recorded=[]
        # Capture native round-trip; earlier token states must stay original under same input.
        hook=self.web.splices[0].register_forward_hook(lambda _,args,out:recorded.append(out[0].clone()))
        try:
            api.native_sequence(self.web,None,self.banks,tokens)
            api.native_sequence(self.web,self.id,self.banks,tokens)
        finally: hook.remove()
        torch.testing.assert_close(recorded[0][:,:-1],recorded[1][:,:-1],atol=0,rtol=0)
        self.assertFalse(torch.equal(recorded[0][:,-1],recorded[1][:,-1]))
        with self.assertRaisesRegex(ValueError,"one-token"):
            api.native_query(self.web,self.reg,self.banks,tokens)
        broken=api.ReadAdapter("identity",torch.eye(4),torch.eye(4),torch.zeros(4,4))
        with self.assertRaisesRegex(ValueError,"feature"): api.native_query(self.web,broken,self.banks,self.query)
        self.assertIsNone(self.web.packet_state)
        self.assertFalse(any(m._forward_hooks for m in self.web.modules()))

    def test_split_leakage_and_no_selection_tuning(self):
        a,b=material(0),material(16)
        self.assertEqual([len(s) for s in train.split_guard(a,b,self.lang)],[16,16])
        adv=deepcopy(b)
        for row,original in zip(adv,a,strict=True): row["history"][0]=original["history"][0]
        with self.assertRaisesRegex(ValueError,"context overlap"): train.split_guard(a,adv,self.lang)
        adv=deepcopy(b)
        for row in adv:
            row["cue_id"]-=16
            row["history"][-1]=row["cue_id"]
        with self.assertRaisesRegex(ValueError,"cue overlap"): train.split_guard(a,adv,self.lang)
        self.assertEqual(train.choose(dict(original=2.,regularized=2.,identity=2.)),"original")
        self.assertEqual(train.choose(dict(original=2.,regularized=1.,identity=1.)),"regularized")

    def test_signed_margin_full_vocabulary_and_language_kl(self):
        rows=material(0)[:2]
        logits=torch.zeros(2,40)
        logits[0,0]=3
        logits[1,1]=1
        logits[:,39]=6
        ce,penalty,e=train.evidence(logits,rows)
        self.assertAlmostEqual(ce,float(torch.nn.functional.cross_entropy(logits.double(),torch.tensor([0,1]))))
        self.assertEqual([r["paired_margin"] for r in e],[2.,2.])
        self.assertTrue(all(r["winner"]==39 and r["candidate_winner"]==r["cue_id"] for r in e))
        self.assertLess(penalty,1.)
        self.assertAlmostEqual(train.language_kl(logits,logits),0.)
        self.assertGreater(train.language_kl(logits,logits.flip(1)),0.)

    def test_complete_bounded_development_keeps_original_weights(self):
        params={k:v.clone() for k,v in self.web.named_parameters()}
        with TemporaryDirectory() as folder:
            choice,receipt,all_models=train.train_select(self.web.base,self.web,material(0),material(16),self.lang,folder)
            p=Path(folder)
            self.assertEqual(set(all_models),set(train.TIE_ORDER))
            self.assertEqual(len((p/"phase_b_updates.jsonl").read_bytes().splitlines()),4)
            self.assertEqual(len((p/"phase_b_training_scores.jsonl").read_bytes().splitlines()),64)
            self.assertEqual(len((p/"phase_b_dev_predictions.jsonl").read_bytes().splitlines()),48)
            selected=api.load_selected(p/"phase_b_selection.json")
            if choice is None: self.assertIsNone(selected)
            else: self.assertEqual(choice.digest(),selected.digest())
            for name in api.NAMES:
                copy=api.load_candidate(p/"private"/(name+".pt"),receipt["trained_sha256"][name])
                self.assertEqual(copy.digest(),all_models[name].digest())
                self.assertLessEqual(float(copy.theta.norm()),train.THETA_CAP+1e-6)
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                api.load_candidate(p/"private"/"regularized.pt","wrong")
            with self.assertRaisesRegex(ValueError,"Fresh"):
                train.train_select(self.web.base,self.web,material(0),material(16),self.lang,folder)
            self.assertEqual(json.loads((p/"phase_b_selection.json").read_text())["selected"],receipt["selected"])
        self.assertTrue(all(torch.equal(params[k],v) and v.grad is None and not v.requires_grad
                            for k,v in self.web.named_parameters()))
        self.assertIsNone(self.web.packet_state)

if __name__=="__main__":
    unittest.main()
