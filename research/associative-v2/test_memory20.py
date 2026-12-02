"""Model-free tensor, optimizer and transfer-control regression tests."""
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

import fit20
from memory20 import Memory, KINDS, bounded_update, write_features, features


class AlgebraTests(unittest.TestCase):
    def test_addressed_error_and_orthogonal_overlap_interference(self):
        for rho in (0.,.35,1.):
            k=torch.tensor([[1.,0.]])
            j=torch.tensor([[rho,(1-rho**2)**.5]])
            v=torch.tensor([[1.,2.,-.5]])
            S=torch.tensor([[[.4,.8],[.1,-.2],[-.1,.3]]])
            read=lambda M,u:torch.bmm(M,u.unsqueeze(2)).squeeze(2)
            err=v-read(S,k)
            for beta in (0.,.2,1.):
                updated=bounded_update(S,k,v,torch.tensor([beta]),100.)
                torch.testing.assert_close(v-read(updated,k),(1-beta)*err,atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(read(updated,j)-read(S,j),beta*rho*err,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(read(bounded_update(S,k,v,torch.tensor([1.]),100.),k),v)

    def test_exact_two_bindings_and_crossed_additive_control(self):
        keys=torch.eye(2);values=torch.tensor([[2.,3.],[-1.,4.]])
        def store(order):
            s=torch.zeros(1,2,2)
            for j,i in enumerate(order):
                s=bounded_update(s,keys[j:j+1],values[i:i+1],torch.ones(1),100,additive=True)
            return s[0]
        A=store([0,1]);C=store([1,0])
        torch.testing.assert_close(A-C,torch.outer(values[0]-values[1],keys[0]-keys[1]))
        torch.testing.assert_close((A@keys.T).T,values)

    def test_caps_zero_and_no_cross_stream_leak(self):
        for kind in KINDS:
            model=Memory(16,kind,201,8,4); empty=model.initial(2)
            key=torch.randn(2,16); val=torch.randn(2,16); z=torch.randn(2,16)
            torch.testing.assert_close(model.query(empty,key,z),z,rtol=0,atol=0)
            huge=bounded_update(empty,model.address(key),val*100,torch.ones(2),2.)
            self.assertTrue(bool(torch.all(huge.flatten(1).norm(dim=1)<=2.000001)))
            s=model.write(empty,key,val,z)
            out=model.query(s,key,z)
            self.assertTrue(bool(torch.all((out-z).norm(dim=1)<=2*z.norm(dim=1)+1e-6)))
            torch.testing.assert_close(s[:1],model.write(empty[:1],key[:1],val[:1],z[:1]))
            torch.testing.assert_close(out[1:],model.query(s[1:],key[1:],z[1:]))
            torch.testing.assert_close(empty,torch.zeros_like(empty))

    def test_roundtrip_uses_no_labels_or_tensors_other_than_matrix_for_history(self):
        net=Memory(8,"ungated-write",202,4,2)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"fit.pt"; net.save(path); replay=Memory.load(path)
            v=torch.randn(1,8);S=net.write(net.initial(1),v,v,v)
            torch.testing.assert_close(net.query(S,v,v),replay.query(S,v,v),rtol=0,atol=0)
            with self.assertRaises(FileExistsError):net.save(path)
            self.assertEqual(2048*64*torch.tensor(0.).element_size(),524288)


class ToyRuntime:
    """Shared synthetic float vocabulary basis. The native teacher is fixture-only."""
    def __init__(self):
        self.w=torch.nn.Parameter(torch.eye(32),requires_grad=False)
        self.lex_calls=0
        self.full_calls=0

    def features(self,seqs):
        self.full_calls+=1
        out=[]
        for seq in seqs:
            emb=F.one_hot(torch.tensor(seq),32).float()
            out.append(SimpleNamespace(anchored=emb,last=F.one_hot(torch.tensor(0),32).float(),ids=seq))
        return out

    def lexical(self,seqs):
        self.lex_calls+=1
        return [(F.one_hot(torch.tensor(c[min(1,len(c)-1)]),32).float(),
                 F.one_hot(torch.tensor(c[-1]),32).float()) for c in seqs]

    def head(self,z):
        return 10*z@self.w.T

    def native(self,seqs):
        result=[]
        for seq in seqs:
            # Fixtures use three-token facts and two-token question suffixes.
            history=seq[:-2]
            key=seq[-1]
            facts={history[i+1]:history[i+2] for i in range(0,len(history),3)}
            result.append(10*F.one_hot(torch.tensor(facts.get(key,0)),32).float())
        return torch.stack(result)


def fixture():
    groups=[]
    for group in range(3):
        keys=[1,2,3,4];v=[6+i+4*group for i in range(4)]
        g={"group":group,"values":v,"order":([1,0,3,2] if group%2 else [0,1,2,3]),
           "candidates":list(range(32)),"facts":{},"questions":[[27,k] for k in keys],
           "unrelated":[[26,20,24]]*32,"competing":[[27,21,23]]*32}
        for a in (0,1):
            g["facts"][str(a)]=[[27,k,fit20.true_value(g,a,q)] for q,k in enumerate(keys)]
        groups.append(g)
    return {"groups":groups,"language":[{"ids":[8,9,10]}]*8}


class DevelopmentTests(unittest.TestCase):
    def test_structural_keys_match_without_full_store_forward(self):
        rt=ToyRuntime();w=write_features(rt,[[27,4,11]]);r=features(rt,[[27,4]])
        torch.testing.assert_close(w.key,r.key);self.assertEqual((rt.lex_calls,rt.full_calls),(1,1))
        self.assertEqual(int(w.value.argmax()),11)

    def test_every_completed_schedule_trains_interference_and_prior_tiers(self):
        for single in (False,True):
            for crossed in (False,True):
                tiers=[fit20.schedule_tier(i,single,crossed) for i in range(1,65)]
                self.assertEqual(tiers[:32],["single"]*32)
                self.assertTrue({"single","crossed","retention"}.issubset(tiers))
                if not single:self.assertIn("single",tiers[32:])

    def test_fit_freezes_best_pair_and_records_development_failure(self):
        rt=ToyRuntime();train=dict(fixture(),split="train")
        dev={"split":"dev","groups":[{"values":[27,28,29,30]}],"language":train["language"]}
        seen=[]
        def checkpoint_evaluation(runtime,models,book,emit,*,fact_count,tag,**kwargs):
            seen.append((tag,fact_count,len(models)))
            return {"cells":{n:{"initial_pass":True,"full_pass":True,
                                "mean_own_nll":1. if n.startswith("delta-gated") else 2.}
                             for n in models}}
        def language(runtime,models,*args,**kwargs):
            return {n:{"pass":False} for n in models}
        with TemporaryDirectory() as tmp, patch("fit20.optimize_one",return_value={"fixture":True}), \
             patch("qualify20.evaluate",side_effect=checkpoint_evaluation),patch("qualify20.language_test",side_effect=language):
            folder=Path(tmp); selection=fit20.fit(rt,train,dev,folder,time.monotonic()+300)
            self.assertEqual((selection["ready_for_seal"],selection["initial_eligible"],selection["status"]),
                             (True,False,"HOLD"))
            self.assertEqual(selection["selected_kind"],"delta-gated")
            self.assertEqual(len((folder/"training.jsonl").read_text().splitlines()),512)
            for s in (201,202):
                row=selection["checkpoints"][str(s)]
                self.assertEqual(fit20.fingerprint(folder/row["file"]),row["sha256"])
                self.assertEqual(Memory.load(folder/row["file"]).seed,s)
        self.assertEqual(seen,[("step0",1,8),("step32",1,8),("step48",2,8),
                               ("step64",1,8),("step64",2,8)])

    def test_actual_donor_uses_same_target_and_full_vocab_training_updates(self):
        for tier,step in (("single",1),("crossed",37),("retention",56)):
            rt=ToyRuntime();cache=fit20.TrainingCache(rt);book=fixture()
            model=Memory(32,"delta-gated",201,key_dim=16,rank=4)
            before={n:p.detach().clone() for n,p in model.named_parameters()}
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            event=fit20.optimize_one(model,opt,cache,book,step,tier)
            self.assertEqual(set(event["terms"]),set(fit20.TERMS));self.assertGreater(event["gradient_norm_before_clipping"],0)
            self.assertIsNone(rt.w.grad)
            self.assertTrue(any(not torch.equal(before[n],p) for n,p in model.named_parameters()))
            by={(o["group"],o["assignment"],o["query"]):o for o in event["observations"]}
            for (g,a,q),row in by.items():
                alt=by[g,1-a,q];tab=row["candidates"]
                self.assertEqual(row["target"],fit20.true_value(book["groups"][g],a,q))
                torch.testing.assert_close(torch.tensor(row["donor_candidate_logits"]),torch.tensor(alt["own_candidate_logits"]))
                logits=row["donor_candidate_logits"]
                self.assertAlmostEqual(row["fixed_donor_margin"],logits[tab.index(row["target"])]-logits[tab.index(row["foil"])],places=5)
            ce=sum(x["own_log_partition"]-x["own_candidate_logits"][x["candidates"].index(x["target"])]
                   for x in by.values())/len(by)
            self.assertAlmostEqual(event["terms"]["ce"],ce,places=5)
            self.assertLessEqual(event["maximum_state_frobenius"],model.cap+1e-5)
            if tier=="retention":self.assertGreater(event["delay"],0)
