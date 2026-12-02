"""Tiny CPU fixtures for the conditional v1.9 bridge. None loads Qwen."""
import contextlib
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

import bridge19 as b


class Record:
    def __init__(self,dest=None):
        self.rows=[]
        self.cost=[]
        self.dest=dest
    def emit(self,value):
        self.rows.append(value)
    def count(self,kind,lengths):
        self.cost.append((kind,list(lengths)))


class ToyRuntime:
    """An independently expressed packet read; perturbing the donor changes its actual model output."""
    width=8
    bank_bytes=64*8*4
    zero=torch.zeros(64,8)
    interface={"layers":[34],"width":1}

    def __init__(self,records):
        self.records=records
        self.calls=[]

    def run(self,requests,kind,adapter=None):
        result=[]
        for ids,bank in requests:
            code=float(ids[-1])
            if kind=="store":
                state=torch.full_like(self.zero,code) if bank is None else bank*.9+code*.1
                result.append(state)
            elif kind=="teacher":
                result.append(torch.sin(torch.arange(40,dtype=torch.float)+code))
            else:
                self.calls.append(float(bank.mean()))
                h=torch.full((1,1,8),code)
                value=bank.mean() * .03
                if adapter is not None:
                    value=value+adapter(bank.unsqueeze(0),h).sum()*.01
                result.append(torch.sin(torch.arange(40,dtype=torch.float)+code+value))
        return result


def group(i):
    candidates=list(range(32))
    return {"group":i,"values":[2*i,2*i+1],"candidates":candidates,"questions":[[3,7],[3,9]],
            "storage":{str(a):{t:[2,1+a+i] for t in ("single","crossed")} for a in (0,1)}}


class ToySplice(nn.Module):
    def forward(self,h,prior):
        return h,prior,None


class HookModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.splices=nn.ModuleList(ToySplice() for _ in range(5))
        self.register_buffer("initial_packets",torch.zeros(3,8))
        self.packet_state=self.last_metrics=None
        self.seen=[]
        self.stop=False
    def forward(self,tokens):
        h=tokens.float().unsqueeze(-1).expand(-1,-1,8)
        for m in self.splices:
            h,_,_=m(h,self.packet_state)
            self.seen.append(h.detach().clone())
            if self.stop:
                raise RuntimeError("fixture")
        return h


class BridgeTests(unittest.TestCase):
    def test_no_teacher_no_fit(self):
        fit={"status":"PASS","selected":{"layers":[34],"vectors":1,"width":1}}
        competence={"status":"PASS","tasks":{"single":{"pass":True},"crossed":{"pass":True}}}
        self.assertEqual(b.require_teacher(competence,fit),{"layers":[34],"width":1})
        for task in ("single","crossed"):
            altered={"status":"PASS","tasks":{k:{"pass":k!=task} for k in ("single","crossed")}}
            with self.assertRaises(ValueError):
                b.require_teacher(altered,fit)
        with self.assertRaises(ValueError):
            b.require_teacher(competence,{"status":"PASS","selected":{"layers":[40],"width":1,"vectors":1}})

    def test_actual_donor_forward_and_fixed_margin(self):
        rt=ToyRuntime(Record())
        groups=[group(0)]
        state=b.states(rt,groups,"single")
        cases=list(b.endpoint_rows(groups,"single"))
        own=b.logits_for(rt,cases,state,"own",None)
        donor=b.logits_for(rt,cases,state,"swapped",None)
        self.assertEqual(rt.calls,[1,2,2,1])
        self.assertTrue(torch.equal(own[0],donor[1]))
        own_gap=b.scores(own[0],*cases[0])["margin"]
        donor_gap=b.scores(donor[0],*cases[0])["margin"]
        self.assertNotAlmostEqual(own_gap,-donor_gap)
        self.assertEqual(b.scores(donor[0],*cases[0])["target"],0)

    def test_loss_matches_known_real_donor_change(self):
        z=torch.zeros(40);d=z.clone();d[1]=.5
        a=b.group_loss([z],[d],[z],[(group(0),0,0)],.5)
        c=b.group_loss([z],[z],[z],[(group(0),0,0)],.5)
        self.assertAlmostEqual(float(a-c),-.125,places=5)

    def test_architectures_match_and_only_direct_sees_bank(self):
        torch.manual_seed(11)
        low=b.Adapter(8,"direct"); other=b.Adapter(8,"baseline")
        with torch.no_grad():
            low.up.weight.fill_(1)
            other.load_state_dict(low.state_dict())
        h=torch.ones(2,3,8); p=torch.ones(2,64,8)
        self.assertEqual(sum(x.numel() for x in low.parameters()),3*8*b.RANK)
        self.assertEqual(sum(x.numel() for x in other.parameters()),3*8*b.RANK)
        self.assertTrue(torch.equal(other(p,h),other(2*p,h)))
        self.assertFalse(torch.equal(low(p,h),low(2*p,h)))

    def test_hooks_share_required_geometry_and_restore_on_error(self):
        model=HookModel()
        records=Record()
        rt=b.Runtime(None,model,{"layers":[7,28],"width":2},records,lambda _:contextlib.nullcontext())
        adapter=b.Adapter(8,"direct")
        with torch.no_grad():
            adapter.down.weight.fill_(.1)
            adapter.up.weight.fill_(.1)
        rt.run([([1,2,3],rt.zero),([6,7,8],rt.zero)],"query",adapter)
        self.assertEqual(records.cost,[("query",[3,3])])
        self.assertTrue(torch.equal(model.seen[0][:,0],model.seen[-1][:,0]))
        self.assertTrue(torch.all(model.seen[3][:,-1]>model.seen[0][:,-1]))
        self.assertTrue(all(not m._forward_hooks for m in model.splices))
        model.stop=True
        with self.assertRaisesRegex(RuntimeError,"fixture"):
            rt.run([([1,2,3],rt.zero)],"query",adapter)
        self.assertTrue(all(not m._forward_hooks for m in model.splices))
        self.assertIsNone(model.packet_state)

    def test_two_training_steps_use_only_train_groups(self):
        groups=[group(i) for i in range(6)]
        language=[{"tokens":[1,2,3]} for _ in range(4)]
        torch.manual_seed(1)
        rt=ToyRuntime(Record())
        a,log=b.train_candidate(rt,{"split":"train","groups":groups},language,"direct",b.SEEDS[0],.25)
        self.assertEqual(len(log),2)
        self.assertEqual(len(set(i for row in log for i in row["groups"])),4)
        self.assertTrue(torch.any(a.up.weight!=0))
        with self.assertRaises(ValueError):
            b.train_candidate(rt,{"split":"dev","groups":groups},language,"direct",b.SEEDS[0],.25)

    def test_crossed_assessment_requires_semantic_interaction_and_real_bank_advantage(self):
        cases=list(b.endpoint_rows([group(i) for i in range(3)],"crossed"))
        own=[];donor=[]
        for g,a,q in cases:
            z=torch.zeros(40)
            z[g["values"][a^q]]=5
            own.append(b.scores(z,g,a,q))
            donor.append(b.scores(-z,g,a,q))
        result=b.assess(cases,{"own":own,"swapped":donor,"zero":donor},own,"crossed")
        self.assertEqual(result["D"]["mean"],5)
        self.assertEqual(result["own_full_given_teacher_correct"]["trials"],len(cases))
        self.assertTrue(result["pass"])
        tied=b.assess(cases,{"own":own,"swapped":own,"zero":donor},own,"crossed")
        self.assertFalse(tied["pass"])

    def test_competing_update_preserves_ordinary_state(self):
        rt=ToyRuntime(Record()); gs=[group(0)]
        bank=b.states(rt,gs,"crossed")
        ordinary=b.updated(rt,gs,bank,{0:[77]})
        competing=b.updated(rt,gs,bank,{0:[5]})
        self.assertFalse(torch.equal(ordinary[0,0],competing[0,0]))
        self.assertTrue(torch.equal(bank[0,0],torch.ones_like(rt.zero)))
        metric={"group_full":[1.,0.,1.,1.],"group_restricted":[1.]*4}
        self.assertTrue(all(v["pass"] for v in b.retention(metric,metric).values()))
        lower={"group_full":[0.]*4,"group_restricted":[0.]*4}
        self.assertFalse(any(v["pass"] for v in b.retention(lower,metric).values()))


if __name__=="__main__":
    unittest.main()
