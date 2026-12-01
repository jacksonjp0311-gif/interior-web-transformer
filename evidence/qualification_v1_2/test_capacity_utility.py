"""Exercise state accounting, target alignment and timing using arithmetic stubs only."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

if __package__:
    from . import capacity_utility as cu
else:
    import capacity_utility as cu


def lookup(tokens, offset=0):
    # Non-LM fixture: each ordinal's prefix sum identifies the winner unambiguously.
    ids = (tokens.cumsum(dim=1)+offset) % 32 + 32
    logits = torch.zeros((*tokens.shape,96))
    logits.scatter_(-1,ids[...,None],5.0)
    return logits


class BaseStub:
    def __init__(self):
        self.inputs = []

    def __call__(self, *, input_ids, use_cache):
        assert not use_cache
        self.inputs.append(input_ids.clone())
        return SimpleNamespace(logits=lookup(input_ids))


class WebStub:
    def __init__(self):
        self.calls = []
        self.reset_state()

    def reset_state(self):
        self.packet_state = None

    def __call__(self, ids):
        prior = self.packet_state
        self.calls.append((ids.clone(),None if prior is None else prior.clone()))
        if prior is None:
            prior = torch.zeros((len(ids),64,3))
        self.packet_state = prior + ids.sum(1)[:,None,None] + torch.arange(64)[None,:,None]
        return lookup(ids,prior[:,40,0].long()[:,None])


def mqars():
    rows = []
    for rep in ("A","B"):
        for facts in (2,4):
            for ctx in range(4):
                prefix = [v for j in range(facts) for v in (1+j,35+j+ctx)]
                inputs = prefix+[13]*(16-len(prefix))
                labels = [-100]*16
                for j in range(facts):
                    pos = 15-2*j
                    inputs[pos],labels[pos] = 1+j,35+j+ctx
                rows.append(dict(trial_id=len(rows),replicate=rep,context_id=ctx,fact_count=facts,
                                 prefix_len=2*facts,inputs=inputs,labels=labels,delay=[13,14]))
    return rows


def languages():
    return [dict(trial_id=i,replicate="AB"[i//8],tokens=[4+j+i for j in range(8)],split=4,
                 text="fabricated fixture") for i in range(16)]


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class ScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_carry_allocation_and_reexpansion(self):
        source = torch.arange(64*3,dtype=torch.float32).reshape(1,64,3)
        narrow = cu.compact(source,16)
        full = cu.compact(source,64)
        self.assertEqual(narrow.untyped_storage().nbytes(),16*3*4)
        self.assertEqual(full.untyped_storage().nbytes(),64*3*4)
        source.fill_(-1)
        restored = cu.expand_for_forward(narrow)
        self.assertTrue(torch.equal(restored[:,:16],full[:,:16]))
        self.assertTrue(torch.all(restored[:,16:] == 0))
        self.assertTrue(torch.equal(cu.expand_for_forward(full),full))

    def test_mqar_all_query_offsets_and_compaction_after_delay(self):
        base,web = BaseStub(),WebStub()
        rows = mqars()[:4]
        out = cu.capacity_batch(base,web,rows)
        self.assertEqual(len(out),4*2*2)
        self.assertIsNone(web.packet_state)
        self.assertEqual(len(web.calls),3)
        _,delay_carry = web.calls[1]
        _,suffix_carry = web.calls[2]
        self.assertTrue(torch.all(delay_carry[:4,16:] == 0))
        self.assertTrue(torch.all(delay_carry[4:,16:] > 0))
        # Groups are immediate-16, immediate-64, delayed-16, delayed-64.
        self.assertTrue(torch.all(suffix_carry[8:12,16:] == 0))
        self.assertTrue(torch.all(suffix_carry[12:,16:] > 0))
        for x in out:
            row = rows[x["context_id"]]
            pos,delay = x["position"],x["delay"]
            self.assertEqual(row["labels"][pos],x["target"])
            self.assertEqual(x["arms"]["dictionary"],dict(c=x["target"],v=x["target"]))
            boundary = x["boundary_bytes"]
            self.assertEqual((boundary["web16"],boundary["web64"],boundary["reset"]),(192,768,0))
            self.assertEqual(boundary["intact"],(4+2*delay)*8)
            full_sum = sum(row["inputs"][:pos+1])+delay*sum(row["delay"])
            self.assertEqual(x["arms"]["intact"]["v"],32+full_sum%32)
            self.assertEqual(x["arms"]["reset"]["v"],32+sum(row["inputs"][4:pos+1])%32)

    def test_candidate_alphabet_not_limited_to_stored_values(self):
        logits = torch.zeros(1,2,96)
        logits[0,1,60],logits[0,1,80] = 2,4
        self.assertEqual(cu.winners(logits,[(0,1)]),[{"c":60,"v":80}])
        corrupt = mqars()[0]
        corrupt["labels"][15] = 63
        with self.assertRaisesRegex(ValueError,"dictionary"):
            cu.benchmark_targets(corrupt)

    def test_utility_targets_and_reset_ingestion(self):
        ids = torch.tensor([languages()[0]["tokens"]])
        for arm in ("web","reset","intact"):
            with self.subTest(arm=arm):
                base,web = BaseStub(),WebStub()
                scores,boundary = cu.utility_forward(base,web,ids,4,arm)
                self.assertIsNone(web.packet_state)
                self.assertEqual(len(scores[0]["nll"]),3)
                if arm == "reset":
                    self.assertEqual([x.tolist() for x in base.inputs],
                                     [ids[:,:4].tolist(),ids[:,4:-1].tolist()])
                    oracle = lookup(ids[:,4:-1])
                    self.assertEqual(boundary,0)
                elif arm == "intact":
                    self.assertEqual(base.inputs[0].tolist(),ids[:,:-1].tolist())
                    oracle = lookup(ids[:,:-1])[:,4:]
                    self.assertEqual(boundary,32)
                else:
                    self.assertTrue(torch.equal(web.calls[1][0],ids[:,4:-1]))
                    oracle = lookup(ids[:,4:-1],web.calls[1][1][:,40,0].long()[:,None])
                    self.assertEqual(boundary,768)
                expected = -oracle.double().log_softmax(-1).gather(-1,ids[:,5:,None])[0,:,0]
                torch.testing.assert_close(torch.tensor(scores[0]["nll"],dtype=torch.float64),expected)
                self.assertEqual(scores[0]["v"],oracle[0].argmax(-1).tolist())

    def test_durable_raw_rows_and_counterbalanced_batches(self):
        panels = {"mqar":mqars(),"language":languages()}
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            dest = Path(tmp)
            cu.run_capacity(BaseStub(),WebStub(),panels,dest)
            cu.run_utility(BaseStub(),WebStub(),panels,dest)
            mqar = read(dest/"mqar_predictions.jsonl")
            self.assertEqual(len(mqar),96)
            text = read(dest/"utility_predictions.jsonl")
            elapsed = read(dest/"utility_timings.jsonl")
            self.assertEqual((len(text),len(elapsed)),(16,24))
            for row in text:
                self.assertEqual(row["positions"],[5,6,7])
                self.assertEqual(row["targets"],row["token_ids"][5:])
            for rep in ("A","B"):
                for i in range(4):
                    block = [r for r in elapsed if (r["replicate"],r["batch_id"]) == (rep,i)]
                    self.assertEqual(tuple(r["arm"] for r in block),cu.UTILITY_ORDERS[rep][i])
                    self.assertTrue(all(r["scored_targets"]==6 and r["input_tokens"]==14 and
                                        r["seconds"]>0 for r in block))
            with self.assertRaises(FileExistsError):
                cu.run_capacity(BaseStub(),WebStub(),panels,dest)
            with self.assertRaisesRegex(ValueError,"new utility"):
                cu.run_utility(BaseStub(),WebStub(),panels,dest)


if __name__ == "__main__":
    unittest.main()
