"""Exactness and isolation checks with a deterministic two-layer hybrid CPU model."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from runtime20 import Runtime, replay_capacity


class Layer(nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.is_delta = delta

    def forward(self, hidden, angles):
        if self.is_delta:
            v = hidden.transpose(1, 2)
            w = torch.ones(v.size(1), 1, 2, dtype=hidden.dtype) * 0.125
            conv = F.conv1d(v, w, padding=1, groups=v.size(1))[..., :v.size(2)]
            initial = v.new_zeros(v.size(0), 1, 1, 1)
            return hidden + conv.transpose(1, 2) + initial.reshape(v.size(0), 1, 1)
        q = hidden[:, None]
        attn = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        return hidden + 0.125 * attn[:, 0]


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(20203)
        self.config = SimpleNamespace(hidden_size=8, vocab_size=23, max_position_embeddings=120, eps=1e-6)
        self.embed = nn.Embedding(23, 8)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer(True), Layer(False)])
        self.register_buffer("output_norm", torch.linspace(.2, 1, 8))
        self.register_buffer("inv_freq", torch.tensor([1, .1], dtype=torch.float32))
        self.register_buffer("weights", torch.randn(23, 8) / 2)
        self.eval().requires_grad_(False)

    def forward(self, input_ids, use_cache=False):
        if use_cache:
            raise ValueError("No cache on this fixture")
        hidden = self.embed(input_ids)
        phase = torch.outer(torch.arange(input_ids.size(1)).float(), self.inv_freq)[:, None, :]
        for layer in self.model.layers:
            hidden = layer(hidden, (phase.cos(), phase.sin()))
        z = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.config.eps) * self.output_norm
        return SimpleNamespace(logits=F.linear(z, self.weights))


class OldWeb(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("initial_packets", torch.ones(4, 8) * .1)
        self.packet_state = None
        self.last_metrics = {"old":True}
        self.eval().requires_grad_(False)

    def forward(self, ids):
        prior = (self.initial_packets.expand(len(ids),-1,-1) if self.packet_state is None
                 else self.packet_state)
        hidden = self.base.embed(ids).mean(1)
        self.packet_state = .9 * prior + .1 * hidden[:, None, :]
        self.last_metrics = {}
        return self.base(ids).logits + F.linear(prior.mean(1), self.base.weights)[:, None, :]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.base=Base()
        self.web=OldWeb(self.base)
        self.runtime=Runtime(self.base,self.web,head_weight=self.base.weights)

    def test_features_preserve_input_order_and_native_realization(self):
        chunks=[[3,11,8],[5],[3,11,8],[2,1],[4]]
        f=self.runtime.features(chunks)
        for ids, item in zip(chunks, f, strict=True):
            self.assertEqual(item.ids.tolist(), ids)
            self.assertEqual(item.residual.shape,(len(ids),8))
            torch.testing.assert_close(item.embedding,self.base.embed(item.ids))
            torch.testing.assert_close(self.runtime.head(item.last),
                                       self.base(input_ids=item.ids[None],use_cache=False).logits[0,-1])
        self.assertEqual(self.runtime.resources()["paths"]["current_chunk_features"]["calls"],3)

    def test_contextual_shortcut_matches_full_and_only_runs_first_layer(self):
        chunks=[[2,4,1],[9,5],[2,4,1]]
        def forbidden(*args):
            raise AssertionError("STORE executed a later layer")
        hook=self.base.model.layers[1].register_forward_hook(forbidden)
        try:
            lex=self.runtime.lexical(chunks)
        finally:
            hook.remove()
        paths=self.runtime.resources()["paths"]
        self.assertEqual(set(paths),{"current_store_first_block"})
        self.assertEqual(paths["current_store_first_block"]["token_positions"],8)
        for pair,full in zip(lex,self.runtime.features(chunks),strict=True):
            self.assertTrue(torch.equal(pair[0],full.anchored[1]))
            self.assertTrue(torch.equal(pair[1],full.anchored[-1]))
            self.assertFalse(torch.equal(pair[1],full.embedding[-1]))
            self.assertAlmostEqual(float((pair[1]-full.embedding[-1]).norm()/full.embedding[-1].norm()),0.125,places=5)
        one,two,three=self.runtime.lexical([[2,4,1],[2,4,3],[2,9,1]])
        self.assertTrue(torch.equal(one[0],two[0]))  # same prefix, later value changed
        self.assertFalse(torch.equal(one[1],three[1]))  # same value, preceding identifier changed
        with self.assertRaises(ValueError):
            self.runtime.lexical([[1]])

    def test_gradients_flow_only_to_injected_residual(self):
        with torch.inference_mode():
            cached=self.runtime.features([[2,3]])[0]
        bridge=nn.Linear(8,8)
        pred=self.runtime.head(cached.last+bridge(cached.embedding[1]))
        F.cross_entropy(pred.unsqueeze(0),torch.tensor([7])).backward()
        self.assertGreater(float(bridge.weight.grad.norm()),0)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))
        self.assertIsNone(self.runtime.head_weight.grad)

    def test_fresh_recurrence_convolution_attention_reset(self):
        report=self.runtime.reset_check([1,2],[8,10,9],[3,4])
        self.assertEqual(report["status"],"PASS")
        self.assertEqual(report["attention_layers"],1)
        self.assertEqual(report["delta_and_convolution_layers"],1)
        self.assertEqual(report["between_histories_max_logit_difference"],0)
        self.assertTrue(all(r["trace_valid"] for r in report["history_comparisons"]))

    def test_persistent_history_leak_is_detected(self):
        shift=torch.linspace(-.01,.05,8)
        counter=[0]
        def leak(_module,_inputs,hidden):
            counter[0]+=1
            return hidden+shift*counter[0]
        hook=self.base.model.layers[0].register_forward_hook(leak)
        try:
            r=self.runtime.reset_check([1,2],[8,10,9],[3,4])
        finally:
            hook.remove()
        self.assertEqual(r["status"],"FAIL")
        self.assertGreater(r["between_histories_max_logit_difference"],r["tolerance"])

    def test_historical_donor_and_zero_forwards_restore_old_state(self):
        histories=[[[2,1],[4]],[[6,7,8]],[]]
        donors=[histories[1],histories[0],histories[0]]
        query=[[9,8],[9,8],[7,6]]
        pre=torch.randn(5,4,8)
        self.web.packet_state=pre
        old_metrics=self.web.last_metrics
        scores=self.runtime.historical(histories,donors,query)
        self.assertIs(pre,self.web.packet_state)
        self.assertIs(old_metrics,self.web.last_metrics)
        torch.testing.assert_close(scores["correct"][0],scores["swapped"][1])
        torch.testing.assert_close(scores["correct"][1],scores["swapped"][0])
        torch.testing.assert_close(scores["zero"][0],scores["zero"][1])
        self.assertFalse(torch.equal(scores["correct"][0],scores["swapped"][0]))
        paths=self.runtime.resources()["paths"]
        self.assertEqual(paths["historical_query"]["lanes"],9)
        self.assertEqual(paths["historical_store"]["lanes"],3)

    def test_historical_exception_preserves_trained_adapter_and_hooks(self):
        def broken(_module,_args):
            raise RuntimeError("fixture")
        handle=self.web.register_forward_pre_hook(broken)
        self.web.packet_state=torch.zeros(1,4,8)
        held=self.web.packet_state
        try:
            with self.assertRaises(RuntimeError):
                self.runtime.historical([[[4]]],[[[6]]],[[9,8]])
        finally:
            handle.remove()
        self.assertIs(self.web.packet_state,held)
        self.assertEqual(len(self.base.model.layers[-1]._forward_hooks),0)

    def test_replay_ring_limits_only_retained_history(self):
        self.assertEqual(replay_capacity(8),0)
        self.assertEqual(replay_capacity(16),2)
        h=[[[1,2],[3]],[[8]]]
        q=[[4,5],[4,5]]
        result=self.runtime.history_controls(h,q,16)
        torch.testing.assert_close(result["intact"],self.runtime.native([[1,2,3,4,5],[8,4,5]]))
        torch.testing.assert_close(result["replay"],self.runtime.native([[2,3,4,5],[8,4,5]]))
        self.assertTrue(torch.equal(result["replay"][1],result["intact"][1]))
        with self.assertRaises(ValueError):
            replay_capacity(7)

    def test_budgets_and_malformed_current_inputs(self):
        with self.assertRaises(ValueError):
            self.runtime.features([[2,-1]])
        with self.assertRaises(ValueError):
            self.runtime.features([[]])
        with self.assertRaises(ValueError):
            self.runtime.reset_check([1],[1],[3])
        self.runtime.deadline=0
        with self.assertRaises(TimeoutError):
            self.runtime.native([[1,2]])


if __name__ == "__main__":
    unittest.main()
