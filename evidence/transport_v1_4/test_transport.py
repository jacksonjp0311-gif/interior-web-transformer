"""Small independent CPU fixtures for transport, clamping, RMSNorm and vocabulary scanning."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transport as tr


class Store:
    def __init__(self, w):
        self.w = w

    def tensor(self, name, index, device="cpu", dtype=torch.float32):
        if name != "output.weight":
            raise ValueError("Wrong head")
        return self.w[index].to(device=device, dtype=dtype)


class TinySplice(nn.Module):
    def __init__(self, width, i):
        super().__init__()
        self.read = nn.ModuleDict({"output": nn.Linear(width, width, bias=False)})
        self.read["output"].weight.data.copy_(torch.eye(width) * (.12 + .02*i))

    def forward(self, hidden, bank):
        signal = self.read["output"](bank.mean(1, keepdim=True))
        return hidden + signal, bank, torch.zeros(1)


class TinyWeb(nn.Module):
    def __init__(self):
        super().__init__()
        w, vocab = 8, 96
        self.base = nn.Module()
        self.base.config = SimpleNamespace(eps=1e-5, vocab_size=vocab)
        self.base.output_norm = torch.linspace(.7,1.3,w)
        self.base.head = "output.weight"
        g = torch.Generator().manual_seed(321)
        self.base.store = Store(torch.randn(vocab,w,generator=g))
        self.base.model = nn.Module()
        layer = nn.Linear(w, w, bias=False)
        layer.weight.data.copy_(torch.eye(w) + .06*torch.randn(w,w,generator=g))
        self.base.model.layers = nn.ModuleList([layer])
        self.splices = nn.ModuleList(TinySplice(w,i) for i in range(5))
        self.packet_state = None
        self.last_metrics = dict(before=True)

    def forward(self, ids):
        bank = self.packet_state
        h = torch.linspace(.1,.8,8)[None,None,:].expand(len(ids),1,8).clone()
        for splice in self.splices:
            h, bank, _ = splice(h, bank)
        final = self.base.model.layers[-1](h)
        z = F.rms_norm(final,(8,),self.base.output_norm,self.base.config.eps)
        self.packet_state = bank + 7
        self.last_metrics = {}
        return F.linear(z, self.base.store.w)


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = TinyWeb().requires_grad_(False).eval()
        g = torch.Generator().manual_seed(17)
        cls.banks = torch.randn(128,3,8,generator=g)
        cls.own = tr.capture(cls.web,cls.banks)
        cls.zero = tr.capture(cls.web,torch.zeros_like(cls.banks[:1]))
        cls.centers = cls.banks[[0,7]]
        cls.center_posts = {s:x[[0,7]] for s,x in cls.own["post"].items()}
        cls.models, cls.receipts = tr.fit(cls.web,cls.zero,cls.own["post"],cls.centers,cls.center_posts)

    def test_true_norm_and_head(self):
        direct = self.own["z"] @ self.web.base.store.w.T
        torch.testing.assert_close(direct,self.own["logits"],rtol=1e-5,atol=1e-6)
        self.assertIsNone(self.web.packet_state)
        self.assertEqual(self.web.last_metrics, dict(before=True))

    def test_additive_clamp_and_side_channel(self):
        zero_bank = torch.zeros_like(self.banks[:2])
        for site in tr.SITES:
            h_delta = self.own["post"][site][:2] - self.zero["post"][site]
            cf = tr.capture(self.web,zero_bank,{site:h_delta})
            torch.testing.assert_close(cf["post"][site],self.own["post"][site][:2])
            if site == 5:
                torch.testing.assert_close(cf["logits"],self.own["logits"][:2],rtol=1e-5,atol=1e-5)
            else:
                self.assertGreater((cf["logits"]-self.own["logits"][:2]).abs().max().item(),1e-3)
        self.assertFalse(any(m._forward_hooks for m in self.web.modules()))

    def test_cleanup_on_invalid_clamp(self):
        with self.assertRaisesRegex(ValueError,"perturbation shape"):
            tr.capture(self.web,self.banks[:3],{3:torch.zeros(2,8)})
        self.assertFalse(any(m._forward_hooks for m in self.web.modules()))
        self.assertIsNone(self.web.packet_state)
        self.assertEqual(self.web.last_metrics,dict(before=True))

    def test_svd_reference_rows_sign_and_rank(self):
        x = self.own["post"][1].double() - self.zero["post"][1].double()
        q, ratio, singular = tr.basis(x)
        torch.testing.assert_close(q @ q.T,torch.eye(4,dtype=torch.float64))
        self.assertGreater(ratio,0)
        self.assertLessEqual(ratio,1)
        self.assertGreater(singular[3],0)
        self.assertTrue((q.gather(1,q.abs().argmax(1)[:,None])>0).all())
        with self.assertRaisesRegex(ValueError,"rank"):
            tr.basis(torch.zeros(5,8))
        with self.assertRaisesRegex(ValueError,"prototype"):
            tr.fit(self.web,self.zero,{s:h[:-1] for s,h in self.own["post"].items()},
                   self.centers,self.center_posts)

    def test_fitted_direction_matches_independent_analytic_tangent(self):
        # Above each clamp the tiny decoder is additive through the final linear
        # layer, followed by learned RMSNorm. Its derivative is available exactly.
        centers = tr.capture(self.web,self.centers)
        weight = self.web.base.model.layers[-1].weight.detach().double()
        scale = self.web.base.output_norm.double()
        final = centers["post"][5].double() @ weight.T
        norms = (final.square().mean(-1,keepdim=True) + self.web.base.config.eps).sqrt()
        for site in tr.SITES:
            q,t = self.models[site]
            df = q @ weight.T
            inner = torch.einsum("cw,rw->cr",final,df)[:,:,None] / final.shape[1]
            dz = scale*(df[None,:,:]/norms[:,None,:] - final[:,None,:]*inner/norms[:,None,:].pow(3))
            torch.testing.assert_close(t,dz.mean(0),atol=7e-4,rtol=.002)
        for receipt in self.receipts:
            self.assertEqual(receipt["q_shape"],[4,8])
            self.assertEqual(len(receipt["q_sha256"]),64)
            self.assertEqual(receipt["reference_rows"],128)

    def test_head_scans_all_tokens_with_cross_shard_tie(self):
        base = SimpleNamespace(head="output.weight", config=SimpleNamespace(vocab_size=4140))
        weights = torch.zeros(4140, 8)
        weights[[4095, 4097],0] = 4.
        base.store = Store(weights)
        scores = tr.head_scan(base,torch.ones(2,8),torch.tensor([0,4088]))
        self.assertEqual(scores["full_winner"].tolist(),[4095,4095])
        self.assertEqual(scores["restricted_logits"][0].max(),0.)
        self.assertEqual(scores["restricted_logits"][1,7],4.)
        self.assertEqual(scores["restricted_logits"][1,9],4.)

    def test_zero_anchor_full_scope_and_measured_contrasts(self):
        bank = torch.cat((torch.zeros_like(self.banks[:1]),self.banks[1:4]))
        own = tr.capture(self.web,bank)
        starts = torch.tensor([0,32,32,0])
        result = tr.evaluate(self.web,bank,own,self.zero,self.models,starts)
        hold = tr.validation(self.web,bank,own,self.zero,self.models,starts)
        self.assertEqual(result["native"]["full_winner"].tolist(),own["logits"].argmax(1).tolist())
        for site in tr.SITES:
            metrics = result["sites"][site]
            self.assertTrue((metrics["pred_delta"][0] == 0).all())
            for name in ("clamp_delta","natural_delta","pred_delta"):
                torch.testing.assert_close(metrics[name],hold[site][name])
            q,t = self.models[site]
            dz = (own["post"][site].double() - self.zero["post"][site].double()) @ q.T @ t
            jac = F.linear((self.zero["z"].double()+dz).float(),self.web.base.store.w)
            torch.testing.assert_close(metrics["jacobian"]["restricted_logits"],
                                       tr.candidates_from(jac,starts))
            self.assertEqual(metrics["jacobian"]["full_winner"].tolist(),jac.argmax(1).tolist())
            ordinary = F.linear(tr.normalized(self.web.base,own["post"][site]),self.web.base.store.w)
            torch.testing.assert_close(metrics["ordinary"]["restricted_logits"],
                                       tr.candidates_from(ordinary,starts))


if __name__ == "__main__":
    unittest.main()
