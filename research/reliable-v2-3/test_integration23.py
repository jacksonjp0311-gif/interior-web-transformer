"""Exercise the deployed reader and paired native scorer using a small CPU fixture."""
import time
import unittest

import torch

from reader23 import Memory, Reader, Reader22
from qualification23 import VerifiedCache, contrasts, score
from test_fit21 import Runtime, book
from verify23 import old, prev


class ScoringIntegration(unittest.TestCase):
    def test_matched_cell_and_language(self):
        torch.set_num_threads(1)
        runtime = Runtime()
        panel = book("fixture", 14)
        panel["groups"] = panel["groups"][:2]
        models = {}
        with torch.no_grad():
            for seed in (201,202):
                d = Reader22(Memory(runtime.width,"ridge62","corrected",seed),"D")
                d.coefficients.bias.copy_(torch.tensor([.12,-.03,.02,.01]))
                for role in ("selected","inherited","matched","v22"):
                    m = d if role=="v22" else Reader(d,16)
                    if role in ("selected","matched"):
                        m.extra_coefficients.bias.fill_(.1 if role=="selected" else -.1)
                    models[f"{role}.{seed}"] = m.eval().requires_grad_(False)
        rows=[]
        cache=VerifiedCache(runtime)
        deadline=time.monotonic()+30
        cells=score.evaluate(runtime, models, panel, rows.append, facts=2, delay=2, interference="competing",
                             cache=cache, deadline=deadline, tag="fixture")
        self.assertEqual(len(cells),8)
        self.assertEqual(sum(r["type"]=="timing" for r in rows),8)
        self.assertEqual(sum(r["type"]=="trial" for r in rows),64)
        paired=contrasts(cells)
        for seed in (201,202):
            self.assertEqual(paired[str(seed)]["inherited"],paired[str(seed)]["v22"])
        copies={}
        for name, cell in cells.items():
            lanes={}
            role,seed=name.split(".")
            for r in rows:
                if r["type"] != "trial" or r["model"] != name:
                    continue
                pos = r["group"],r["assignment"],r["query"]
                group=panel["groups"][r["group"]]
                y,f=prev.semantic_target(group,2,r["assignment"],r["query"])
                self.assertEqual((r["target"],r["foil"]),(y,f))
                self.assertTrue(r["zero_matches_disabled_residual"])
                self.assertEqual(r["scores"]["zero"],r["scores"]["none"])
                metrics={b:old.check_score(z,y,f,r["candidates"]) for b,z in r["scores"].items()}
                lanes[pos]=old.compact(r,metrics)
                if role in ("inherited","v22"):
                    self.assertEqual(copies.setdefault((seed,pos),r["scores"]),r["scores"])
            old.same(old.rebuild_cell(lanes),cell,"synthetic forward and independent recount")
        language=[]
        result=score.language(runtime, models, panel, language.append, cache=cache, deadline=deadline, tag="fixture")
        self.assertEqual(set(result),set(models))
        self.assertEqual(len(language),8*2*32)
        for row in language:
            delta=prev.language_item(row,panel)
            if row["bank"]=="zero":
                self.assertEqual(delta,0.)
        self.assertGreater(cache.batches,0)


if __name__=="__main__":
    unittest.main()
