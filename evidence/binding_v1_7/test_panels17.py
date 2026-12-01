"""Offline manifest checks only. No model inference, head scores or data-dependent fitting."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import panels17 as panels


class TestBindingPanels(unittest.TestCase):
    def test_all_splits_disjoint_and_balanced(self):
        prior_ids=set()
        prior_templates=set()
        prior_families=set()
        for split in panels.SEEDS:
            book=panels.load(split)
            ids=set(book["candidates"])
            for context in book["contexts"]:
                ids.update(context["key_ids"])
                grammar=context["family"]["grammar"]
                self.assertNotIn(grammar,prior_templates)
                prior_templates.add(grammar)
                fam=context["family"]["neutral_subject"]
                self.assertNotIn(fam,prior_families)
                prior_families.add(fam)
            self.assertTrue(prior_ids.isdisjoint(ids))
            prior_ids.update(ids)
            self.assertEqual(book["token_checks"]["full_prompt_and_continuation_pairs"],648)

    def test_eligible_identities_and_factual_tokens(self):
        prior=panels.historical_ids()
        for split in panels.SEEDS:
            book=panels.load(split)
            self.assertTrue(set(book["candidates"]).isdisjoint(prior))
            for row in book["contexts"]:
                self.assertTrue(set(row["key_ids"]).isdisjoint(prior))
                for form in row["form"].values():
                    for i,(hs,idx) in enumerate(zip(form["histories"],form["key_order"],strict=True)):
                        self.assertEqual(hs[form["key_positions"][i]],row["key_ids"][idx])
                        self.assertEqual(hs[form["value_positions"][i]],form["answers"][idx])
                        self.assertTrue(form["history_text"][i].startswith(" "))
                        self.assertTrue(form["history_text"][i].endswith("."))
                for q,name,idx in zip(row["query_text"],row["key_names"],range(2),strict=True):
                    self.assertIn(name,q)
                    self.assertFalse(q.endswith(" "))
                    self.assertEqual(row["queries"][idx][row["query_key_positions"][idx]],row["key_ids"][idx])

    def test_a_single_other_fact_must_be_fixed(self):
        book=copy.deepcopy(panels.load("train"))
        ctx=book["contexts"][0]; form=ctx["form"]["change1"]
        i=form["key_order"].index(1)
        form["histories"][i][form["value_positions"][i]]=ctx["values"][3]
        with self.assertRaises(ValueError):
            panels.validate(book)

    def test_candidate_not_rendered_in_reset_query(self):
        book=copy.deepcopy(panels.load("train"))
        book["contexts"][0]["queries"][0].append(book["candidates"][0])
        with self.assertRaises(ValueError):
            panels.validate(book)

    def test_wrong_file_hash_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            (p/"panel_sha256.json").write_text(json.dumps({"train.json":"0"*64}),encoding="utf-8")
            (p/"train.json").write_text("{}",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"hash"):
                panels.load("train",p)


if __name__=="__main__":
    unittest.main()
