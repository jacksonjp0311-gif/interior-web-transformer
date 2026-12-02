"""Software checks for measurement identity, counterfactuals and joint endpoints."""
import copy
import unittest

import verify22 as replay


def group():
    return {"order":[1,0,2,3],"questions":[[50,70,88],[50,71,88]],"values":[10,11],
            "facts":{"0":[[50,70,10],[50,71,11]],"1":[[50,70,11],[50,71,10]]},
            "candidates":list(range(32))}


def prediction(target, actual):
    # actual is the native winning ID. Both targets still beat every other candidate in their own bank.
    logits=[-9.]*32
    logits[actual if actual<32 else target]=5.
    if actual<32:
        other=0 if actual!=0 else 1
        rival=actual if target!=actual else other
        z=logits[rival]
    else:
        rival=actual;z=8.
    return {"winner":actual,"rival":rival,"rank":1 if actual==target else 2,
            "target_logit":logits[target],"rival_logit":z,"full_margin":logits[target]-z,
            "restricted_winner":max(range(32),key=logits.__getitem__),
            "vocab_size":128,"candidate_logits":logits,"log_partition":10.}


class IndependentChecks(unittest.TestCase):
    def test_recipient_named_key_follows_fact_order(self):
        g=group()
        self.assertEqual(replay.semantic_target(g,2,1,0),(11,10))
        self.assertEqual(replay.semantic_target(g,2,1,1),(10,11))
        self.assertEqual(replay.semantic_target(g,1,1,0),(11,10))
        bad=copy.deepcopy(g)
        bad["facts"]["1"][0][1]=71
        with self.assertRaises(ValueError):
            replay.semantic_target(bad,2,1,0)

    def test_joint_restricted_can_exceed_full(self):
        g=group()
        rows={}
        for a in (0,1):
            for q in (0,1):
                y,foil=replay.semantic_target(g,2,a,q)
                metrics=replay.old.check_score(prediction(y,80 if q else y),y,foil,g["candidates"])
                rows[0,a,q]=({b:metrics for b in ("correct","swapped","zero","none")},)
        data=replay.joint_table(rows)["correct"]
        self.assertEqual(data["full"]["hits"],2)
        self.assertEqual(data["full"]["all_queried_keys_hits"],0)
        self.assertEqual(data["restricted"]["all_queried_keys_hits"],2)

    def test_reciprocal_watermark_required(self):
        rows={(0,a,q):({},0.,("correct",a,q),("correct",a,q)) for a in (0,1) for q in (0,1)}
        with self.assertRaisesRegex(ValueError,"Swapped bank"):
            replay.old.rebuild_cell(rows)

    def test_absolute_floor_and_relative_retention_are_independent(self):
        x={"group_full":[.4,.4],"own_full":{"mean":.4},"D":{"ci95":[2.,4.]},
           "joint":{"mean":.25},"gains":{"zero_full":{"ci95":[.2,.3]},"swapped_full":{"ci95":[.3,.4]}}}
        flags=replay.gate(x,x,2,32)
        self.assertTrue(flags["retention_pass"] and flags["bank_specific_pass"])
        self.assertFalse(flags["accuracy_pass"] or flags["binding_pass"] or flags["pass"])

    def test_zero_state_language_requires_same_scores(self):
        book={"language":[{"ids":[10,11]}]}
        r={"bank":"zero","item":0,"target":11,"winner":10,"base_winner":10,"target_logit":1.,
           "base_target_logit":1.,"log_partition":8.,"base_log_partition":8.}
        self.assertEqual(replay.language_item(r,book),0)
        r["winner"]=11
        with self.assertRaisesRegex(ValueError,"Zero bank"):
            replay.language_item(r,book)

if __name__=="__main__":
    unittest.main()
