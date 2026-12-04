"""Model-free fixtures. No evaluation book, development outcomes or model files."""
import copy
import unittest
from unittest.mock import patch

import verify33 as v


def sample(arm, seed, group, a, q):
    """One successful synthetic ordinal with a matched donor intervention."""
    token = 44 + 2*a + q
    step = dict(winner=token, runner=6, lead=.5, raw=token, member=True, status="ok", confidence=1.,
                stop=1., active=True, g=1., alpha=.2, delta_norm=2.)
    if arm == "v26":
        step.update(background=.1, alpha=25.)
    elif arm != "v30":
        # The unchanged v3.2 policy has an independent radius.
        if arm == "v32":
            step.update(alpha=.1, delta_norm=1.)
        step.update(raw_stop=1., base_norm=10., displacement_sha256="07"*32)
    return dict(task="reverse", group=group, a=a, q=q, query=[11+group, 31+q], target=[token],
                active_steps=[step], active=[token], abstain=False)


def development():
    book = dict(markers={}, language=[dict(ids=[55, 11+i]) for i in range(16)])
    plans = [dict(task="reverse", group=g, a=a,
                  queries=[dict(ids=[11+g, 31+q]) for q in (0, 1)],
                  targets=[[44+2*a+q] for q in (0, 1)])
             for g in range(12) for a in (0, 1)]
    dev = {}
    for seed in (201, 202):
        records = {}
        for arm in v.DEV_ARMS:
            rows = [sample(arm, seed, p["group"], p["a"], q) for p in plans for q in (0, 1)]
            lang = []
            for i, prompt in enumerate(book["language"]):
                s = rows[2*i]["active_steps"][0]
                lang.append(dict(**prompt, split="dev", seed=seed, index=i, donor_group=i//2,
                                 donor_a=i%2, base=2., forced=2.125, force_gain=s["alpha"],
                                 force_background=s.get("background", 1.), injected=True,
                                 stress_delta_norm=s["delta_norm"], donor_norm=s["delta_norm"],
                                 force_sha256=s.get("displacement_sha256"), routed=False))
            records[arm] = dict(rows=rows, language=lang)
        dev[seed] = dict(seed=seed, records=records)
    return dev, book, plans


class VerifierTests(unittest.TestCase):
    def test_development_census_and_controls(self):
        dev, book, plans = development()
        with (patch.object(v, "read", return_value=book), patch.object(v, "cases", return_value=plans),
              patch.object(v, "latest", side_effect=lambda markers, c: c["targets"])):
            out = v.select(dev)
            self.assertEqual(out["selected"], "difference")
            self.assertEqual(set(out["development"]), set(v.DEV_ARMS))
            self.assertEqual(out["development"]["tangent"]["202"]["hits"], 48)
            for arm, part, field, bad in [
                ("difference", "rows", "target", [1]),
                ("tangent", "rows", "abstain", True),
                ("v30", "language", "injected", False),
                ("v32", "language", "force_sha256", "33"*32),
                ("shuffle_tangent", "language", "stress_delta_norm", 0.),
                ("shuffle_difference", "language", "donor_a", 1),
                ("raw", "rows", "query", [9]),
            ]:
                with self.subTest(arm=arm, field=field):
                    record = dev[202]["records"][arm][part][0]
                    prev, record[field] = record[field], bad
                    with self.assertRaises(ValueError):
                        v.select(dev)
                    record[field] = prev

    def test_rank_both_seeds_and_no_control_promotion(self):
        def cell(hits=45, high=.25, routed=0):
            return dict(hits=hits, n=50, forced=dict(ci95=[0., high]), routed=routed)
        results = {arm: {"201": cell(50, .05), "202": cell(50, .05)} for arm in v.DEV_ARMS}
        results["difference"]["202"] = cell(50, .250001)
        results["tangent"]["202"] = cell()
        self.assertEqual(v.choose(results), "tangent")
        results["tangent"]["201"] = cell(44, 0.)
        self.assertEqual(v.choose(results), "difference")
        results["difference"]["202"] = cell(43, 0.)
        self.assertEqual(v.choose(results), "tangent")
        results["difference"]["202"] = cell(50, .01, 1)
        results["tangent"]["201"] = cell()
        self.assertEqual(v.choose(results), "tangent")

    def test_matched_bank_and_magnitude_on_first_prefix(self):
        key = "A", 201
        rows = {arm: {key: [sample(arm, 201, 0, 0, 0)]} for arm in v.ARMS}
        def run():
            v.verify_pairs(rows, key, v.lane, ("query", "target"))
        run()
        for arm in ("candidate", "shuffle", "raw"):
            s = rows[arm][key][0]["active_steps"][0]
            s.update(alpha=.19, delta_norm=1.9)
            with self.assertRaisesRegex(ValueError, "magnitude"):
                run()
            s.update(alpha=.2, delta_norm=2.)
        rows["v32"][key][0]["active_steps"][0]["raw_stop"] = -1.
        with self.assertRaisesRegex(ValueError, "bank read"):
            run()

    def test_ordered_gate_requires_every_stop_and_negative(self):
        cell = dict(n=50, exact=45, signed_at_target=50, swapped=0, empty=0, reset=0)
        self.assertTrue(v.ordered_gate({"61": cell}))
        for k, n in (("exact", 44), ("signed_at_target", 49), ("swapped", 1),
                     ("empty", 1), ("reset", 1)):
            self.assertFalse(v.ordered_gate({"61": cell, "32": dict(cell, **{k: n})}))

    def test_paired_sign_and_context_count(self):
        rows = [sample("candidate", 201, g, a, 0) for g in range(3) for a in (0, 1)]
        ref = copy.deepcopy(rows)
        for r in ref:
            r["abstain"] = True
        summary = v.paired(ref, rows)["primary"]
        self.assertEqual(summary, dict(groups=3, mean=1., ci95=[1., 1.]))


if __name__ == "__main__":
    unittest.main()
