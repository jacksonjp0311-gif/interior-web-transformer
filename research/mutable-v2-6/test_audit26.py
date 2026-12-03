"""Constructed software receipts only. No sealed panel, fitted model or hardware required."""
import copy
import json
import unittest

import numpy as np

import audit26 as audit
from tasks26 import cases


def book(split):
    data = dict(split=split, markers=dict(fields=[[1, 2, 3], [4, 5, 6]], today=7,
                                         store=[[], []], query=[[], []]),
                groups=[], competitors=[])
    pool = iter(range(10 if split == "A" else 2000, 5000))
    for j in range(61):
        data["competitors"].append(dict(K=next(pool), R=next(pool), A=[next(pool)], variant=j % 8))
    for j in range(12):
        group = dict(group=j, variant=j % 8, delay_order=list(range(32)))
        group.update({key: next(pool) for key in ("K", "J", "R", "T", "absent")})
        for key in ("A", "B", "C", "E", "U", "D", "X", "Y"):
            length = 4-j%4 if key in ("C", "E") else 1+j%4
            group[key] = [next(pool) for _ in range(length)]
        data["groups"].append(group)
    return data


def steps(arm, y, on=True):
    if arm == "zero":
        return [dict(winner=t, runner=t+1, lead=1., raw=None, stop=None, confidence=None,
                     active=False, member=None) for t in y]
    return [dict(winner=t, runner=t+1, lead=1., raw=t, stop=float(2*(i == len(y)-1)-1) if on else 0.,
                 confidence=.2 if on else -3., active=on, member=None if arm == "frozen" else on)
            for i, t in enumerate(y)]


def fixtures():
    rows, language, roles = [], [], []
    for s, seed in audit.STRATA:
        schedule = list(cases(book(s)))
        for (query, ids), label in audit.expected_roles(schedule).items():
            roles.append(dict(split=s, seed=seed, ids=list(ids), query=query,
                              expected=label, predicted=label))
        for arm in ("active", "frozen"):
            for i in range(32):
                language.append(dict(split=s, seed=seed, index=i, arm=arm, base=1., fresh=1.,
                                     full=1., forced=3., routed=False, injected=True, stress_delta_norm=2.))
        for case in schedule:
            for q, target in enumerate(case["targets"]):
                row = dict(split=s, seed=seed, target=target, symbolic=target, q=q, empty_verified=True,
                           **{k: case[k] for k in ("task", "a", "group")})
                for arm in audit.ARMS:
                    on = arm != "zero" and target is not None
                    y = target if on else [8]*4
                    if arm == "frozen" and q == 0 and case["task"] == "reverse":
                        y = [9]
                    row[arm] = y
                    row[arm + "_steps"] = steps(arm, y, on)
                rows.append(row)
    return rows, language, roles


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixtures()

    def test_complete_replay_and_separate_stress(self):
        rows, language, roles = self.data
        results = audit.assess(rows, language, roles)
        self.assertTrue(results["pass"])
        self.assertFalse(results["forced_pass"])
        self.assertTrue(results["capacity_pass"])
        self.assertEqual(json.loads(json.dumps(results, allow_nan=False)), results)
        items = audit.partition(rows)["A", 201]
        checks = audit.partition(roles)["A", 201]
        audit.replay_stratum(list(cases(book("A"))), items, checks, {})
        panel = results["panels"]["A/201"]
        audit.cross_check(items, panel)
        self.assertEqual(panel["tasks"]["reverse"]["latest"]["vs_frozen"]["ci95"], [1., 1.])
        self.assertIsNone(panel["capacity"]["61"]["active"]["exact"]["ci95"])
        self.assertEqual(panel["tasks"]["relations"]["joint"]["active"]["hits"], 24)

    def test_duplicate_missing_and_wrong_control(self):
        rows, language, roles = self.data
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], target=None)] + rows[1:]):
            with self.assertRaises(ValueError):
                audit.assess(bad, language, roles)
        with self.assertRaises(ValueError):
            audit.structure(roles[:1]*2)

    def test_tied_improvement_and_bad_selectors_are_failures(self):
        rows, language, roles = self.data
        same = [dict(r, frozen=r["active"], frozen_steps=[dict(step, member=None) for step in r["active_steps"]]) for r in rows]
        rejected = [dict(r, predicted=None) for r in roles]
        result = audit.assess(same, language, rejected)
        self.assertFalse(result["pass"])
        panel = result["panels"]["B/202"]
        self.assertFalse(panel["roles"]["pass"])
        self.assertFalse(panel["tasks"]["reverse"]["checks"]["revision_gain"])

    def test_member_activation_cursor_and_decoded_id(self):
        r = dict(active=[1, 2], active_steps=steps("active", [1, 2]))
        audit.check_steps(r, "active")
        for bad_step in (dict(member=False), dict(confidence=0.), dict(stop=1.),
                         dict(winner=3), dict(lead=-.1), dict(lead=float("nan"))):
            broken = copy.deepcopy(r)
            broken["active_steps"][0].update(bad_step)
            with self.assertRaises(ValueError):
                audit.check_steps(broken, "active")
        at_cap = dict(active=[8]*4, active_steps=steps("active", [8]*4, False))
        audit.check_steps(at_cap, "active")
        at_cap["active_steps"][3]["confidence"] = .5  # coverage alone cannot route
        audit.check_steps(at_cap, "active")

    def test_unbalanced_repetition_and_correct_pairing(self):
        rows = [{"group": 0, "score": 1}] * 100 + [{"group": 1, "score": 0}]
        output = audit.estimate(audit.clustered(rows, lambda r: r["score"]))
        self.assertEqual(output, dict(groups=2, mean=.5, ci95=[0., 1.]))
        expected = np.random.default_rng(210901).choice([0., .25, .75, 1.], size=(10000, 4))
        np.testing.assert_array_equal(audit.estimate([0., .25, .75, 1.])["ci95"],
                                      np.quantile(expected.mean(axis=1), [.025, .975]))

    def test_dictionary_reconstructs_deletion_from_observed_roles(self):
        schedule = list(cases(book("A")))
        locs = audit.expected_roles(schedule)
        delete = next(case for case in schedule if case["task"] == "delete")
        self.assertEqual(audit.symbolic(delete, locs), delete["targets"])
        store = delete["history"][0]
        locs[False, tuple(store["ids"])] = None
        self.assertEqual(audit.symbolic(delete, locs), [None, None])


if __name__ == "__main__":
    unittest.main()
