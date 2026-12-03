"""Synthetic integrity fixtures. These tests never load the campaign books or model."""
import copy
from hashlib import sha256
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import independent30 as replay
from plan30 import cases
from test_audit26 import book, steps


def fixture(split, seed):
    data = book(split)
    data["language"] = [dict(ids=[20+i, 75+i, 500+i]) for i in range(32)]
    plans = list(cases(data))
    roles = [dict(split=split, seed=seed, ids=list(ids), query=query, expected=loc, predicted=loc)
             for (query, ids), loc in replay.old.expected_roles(plans).items()]
    rows = []
    for case in plans:
        for q, target in enumerate(case["targets"]):
            row = dict(split=split, seed=seed, q=q, query=case["queries"][q]["ids"],
                       empty_verified=True, abstain=target is None, target=target, symbolic=target,
                       **{k:case[k] for k in ("group", "task", "a")})
            for arm in replay.old.ARMS:
                on = arm != "zero" and target is not None
                pred = list(target) if on else [9]*4
                if arm == "frozen" and case["task"] == "reverse" and q == 0:
                    pred = [8]
                row[arm] = pred
                row[arm+"_steps"] = steps(arm, pred, on)
                if arm == "active":
                    for s in row["active_steps"]:
                        s.update(g=.75 if on else 0., alpha=1. if on else 0.,
                                 delta_norm=.75 if on else 0.)
            rows.append(row)
    language = [dict(split=split, seed=seed, index=i, arm="active", ids=p["ids"],
                     base=3., fresh=3., full=3., forced=3.125, calibrated_loss=3.1, kl=.2,
                     calibrated_kl=.15, peak_logit_change=.21, force_gain=1., changed_top=False,
                     injected=True, routed=False, stress_delta_norm=2., donor_group=(i%24)//2, donor_a=i%2)
                for i, p in enumerate(data["language"])]
    return data, plans, rows, roles, language


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = fixture("A", 201)

    def test_roundtrip_all_replicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            hashes = {}
            with gzip.open(path/"predictions.jsonl.gz", "wt", encoding="utf8") as p, \
                    (path/"roles.jsonl").open("w", encoding="utf8") as r, \
                    (path/"language.jsonl").open("w", encoding="utf8") as l:
                for split, seed in replay.old.STRATA:
                    data, _, rows, roles, lang = fixture(split, seed)
                    target = path/(split+".json")
                    target.write_bytes(json.dumps(data).encode())
                    hashes[target.name] = sha256(target.read_bytes()).hexdigest()
                    for f, items in ((p, rows), (r, roles), (l, lang)):
                        for item in items:
                            f.write(json.dumps(item)+"\n")
            (path/"sha256.json").write_bytes(json.dumps(hashes).encode())
            result = replay.audit(path, path)
            self.assertTrue(result["pass"])
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            panel = result["panels"]["A/201"]
            self.assertEqual(set(map(int, panel["capacity"])), set(replay.LOADS))
            self.assertIsNone(panel["capacity"]["61"]["active"]["exact"]["ci95"])
            self.assertEqual(panel["tasks"]["reverse"]["latest"]["vs_frozen"]["groups"], 12)
            (path/"A.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Changed token book"):
                replay.audit(path, path)

    def test_targets_are_reconstructed_even_if_labels_agree(self):
        data, plans, rows, roles, _ = self.dataset
        fake = copy.deepcopy(plans[0])
        fake["targets"][0] = [1445]
        changed = [dict(rows[0], target=[1445])]+rows[1:]
        with self.assertRaisesRegex(ValueError, "answer schedule"):
            replay.check_panel(data, [fake]+plans[1:], changed, roles, {})
        wrong = dict(rows[0], query=rows[1]["query"])
        with self.assertRaisesRegex(ValueError, "Question"):
            replay.check_panel(data, plans, [wrong]+rows[1:], roles, {})

    def test_missing_donor_and_wrong_role(self):
        data, plans, rows, roles, _ = self.dataset
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            replay.check_panel(data, plans, [r for r in rows if r["a"] == 0], roles, {})
        wrong = copy.deepcopy(plans[0])
        wrong["history"][0]["relation"] = wrong["history"][0]["key"]
        with self.assertRaisesRegex(ValueError, "Mislabeled"):
            replay.latest(data["markers"], wrong)

    def test_abstention_cannot_claim_a_lucky_native_continuation(self):
        data, plans, rows, roles, _ = self.dataset
        sample = next(r for r in rows if len(r["target"] or []) == 4 and r["task"] == "reverse")
        changed = dict(sample, abstain=True, active_steps=steps("active", sample["target"], False))
        for e in changed["active_steps"]:
            e.update(g=0., alpha=.1, delta_norm=0.)
        audited = replay.check_panel(data, plans, [changed if r is sample else r for r in rows], roles, {})
        lane = replay.old.lane(sample)
        same = next(r for r in audited if replay.old.lane(r) == lane)
        self.assertIsNone(same["active"])
        self.assertEqual(replay.old.exact(same, "active"), 0)
        self.assertEqual(changed["active"], changed["target"])

    def test_stress_requires_quarantine_and_payload_integrity(self):
        from panels26 import record
        with tempfile.TemporaryDirectory() as folder:
            path, digests, records = Path(folder), {}, []
            for split in ("A", "B"):
                b = book(split)
                for group in b["groups"]:
                    j, key, rel, v = (group[k] for k in ("group", "K", "R", "variant"))
                    q = record(b, key, rel, (), v^5)["ids"]
                    other = record(b, group["J"], rel, (), v^2)["ids"]
                    missing = record(b, key, group["T"], (), v)["ids"]
                    wrong = (group["A"] * 5)[:5]
                    x = record(b, key, rel, wrong[:4], v)
                    pos = x["value"][-1]+1
                    group.update(ambiguous=q+other, irrelevant=[99]+q,
                                 invalid=x["ids"][:pos]+wrong[4:]+x["ids"][pos:])
                    for name, ids, y in (("unrelated", other, group["U"]), ("recovered", q, group["A"]),
                                         ("rejected", q, None), ("wrong_relation", missing, None),
                                         ("irrelevant", group["irrelevant"], None),
                                         ("ambiguous", group["ambiguous"], None)):
                        emitted = y or [8]*4
                        events = steps("active", emitted, y is not None)
                        for e in events:
                            e.update(g=.9 if y else 0., alpha=1., delta_norm=1. if y else 0.,
                                     status="ok" if y else "quarantined" if name == "rejected" else "missing")
                        for seed in (201, 202):
                            records.append(dict(split=split, seed=seed, group=j, kind=name, query=ids,
                                                target=y, active=emitted, abstain=y is None, active_steps=events,
                                                rejection="selector", bank_unchanged=True, restore="ok",
                                                invalid=group["invalid"]))
                panel = path/(split+".json")
                panel.write_bytes(json.dumps(b).encode())
                digests[panel.name] = sha256(panel.read_bytes()).hexdigest()
            (path/"sha256.json").write_bytes(json.dumps(digests).encode())

            def check():
                (path/"rejections.jsonl").write_bytes("\n".join(map(json.dumps, records)).encode())
                return replay.stress(path, path)

            self.assertTrue(check()["pass"])
            records[0]["bank_unchanged"] = False
            self.assertFalse(check()["pass"])
            records[0]["bank_unchanged"] = True
            rejected = next(r for r in records if r["kind"] == "rejected")
            rejected["active_steps"][0]["status"] = "missing"
            self.assertFalse(check()["pass"])
            records[0]["invalid"] = []
            with self.assertRaisesRegex(ValueError, "mislinked"):
                check()

    def test_relevance_and_decoding_checks(self):
        row = self.dataset[2][0]
        for corruption in (dict(alpha=17.), dict(g=.49), dict(winner=8), dict(delta_norm=-1.),
                           dict(confidence=0.), dict(g=float("nan")), dict(member=False)):
            bad = copy.deepcopy(row)
            bad["active_steps"][0].update(corruption)
            with self.assertRaises(ValueError):
                replay.check_active(bad)
        with self.assertRaisesRegex(ValueError, "Abstention"):
            replay.check_active(dict(row, abstain=True))

    def test_inactive_forced_stress_and_poor_preservation_block(self):
        book, _, rows, _, lang = self.dataset
        bank = {(r["group"], r["a"]):r for r in rows if r["task"] == "reverse" and r["q"] == 0}
        for updates in (dict(injected=False, stress_delta_norm=0.), dict(forced=3.251)):
            report = replay.language_summary(book, [dict(r, **updates) for r in lang], bank)
            self.assertFalse(report["forced_pass"])
            self.assertTrue(report["pass"])
        self.assertFalse(replay.language_summary(book, [dict(r, routed=True) for r in lang], bank)["pass"])
        for updates in (dict(force_gain=.25), dict(donor_group=88), dict(ids=[12, 13])):
            with self.assertRaises(ValueError):
                replay.language_summary(book, [dict(lang[0], **updates)]+lang[1:], bank)


if __name__ == "__main__":
    unittest.main()
