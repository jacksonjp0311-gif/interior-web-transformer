"""Artificial receipts only. Neither the sealed books nor Qwen are accessed."""
import copy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import verify31 as v
from panels26 import record
from test_independent30 import fixture, steps


def decorate(row, legacy):
    row = copy.deepcopy(row)
    if "zero" in row:
        row.update(reset=row["zero"], reset_verified=True)
    for s in row["active_steps"]:
        s.setdefault("status", "ok" if s["member"] else "missing")
        s.update(g=float(s["active"]), delta_norm=float(s["active"]),
                 alpha=(19. if legacy else 1.) if s["active"] else 0.)
        if legacy:
            s["background"] = .8 if s["active"] else 1.
    return row


def rejection_fixture(book, seed):
    out = []
    for g in book["groups"]:
        j, key, rel, variant = (g[k] for k in ("group", "K", "R", "variant"))
        q = record(book, key, rel, (), variant ^ 5)["ids"]
        other = record(book, g["J"], rel, (), variant ^ 2)["ids"]
        missing = record(book, key, g["T"], (), variant)["ids"]
        long = (g["A"] * 5)[:5]
        rec = record(book, key, rel, long[:4], variant)
        end = rec["value"][-1]+1
        g.update(ambiguous=q+other, irrelevant=[99]+q,
                 invalid=rec["ids"][:end]+long[4:]+rec["ids"][end:])
        for kind, ids, y in (("unrelated", other, g["U"]), ("recovered", q, g["A"]),
                             ("rejected", q, None), ("wrong_relation", missing, None),
                             ("irrelevant", g["irrelevant"], None), ("ambiguous", g["ambiguous"], None)):
            trace = steps("active", y or [8]*4, y is not None)
            if kind == "rejected":
                for s in trace:
                    s["status"] = "quarantined"
            out.append(dict(split=book["split"], seed=seed, group=j, kind=kind, query=ids,
                            target=y, active=y or [8]*4, abstain=y is None, active_steps=trace,
                            rejection="selector", bank_unchanged=True, restore="ok", invalid=g["invalid"]))
    return out


def receipts(book, seed, plans):
    out = []
    for c in plans:
        sizes, writes = {}, []
        for r in c["history"]:
            key = (r["ids"][r["key"]], r["ids"][r["relation"]])
            if r.get("delete"):
                del sizes[key]
            else:
                sizes[key] = len(r["value"])
            n = sum(sizes.values())
            writes.append(["ok", n, len(sizes)])
        out.append(dict(split=book["split"], seed=seed, group=c["group"], task=c["task"], a=c["a"],
                        writes=writes, geometry=dict(bytes=515636, condition=1., exact_collisions=0,
                                                     n=n, facts=len(sizes))))
    return out


def make_archive(folder):
    hashes = {}
    for arm in ("v26", "v30"):
        (folder / arm).mkdir()
    for split, seed in v.STRATA:
        book, plans, rows, roles, language = fixture(split, seed)
        stress = rejection_fixture(book, seed)
        tx = receipts(book, seed, plans)
        for arm in ("v26", "v30"):
            legacy = arm == "v26"
            lang = [dict(r, force_gain=19. if legacy else 1., force_background=.8 if legacy else 1.,
                         calibrated_gain=.75) for r in language]
            files = {"predictions.jsonl.gz": [decorate(r, legacy) for r in rows],
                     "rejections.jsonl": [decorate(r, legacy) for r in stress],
                     "roles.jsonl": roles, "language.jsonl": lang, "transactions.jsonl": tx}
            for name, data in files.items():
                opener = gzip.open if name.endswith(".gz") else open
                with opener(folder / arm / name, "at", encoding="utf8") as f:
                    for r in data:
                        f.write(json.dumps(r)+"\n")
        path = folder / (split+".json")
        path.write_bytes(json.dumps(book).encode())
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    (folder / "sha256.json").write_bytes(json.dumps(hashes).encode())


class VerifyTests(unittest.TestCase):
    def test_full_audit_and_preservation_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            make_archive(folder)
            got = v.audit(folder, folder)
            self.assertTrue(got["v26"]["pass"] and got["v30"]["pass"] and got["pass"])
            self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)
            self.assertEqual(v.v30.MAX_ALPHA, 16)
            cell = got["paired"]["A/201"]
            self.assertEqual(cell["tasks"]["reverse"]["all"],
                             dict(groups=12, n=48, mean=0., ci95=[0., 0.]))
            self.assertIsNone(cell["tasks"]["load61"]["all"]["ci95"])
            self.assertEqual(cell["language"]["forced"]["groups"], 32)
            self.assertEqual(cell["controls"]["reset_hits"], cell["controls"]["disabled_hits"])
            self.assertGreater(cell["controls"]["rows_per_reader"], cell["controls"]["positive"])
            self.assertEqual(got["v26"]["panels"]["A/201"]["tasks"]["reverse"]
                             ["latest"]["vs_frozen"]["ci95"], [1., 1.])
            for arm, field in (("v26", "calibrated_loss"), ("v30", "forced")):
                path = folder / arm / "language.jsonl"
                rows = v.lines(path)
                for r in rows:
                    if (r["split"], r["seed"]) == ("A", 201):
                        # Mean less than .25, upper limit greater than .25.
                        r[field] = r["base"] + (.4 if r["index"] < 16 else .08)
                path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
            got = v.audit(folder, folder)
            self.assertFalse(got["pass"])
            self.assertFalse(got["v26"]["calibrated_pass"])
            self.assertTrue(got["v26"]["forced_pass"])
            self.assertFalse(got["v30"]["forced_pass"])

    def test_swap_sign_and_abstention(self):
        rows = fixture("A", 201)[2]
        a = [decorate(r, True) for r in rows if r["task"] == "reverse"]
        b = [decorate(r, False) for r in rows if r["task"] == "reverse"]
        table = {v.lane(r): r for r in a}
        for r in b:
            group, task, x, q = v.lane(r)
            donor = table[group, task, 1-x, q]
            r["active"] = donor["target"]
            for event, token in zip(r["active_steps"], r["active"], strict=True):
                event["winner"] = token
        result = v.contrasts(a, list(reversed(b)))["reverse"]
        self.assertEqual(result["latest"]["ci95"], [1., 1.])
        self.assertEqual(result["swapped"]["ci95"], [-1., -1.])
        self.assertIsNone(v.answer(dict(a[0], abstain=True)))

    def test_changed_controls_and_mismatched_reads(self):
        row = fixture("A", 201)[2][0]
        a, b = decorate(row, True), decorate(row, False)
        for bad in (dict(b, reset=[1]), dict(b, reset_verified=False), dict(b, frozen=[2])):
            with self.assertRaises(ValueError):
                v.contrasts([a], [bad])
        b["active_steps"][0]["confidence"] += .01
        with self.assertRaisesRegex(ValueError, "bank read"):
            v.check_reads(a, b)
        a["active_steps"][0]["g"] = .9
        with self.assertRaisesRegex(ValueError, "B_gate route"):
            v.check_reads(a, b)

    def test_alpha_bound_is_arm_specific(self):
        row = decorate(fixture("A", 201)[2][0], True)
        v.historical_checks().check_active(row)
        with self.assertRaisesRegex(ValueError, "registered bounds"):
            v.v30.check_active(row)
        row["active_steps"][0]["alpha"] = float("inf")
        with self.assertRaisesRegex(ValueError, "read scalars"):
            v.historical_checks().check_active(row)


if __name__ == "__main__":
    unittest.main()
