"""Synthetic fixtures for sealed scoring, donor pairing and portable recount."""
import copy
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

import torch
import torch.nn.functional as F

import qualification24 as scoring
import verify24 as replay
from diagnose24 import diagnose
from reader24 import Memory, Reader, Reader22
from store24 import OfflineCache
from test_fit21 import Runtime, book


class Synthetic(Runtime):
    """Generate sparse scores at native output shape without any model files."""
    width = 2048

    def vector(self, tok):
        return F.one_hot(torch.tensor(tok), num_classes=self.width).float()

    def head(self, states):
        return F.pad(states, (0, 248320-self.width), value=-20.)


class StubGeometry:
    def __init__(self, runtime):
        self.rt = runtime

    def diagnose(self, ids, vectors):
        return [{"gamma": 0., "certified": False, "rank": 1, "native_margin": 0.,
                 "winner": int(v.argmax())} for v in vectors]

    def encode(self, ids):
        b = torch.stack([self.rt.vector(tok) for tok in ids])
        c = torch.roll(b, 1, 1)
        metadata = [{"token": tok, "B": rb, "C": rc} for tok, rb, rc in
                    zip(ids, self.diagnose(ids,b), self.diagnose(ids,c), strict=True)]
        return b, c, metadata


def fixture():
    panel = book("A", 15)
    panel["groups"] = panel["groups"][:2]
    runtime = Synthetic()
    cache = OfflineCache(runtime, StubGeometry(runtime), "A", io.StringIO())
    models = {}
    for seed in (201, 202):
        old = Reader22(Memory(runtime.width, "ridge62", "corrected", seed), "D")
        for arm in scoring.ARMS:
            models[f"{arm}.{seed}"] = Reader(old, arm).eval().requires_grad_(False)
    return panel, runtime, cache, models


class QualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_paired_cell_with_offline_diagnostics_and_independent_replay(self):
        panel, runtime, cache, models = fixture()
        self.assertEqual(set(models), replay.LABELS)
        history = []
        cells = scoring.evaluate(runtime, models, panel, history.append, facts=2, delay=2,
                                 interference="competing", cache=cache, deadline=time.monotonic()+60,
                                 diagnose=diagnose)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)/"native.jsonl"
            raw.write_text("".join(json.dumps(row)+"\n" for row in history), encoding="utf8")
            books = {"A": (panel, {g["group"]:g for g in panel["groups"]})}
            trials, _, _, timings, matched = replay.raw_lanes(raw, books, False)
        self.assertEqual(timings, {"timing": 10})
        self.assertEqual(matched, 16)
        rebuilt = {label: replay.old.rebuild_cell(trials["A", "2/2/competing", label]) for label in models}
        replay.old.same(cells, rebuilt, "Synthetic independent gate inputs")
        delta = scoring.contrasts(cells)
        for seed in (201, 202):
            values, joint = replay.contrasts(rebuilt, trials, "A", "2/2/competing", seed)
            replay.old.same(values, delta[str(seed)], "All independent contrasts")
            self.assertEqual(len(joint), 10)
        lanes = trials["A", "2/2/competing", "C_direct.201"]
        corrupted = dict(lanes)
        corrupted[0,0,0] = (*lanes[0,0,0][:3], ("fabricated",))
        with self.assertRaisesRegex(ValueError, "Swapped bank"):
            replay.old.rebuild_cell(corrupted)

    def test_single_fact_uses_asked_key_after_physical_reordering(self):
        panel, runtime, cache, models = fixture()
        history = []
        scoring.evaluate(runtime, {"B_direct.201": models["B_direct.201"]}, panel, history.append, facts=1,
                         delay=0, interference="immediate", cache=cache, deadline=None, diagnose=diagnose)
        trials = [r for r in history if r["type"] == "trial"]
        self.assertEqual(len(trials), 4)
        for row in trials:
            self.assertEqual(row["storage"]["fact_step"], 0)
            self.assertEqual(row["alignment"]["token"], row["target"])
            self.assertEqual(row["scores"]["zero"], row["scores"]["none"])

    def test_broader_controls_execute_both_native_paths(self):
        panel = book("A", 15)
        for i in range(8, 12):
            extra = copy.deepcopy(panel["groups"][0])
            extra["group"] = i
            panel["groups"].append(extra)
        for delay, noise, n in ((0, "immediate", 12), (32, "competing", 4)):
            runtime, rows, inputs = Runtime(), [], []
            native = runtime.native

            def track(sequences):
                inputs.append(sequences)
                return native(sequences)

            runtime.native = track
            counts = scoring.reference(runtime, panel, 2, delay, noise, rows.append, None)
            self.assertEqual(len(inputs), 2)
            self.assertEqual(inputs[0], inputs[1])
            self.assertEqual(counts["intact"], counts["replay"])
            self.assertEqual(counts["intact"]["n"], n*4)
            self.assertTrue(all(x == 523280 for x in rows[1]["per_request_payload_bytes"]))
            self.assertTrue(all(x < 523280 for x in rows[0]["per_request_payload_bytes"]))

    def test_joint_floor_applies_even_when_individual_gate_passes(self):
        high = {"mean": .9, "ci95": [.8, 1.]}
        cell = {"groups": [0,1], "group_full": [1., .875], "own_full": high, "D": high,
                "joint": {"mean": .75}, "gains": {"swapped_full": high, "zero_full": high}}
        panel = {"cells": {ident: {"B_gate.201": cell} for ident in replay.prev.CONDITIONS},
                 "language": {"B_gate.201": {"pass": True}}}
        flags = scoring.gates(panel, "B_gate", 201)
        self.assertTrue(flags["cells"]["2/0/immediate"]["accuracy_pass"])
        self.assertFalse(flags["cells"]["2/0/immediate"]["binding_pass"])
        self.assertFalse(flags["pass"])

    def test_extension_replay_checks_paired_free_running_gate(self):
        groups = {g: {"extension": {"position": {"targets": [[1],[2]]},
                                    "two_token": {"targets": [[1,3],[2,4]]}}} for g in range(8)}
        books = {s: ({},groups) for s in ("A","B")}
        rows, hits, contrasts = [], {}, {}
        for split in books:
            for seed in scoring.score.SEEDS:
                for task in ("position","two_token"):
                    case = f"{split}/{seed}/{task}"
                    contrasts[case] = {name: {"mean": 1., "ci95": [1.,1.]} for name in ("swapped","zero")}
                    for bank in ("correct","swapped","zero"):
                        hits[case+"/"+bank] = 16 if bank == "correct" else 0
                        for gid, group in groups.items():
                            targets = group["extension"][task]["targets"]
                            for a in (0,1):
                                generated = [0]*len(targets[a]) if bank == "zero" else targets[a ^ (bank == "swapped")]
                                rows.append(dict(split=split, seed=seed, task=task, group=gid, assignment=a, bank=bank,
                                                 generated=generated, target=targets[a], exact=generated==targets[a]))
        summary = dict(status="complete", trials=len(rows), hits=hits, contrasts=contrasts, qualified=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"extended_predictions.jsonl"
            raw.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
            receipt = root/"extension.json"
            receipt.write_text(json.dumps(summary), encoding="utf8")
            self.assertTrue(replay.extension_replay(root, "FULL", books)["qualified"])
            receipt.write_text(json.dumps({**summary,"qualified":False}), encoding="utf8")
            with self.assertRaisesRegex(ValueError,"qualification mismatch"):
                replay.extension_replay(root, "FULL", books)

    def test_storage_cross_checks_reject_mismatches(self):
        rows = {arm: ("same", arm[0]) for arm in scoring.ARMS}
        replay.check_storage_pair({0:rows}, True)
        for bad in (("different", "C"), ("same", "B")):
            with self.assertRaises(ValueError):
                replay.check_storage_pair({0:{**rows, "C_gate": bad}}, True)


if __name__ == "__main__":
    unittest.main()
