"""Regression checks for the offline correction; no Qwen forwards."""
import copy
from pathlib import Path
import shutil
import tempfile
import unittest

import verify_archive as v


class ArchiveCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = v.read(v.ARCHIVE/"panels/dev.json")
        cls.ctxs = {g["context_id"]:g for g in cls.panel["contexts"]}
        cls.report = v.recount()

    def test_reversed_statement_order(self):
        ctx = self.ctxs[0]
        self.assertEqual(ctx["form"]["A"]["key_order"], [1, 0])
        self.assertEqual(v.bound_target(ctx, "A", 0), ctx["values"][0])
        self.assertEqual(v.bound_target(ctx, "C", 1), ctx["values"][0])

    def test_as_written_order(self):
        ctx = self.ctxs[2]
        self.assertEqual(ctx["form"]["A"]["key_order"], [0, 1])
        self.assertEqual(v.bound_target(ctx, "A", 0), ctx["values"][0])
        self.assertEqual(v.bound_target(ctx, "C", 0), ctx["values"][1])

    def test_reject_wrong_stored_sentence(self):
        ctx = copy.deepcopy(self.ctxs[0])
        ctx["form"]["A"]["histories"].reverse()
        with self.assertRaises(ValueError):
            v.bound_target(ctx, "A", 0)

    def test_crossed_recount_against_archive(self):
        result = self.report["crossed_intact"]
        self.assertEqual((result["legacy_hits"]["count"], result["unrestricted_hits"]["count"],
                          result["restricted_hits"]["count"], result["mislabels"]), (14, 5, 8, 16))
        self.assertEqual(result["unrestricted_hits"]["ci95"], [.03125, .28125])
        self.assertAlmostEqual(result["D"]["mean"], -.8206869959831238, places=10)

    def test_swapped_winner_scored_for_recipient(self):
        scores = {str(i):0 for i in range(32)}
        scores.update({"4":1,"5":3})
        row = {"winner":5, "restricted_winner":5, "true_id":5, "foil_id":4, "candidate_logits":scores}
        self.assertEqual(v.fixed_outcome(row, 4, 5), (0,0,-2))
        self.assertEqual(v.fixed_outcome(row, 5, 4), (1,1,2))

    def test_counterfactual_margin(self):
        m = self.report["packet_fixed_recipient"]["paired"]["own_minus_swapped"]["recipient_margin"]
        self.assertAlmostEqual(m["mean"], -.008405417203903198)
        self.assertLess(m["ci95"][0], 0)
        self.assertGreater(m["ci95"][1], 0)

    def test_oracle_alone_cannot_license_bridge(self):
        sites = {site:{"status":"FAIL"} for site in v.SITES}
        sites[v.ORACLE]["status"] = "ORACLE_ONLY"
        self.assertEqual(v.derive_decision(1, True, sites)["failure"], "no_qualifying_causal_site")
        sites[v.SITES[0]]["status"] = "PASS"
        self.assertEqual(v.derive_decision(1, True, sites)["failure"], "bridge_evidence_required")
        self.assertEqual(v.derive_decision(1, False, sites)["failure"], "final_norm_wiring")

    def test_reject_duplicate_or_missing_control(self):
        rows = v.lines(v.ARCHIVE/"development/predictions.jsonl")
        causal = v.lines(v.ARCHIVE/"development/causal.jsonl")
        with self.assertRaises(ValueError):
            v.causal(self.ctxs, rows, causal[:-1])
        with self.assertRaises(ValueError):
            v.causal(self.ctxs, rows, causal + causal[:1])

    def test_packet_passes_and_input_lengths(self):
        r = self.report["resources"]
        self.assertEqual((r["native_forwards"],r["packet_forwards"],r["total_forwards"]),(344,40,384))
        self.assertEqual((r["native_positions"],r["packet_positions"],r["total_positions"]),(4352,232,4584))

    def test_wrong_checkout_bytes_fail_closed(self):
        manifest = v.read(v.HERE/"canonical_sha256.json")
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            for subdir in ("panels", "development"):
                shutil.copytree(v.ARCHIVE/subdir, dest/subdir)
            p = dest/"panels/train.json"
            p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
            with self.assertRaisesRegex(ValueError, "Canonical byte mismatch"):
                v.verify_files(dest, manifest)

    def test_original_mixed_hash_disposition(self):
        manifest = v.read(v.HERE/"canonical_sha256.json")
        types = [row["legacy_eol"] for row in manifest["files"].values() if "legacy_eol" in row]
        self.assertEqual(sorted(types), ["CRLF"]*4+["LF"]*4)
        self.assertEqual(self.report, v.read(v.HERE/"corrected_summary.json"))


if __name__ == "__main__":
    unittest.main()
