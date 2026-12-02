"""Small deterministic head fixtures. No checkpoint, downloads, decoder or training."""
import math
import unittest

import numpy as np
import torch

from oracle19 import DenseHead, GGUFHead, qualify_batch, readout


class OracleTests(unittest.TestCase):
    @staticmethod
    def run_case(W, b, z, y, **kwargs):
        head = DenseHead(torch.tensor(W, dtype=torch.float32), b)
        z = torch.tensor([z], dtype=torch.float32)
        return qualify_batch(head, z, [y], intact_z=z, packet_z=z, **kwargs)[0]

    def test_known_solution_with_bias_active_orthogonal_faces(self):
        # y=0 has zero row. Its two rivals imply x_1 >= 2 and x_2 >= 3.
        r = self.run_case([[0, 0], [-1, 0], [0, -1]], [0, 1, 2], [0, 0], 0, foils=[1])
        self.assertEqual(r["status"], "CERTIFIED")
        self.assertAlmostEqual(r["certificate"]["norm"], math.sqrt(13), places=3)
        self.assertEqual(r["native"]["reset"]["rank"], 3)
        self.assertEqual(r["native"]["oracle"]["rank"], 1)
        self.assertLessEqual(r["max_violation"], 0)
        w = r["certificate"]["witness"]
        alpha = np.asarray(w["alpha"])
        G = np.asarray(w["gram"])
        b = np.asarray(w["rhs"])
        self.assertTrue(np.all(alpha >= 0))
        p = 0.5 * alpha @ G @ alpha
        self.assertAlmostEqual(p, r["certificate"]["primal_half_norm_sq"])
        self.assertAlmostEqual(alpha @ b - p, r["certificate"]["dual_half_objective"])

    def test_already_feasible_and_null_geometry(self):
        r = self.run_case([[1], [0], [-1]], None, [2], 0, foils=[1])
        self.assertEqual(r["status"], "CERTIFIED")
        self.assertEqual(r["certificate"]["norm"], 0)
        self.assertEqual(r["certificate"]["witness"]["rivals"], [])
        self.assertIsNone(r["geometry"]["packet"]["cosine"])
        self.assertEqual(r["native"]["reset"]["foil_margin"], 2)

    def test_infeasible_identical_rows(self):
        r = self.run_case([[1], [1]], [0, 1], [0], 0)
        self.assertEqual(r["status"], "INFEASIBLE")
        self.assertEqual(r["conflicting_rival"], 1)
        self.assertEqual(r["contradictory_rhs"], 2)

    def test_empty_region_without_duplicate_never_certified(self):
        r = self.run_case([[0], [-1], [1]], None, [0], 0)
        self.assertEqual(r["status"], "BLOCKED")

    def test_different_lexical_priors_and_nonzero_reset(self):
        head = DenseHead(torch.eye(3), [.3, .5, -.7])
        reset = torch.tensor([[2., 0., 1.], [0., 1., 2.]])
        intact = torch.tensor([[.1, 5., 1.], [0., 1., 5.]])
        observed = {name: head.score(batch, torch.float32) for name, batch in
                    (("intact", intact), ("packet", reset), ("reset", reset))}
        r = qualify_batch(head, reset, [1, 2], intact_z=intact, packet_z=reset,
                          foils=[0, 1], observed_logits=observed)
        self.assertEqual([a["status"] for a in r], ["CERTIFIED"] * 2)
        self.assertEqual([a["native"]["oracle"]["winner"] for a in r], [1, 2])
        self.assertGreater(r[0]["geometry"]["intact"]["cosine"], 0)
        self.assertEqual(r[0]["geometry"]["packet"]["norm"], 0)
        self.assertEqual(r[0]["max_capture_logit_error"]["reset"], 0)
        self.assertEqual(r[0]["shared_batch_cost"]["batch_cases"], 2)

    def test_model_forward_mismatch_is_invalid(self):
        head = DenseHead(torch.eye(2))
        x = torch.tensor([[0., 1.]])
        observed = dict(reset=x, intact=x, packet=x.flip(1))
        r = qualify_batch(head, x, [0], intact_z=x, packet_z=x, observed_logits=observed)[0]
        self.assertEqual(r["status"], "INVALID")
        self.assertEqual(r["reason"], "native_capture_mismatch")

    def test_constraints_from_outside_original_top_eight(self):
        # Initially top eight rivals constrain x1. A lower ninth then outranks
        # the target and requires a distinct second component in the solution.
        W = [[0, 0]] + [[-1, 0]] * 8 + [[1, -1]]
        r = self.run_case(W, [0] + [1] * 8 + [-1.5], [0, 0], 0)
        self.assertEqual(r["status"], "CERTIFIED")
        self.assertGreaterEqual(r["cutting_rounds"], 2)
        self.assertIn(9, r["certificate"]["witness"]["rivals"])
        self.assertAlmostEqual(r["certificate"]["norm"], 2.5, places=3)

    def test_repeated_native_ties_and_resource_limit(self):
        self.assertEqual(readout(torch.tensor([2., 2., 2.]), 1, 2)["rank"], 2)
        r = self.run_case([[1], [0]], None, [0], 1, allow=lambda: False)
        self.assertEqual(r["status"], "BLOCKED")
        self.assertEqual(r["shared_batch_cost"]["full_vocabulary_sweeps"], 0)

    def test_gguf_cache_uses_native_head_name_and_row_blocks(self):
        class Store:
            shapes = {"output.weight": (3, 2)}
            def tensor(self, name, selection, dtype):
                self.request = (name, selection.start, selection.stop)
                return torch.tensor([[1, 0], [0, 1], [-1, 2]], dtype=dtype)[selection]
        class Model:
            head = "output.weight"
            store = Store()
            class config:
                vocab_size = 3
        head = GGUFHead(Model())
        self.assertEqual(Model.store.request, ("output.weight", 0, 3))
        self.assertTrue(torch.equal(head.score(torch.tensor([[2., 3.]]), torch.float32),
                                    torch.tensor([[2., 3., 4.]])))


if __name__ == "__main__":
    unittest.main()
