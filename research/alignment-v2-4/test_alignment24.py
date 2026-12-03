"""Sanity checks for the offline decomposition, including strict boundaries."""
import copy
import unittest
from verify_alignment24 import verify_vector


class ScalarReplay(unittest.TestCase):
    def record(self):
        # v=(1,0), r=(3,4), h=(0,-4), z=h+r=(3,0).
        scores = dict(winner=0, rank=1, target_logit=3., rival=1, rival_logit=2., margin=1.)
        return dict(token=0, c=3., rv_dot=3., r_norm=5., v_norm=1., cosine=.6,
                    error_norm=4., alpha=1., background=1., h_norm=4., he_dot=-16.,
                    perturbation_norm=0., blend_roundoff=0., gamma=.25, direction_certified=True,
                    raw_sufficient=False, blend_sufficient=True, retrieval=scores,
                    control=copy.copy(scores), gain_only=copy.copy(scores))

    def test_cancellation_and_inconsistent_arithmetic(self):
        d = self.record()
        verify_vector(d)
        for key, value in (("he_dot",16.),("c",4.),("cosine",.5),("raw_sufficient",True)):
            with self.assertRaises(ValueError):
                verify_vector({**d, key:value})

    def test_strict_certificate_and_head_tie(self):
        d = self.record()
        d["blend_roundoff"] = .75
        with self.assertRaises(ValueError):
            verify_vector(d)
        d["blend_sufficient"] = False
        d["control"].update(rival_logit=3., margin=0.)
        verify_vector(d)
        d["control"].update(winner=1,rank=2)
        with self.assertRaises(ValueError):
            verify_vector(d)


if __name__ == "__main__":
    unittest.main()
