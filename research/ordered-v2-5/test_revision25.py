"""Post-run algebraic checks, independent of the fitted selectors or Qwen."""
import unittest

import torch
import paths25
from memory21 import ridge_update


class Revision(unittest.TestCase):
    def test_equal_weight_two_orders(self):
        dtype = torch.float64
        u = torch.tensor([[.6,.8]],dtype=dtype)
        x = torch.tensor([[1.,0.,1.]],dtype=dtype)
        y = torch.tensor([[0.,1.,1.]],dtype=dtype)
        def run(sequence):
            s = torch.cat([torch.zeros(3,2,dtype=dtype),4*torch.eye(2,dtype=dtype)])[None]
            for item in sequence:
                s = ridge_update(s,u,item,u.new_ones(1))
            return s
        left,right = run([x,y]),run([y,x])
        torch.testing.assert_close(left,right,atol=1e-13,rtol=1e-13)
        retrieval = left[0,:3] @ u[0]
        torch.testing.assert_close(retrieval,(x+y)[0]/2.25)
        self.assertAlmostEqual(float(retrieval[0]),float(retrieval[1]))
        restored = run([x,y,x])[0,:3] @ u[0]
        torch.testing.assert_close(restored,(2*x+y)[0]/3.25)
        self.assertGreater(float(restored[0]),float(restored[1]))


if __name__=="__main__":
    unittest.main()
