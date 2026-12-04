import unittest
from unittest.mock import patch
import numpy as np
from geometry33 import adequate,rotate,coefficients,decompose,report,NAMES
from paths33 import V30
from development33 import calibrate,evaluate,compare


class Geometry(unittest.TestCase):
    def test_rotation(self):
        keys=[(g,i//2,i%2) for g in range(4) for i in range(4)]
        for s in (keys,keys[:5]+keys[8:10]+keys[-1:]):
            self.assertTrue(adequate(s))
            self.assertEqual(sorted(rotate(s)),s)
            self.assertTrue(all(x[0]!=y[0] for x,y in zip(s,rotate(s))))
        with self.assertRaises(ValueError):
            rotate(keys[:8])

    def test_decomposition(self):
        # Y=(e1,e2,e1), reset features constant, f=e1.
        c=np.array([[1.,0.,1.],[0.,1.,0.],[1.,0.,1.]])
        a=decompose(["x"]*3,c,[0,2,0])
        self.assertAlmostEqual(a["within"],4/9)
        self.assertAlmostEqual(a["map_error"],2/9)
        self.assertAlmostEqual(decompose("abc",c,[0,2,0])["within"],0)

    def test_ridge(self):
        rec=dict(gram=np.eye(3).tolist(),fit=[0.,1.,0.],shuffle=[0.,0.,1.])
        w=coefficients([rec]*12)
        np.testing.assert_allclose(w["fit"],np.array([.01,1.,0.])/1.01)
        np.testing.assert_allclose(w["shuffle"],np.array([.01,0.,1.])/1.01)
        self.assertEqual(coefficients([])["fit"],coefficients([])["shuffle"])

    def test_receipts(self):
        import torch
        z=torch.eye(3)[None,:,:].repeat(2,1,1)
        keys=[(0,0,0),(1,0,0)]
        rows=[dict(group=i,a=0,q=0) for i in range(2)]
        example=compare(rows,z,{n:z[:,:,0] for n in NAMES},dict(zip(keys,z[:,:,1])))
        data=report(example,keys,dict(fit=[0,1,0],shuffle=[1,0,0]))
        self.assertEqual(data["errors"]["fit"]["mean"],0.)
        self.assertEqual(data["differences"]["fit-reset"]["mean"],-2.)
        self.assertIsNone(report(dict(rows=[],cosines=[]),[],{}))

    def test_split_boundaries(self):
        for split in ("A","B","dev"):
            with self.assertRaises(ValueError):
                calibrate(None,None,dict(split=split),{},None,None)
        for split in ("A","B","train"):
            with self.assertRaises(ValueError):
                evaluate(None,None,None,dict(split=split),{},None,None,None,None)

    def test_no_calibration_fallback(self):
        with patch("development33.inputs",side_effect=AssertionError):
            x=calibrate(None,None,dict(split="train",groups=list(range(12))),
                        dict(canonical={},literal={}),None,None)
        self.assertIsNone(x["mode"])
