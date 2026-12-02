"""Pin the handling of the joint gate and exact frozen-reader comparisons."""
import copy
import unittest
from pathlib import Path
import sys
import paths22
import qualification21 as scoring
from qualification22 import contrasts,CONDITIONS

class Gates(unittest.TestCase):
    def test_condition_grid(self):
        self.assertEqual(len(CONDITIONS),28)
        self.assertEqual(len(set(CONDITIONS)),28)
        self.assertEqual(sum(d==0 for s,n,d,c in CONDITIONS),4)

    def test_positive_interaction_cannot_pass_with_one_answer(self):
        stat={"mean":.4,"ci95":[.2,.5]}
        cell={"groups":[0,1],"group_full":[.5,.5],"own_full":stat,"joint":{"mean":.5},
              "D":{"ci95":[.2,1.1]},"gains":{"swapped_full":stat,"zero_full":stat}}
        model={"selected.201":cell}
        panel={"cells":{"2/0/immediate":model,"2/32/competing":model},
               "language":{"selected.201":{"pass":True}}}
        gates=scoring.evaluate_gates(panel,201)
        delayed=gates["cells"]["2/32/competing"]
        self.assertTrue(delayed["retention_pass"] and delayed["bank_specific_pass"])
        self.assertFalse(delayed["accuracy_pass"] or delayed["binding_pass"] or gates["pass"])
    def test_identical_inputs_have_zero_delta(self):
        x={"groups":[0,1,2],"group_full":[.5,.25,0.],"group_nll":[1.,2.,3.],"group_margin":[0.,1.,2.]}
        c={f"{r}.{s}":copy.deepcopy(x) for r in ("inherited","selected","v21") for s in (201,202)}
        for comps in contrasts(c).values():
            for results in comps.values():
                self.assertTrue(all(v=={"mean":0.,"ci95":[0.,0.]} for v in results.values()))
        c["v21.201"]["groups"].reverse()
        with self.assertRaises(ValueError):contrasts(c)
if __name__=="__main__":unittest.main()
