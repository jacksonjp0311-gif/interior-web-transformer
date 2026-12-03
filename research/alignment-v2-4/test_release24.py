import unittest
from release24 import decision, selectors


class Release(unittest.TestCase):
    def test_primary_cannot_substitute_for_extension(self):
        self.assertEqual(decision("FULL",{"status":"complete","qualified":False}),"PARTIAL")
        self.assertEqual(decision("FULL",{"status":"time_limit"}),"INCOMPLETE")
        self.assertEqual(decision("FULL",{"status":"complete","qualified":True}),"FULL")
        self.assertEqual(decision("HOLD",{"status":"blocked"}),"HOLD")

    def test_fixed_selectors(self):
        spec = dict(query=[0,10,1], facts={"0":[0,10,4],"1":[0,11,5,6]},targets=[[4],[5]])
        g = dict(extension={"position":spec},questions=[[0,10,1]])
        self.assertEqual(selectors(g,0),"same_key/same_value")
        self.assertEqual(selectors(g,1),"moved_key/moved_value")
        spec["query"][1] = 12
        self.assertEqual(selectors(g,0),"moved_key/same_value")


if __name__ == "__main__":
    unittest.main()
