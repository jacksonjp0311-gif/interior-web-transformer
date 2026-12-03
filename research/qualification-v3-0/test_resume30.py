"""Check that only the startup path changes after the frozen selection."""
import ast
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent


class Startup(unittest.TestCase):
    def test_same_evaluation_and_no_fit(self):
        reg,cont=[(HERE/file).read_text(encoding="utf8") for file in ("run30.py","resume30.py")]
        start='        tick("frozen")'
        self.assertEqual(reg[reg.index(start):],cont[cont.index(start):])
        self.assertNotIn("fit(",cont)
        fn=next(x for x in ast.parse(cont).body if isinstance(x,ast.FunctionDef) and x.name=="main")
        aliases=[name.asname or name.name for node in ast.walk(fn) if isinstance(node,ast.ImportFrom)
                 for name in node.names]
        self.assertNotIn("Memory",aliases)
        self.assertIn("PriorMemory",aliases)
