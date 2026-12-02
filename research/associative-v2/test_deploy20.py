"""Run the public deployment entry points against the deterministic hybrid fixture."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from deploy20 import StreamMemory, benchmark, _pack_replay, _unpack_replay
from memory20 import Memory, features, write_features
from runtime20 import Runtime
from test_runtime20 import Base, OldWeb


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        base = Base()
        self.runtime = Runtime(base, OldWeb(base), head_weight=base.weights)
        self.model = Memory(8, seed=211, key_dim=4, rank=2).eval()
        self.group = dict(group=4, order=[3,1,2,0], facts={"0":[[2,4,7],[2,6,12],[2,8,13],[2,10,11]]},
                          questions=[[2,4,3],[2,6,3]], values=[7,12], candidates=[3,7,12,21])

    def test_real_stream_parity_reset_and_read_only_state(self):
        stream = StreamMemory(self.runtime,self.model)
        expected = self.model.initial(1)
        for chunk in self.group["facts"]["0"][:2]:
            f = write_features(self.runtime,[chunk])
            expected=self.model.write(expected,f.key,f.value,f.context)
            stream.store(chunk)
        self.assertTrue(torch.equal(stream.state,expected))
        saved=stream.state.clone()
        q = self.group["questions"][0]
        f = features(self.runtime,[q])
        expected_logits=self.runtime.head(self.model.query(expected,f.key,f.context))[0]
        torch.testing.assert_close(stream.recall(q),expected_logits)
        self.assertTrue(torch.equal(stream.state,saved))
        self.assertFalse(stream.recall(q).requires_grad)
        self.assertEqual(stream.state_bytes,8*4*4)
        self.assertFalse(hasattr(stream,"__dict__"))
        stream.reset()
        torch.testing.assert_close(stream.recall(q),self.runtime.native([q])[0])
        self.assertEqual(stream.state.count_nonzero().item(),0)

    def test_independent_streams_do_not_share_matrix(self):
        left=StreamMemory(self.runtime,self.model)
        right=StreamMemory(self.runtime,self.model)
        left.store([2,5,11])
        self.assertEqual(right.state.count_nonzero().item(),0)
        self.assertGreater(left.state.count_nonzero().item(),0)

    def test_ring_layout_overflow_and_empty_capacity(self):
        for size,used,want in ((8,8,[]),(16,16,[4,5]),(28,28,[1,2,3,4,5]),(19,16,[4,5])):
            ring=_pack_replay([[1,2],[3,4,5]],size)
            self.assertEqual(ring.nbytes,used)
            self.assertEqual(_unpack_replay(ring),want)

    def test_uncached_serial_benchmark_and_fresh_destination(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"costs.json"
            r=benchmark(self.runtime,self.model,self.group,p)
            self.assertEqual(json.loads(p.read_bytes()),r)
            with self.assertRaises(FileExistsError):
                benchmark(self.runtime,self.model,self.group,p)
        self.assertEqual(r["status"],"COMPLETE")
        self.assertEqual(len(r["rows"]),8)
        for task in ("single","crossed"):
            terms={row["arm"]:row for row in r["rows"] if row["task"]==task}
            self.assertEqual(len(terms),4)
            self.assertEqual(terms["replay"]["retained_payload_bytes"],r["state_bytes"])
            self.assertEqual(terms["intact"]["unrestricted_winner"],terms["replay"]["unrestricted_winner"])
            for row in terms.values():
                self.assertAlmostEqual(row["total_seconds"],row["store_seconds"]+row["recall_seconds"])
                self.assertEqual(row["query_key"],0 if task=="single" else 1)
                self.assertEqual(row["true_id"],7 if task=="single" else 12)
        self.assertEqual(self.runtime.resources()["paths"]["historical_query"]["calls"],2)

    def test_deadline_returns_partial_receipt(self):
        self.runtime.deadline=0
        r=benchmark(self.runtime,self.model,self.group)
        self.assertEqual((r["status"],r["reason"],r["rows"]),("BLOCKED","registered_time_budget",[]))


if __name__=="__main__":
    unittest.main()
