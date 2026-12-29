import unittest
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, analyze, max_batch, predict, search
from ifsim.schedule import schedule

Q = Model.from_hf(Path(__file__).resolve().parents[1] / "examples/models/qwen3.8-27b")
GPU = DEVICES["b200"]


class BudgetTests(unittest.TestCase):
    def test_default_and_explicit_override(self):
        opts = dict(device=GPU, prompt=8192, output=1)
        default = predict(Q, Plan(batch=3), **opts)
        self.assertEqual(default, predict(Q, Plan(batch=3), max_num_batched_tokens=16384, **opts))
        self.assertEqual([x["tokens"] for x in default.chunk_report], [16383, 8193])
        for value in (None, 24576):
            r = predict(Q, Plan(batch=3), max_num_batched_tokens=value, **opts)
            self.assertEqual(len(r.chunk_report), 1)
        self.assertEqual(search(Q, 1, batches=[3], **opts), [default])
        self.assertEqual(max_batch(Q, limit=3, **opts), 3)

    def test_shared_budget(self):
        rounds = list(schedule(2, 8192, 1, Q.context, decode_batch=2, decode_history=10))
        self.assertEqual([x.query for x in rounds], [8191, 1])
        opts = dict(device=GPU, requests=[Request(str(i), 8192, 1) for i in range(3)])
        report = analyze(Q, Plan(batch=3), **opts)["prediction"]
        self.assertEqual([x["tokens"] for x in report["timeline"]], [16384, 8192])

    def test_closed_loop_replaces_one_at_a_time(self):
        req = [Request("a", 2, 4), Request("b", 2, 1), Request("c", 3, 2)]
        r = predict(Q, Plan(batch=2), device=GPU, requests=req, closed_loop=True)
        a, b, c = r.requests
        self.assertEqual(c["arrival_ms"], b["completion_ms"])
        self.assertLess(c["arrival_ms"], a["completion_ms"])
        self.assertEqual(req[2].arrival_ms, 0)
        with self.assertRaises(ValueError):
            predict(Q, closed_loop=True, requests=[Request("x", 1, 1, 10)])
        with self.assertRaises(ValueError):
            predict(Q, closed_loop=True)
