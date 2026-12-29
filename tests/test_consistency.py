import unittest
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, predict, sensitivity

Q = Model.from_hf(Path(__file__).resolve().parents[1] / "examples/models/qwen3.8-27b")


class ConsistencyTests(unittest.TestCase):
    def test_page_boundary(self):
        for prompt, output in [(8192, 1), (8192, 2), (8191, 2)]:
            static = predict(Q, prompt=prompt, output=output, block=16)
            stream = predict(Q, requests=[Request("a", prompt, output)], block=16)
            self.assertEqual(static.peak.cache, stream.timeline[-1]["peak_stage"]["cache"])
            self.assertEqual(stream.timeline[-1]["pages"], (prompt+output-1+15)//16)

    def test_stream_sweep(self):
        trace = [Request("a", 8, 3), dict(id="b", prompt=10, output=1)]
        opts = dict(requests=trace, device=DEVICES["b200"], target_tpot_ms=8)
        rows = sensitivity(Q, Plan(), "batch", [1, 2], **opts)
        for b, row in enumerate(rows, 1):
            r = predict(Q, Plan(batch=b), **opts)
            self.assertEqual(row["peak_gib"], r.peak_bytes/2**30)
            self.assertEqual(row["requests"], 2)
            self.assertEqual(row["metrics"], r.metrics)
        self.assertIsNone(sensitivity(Q, Plan(), "output", [1], **opts)[0]["tpot_ms"])
        self.assertEqual(trace[0].output, 3)
