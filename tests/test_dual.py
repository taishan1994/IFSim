import json
import unittest
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, analyze, predict, search

ROOT = Path(__file__).resolve().parents[1] / "examples/models/qwen3.8-27b"
Q = Model.from_hf(ROOT)
GPU = DEVICES["b200"]
PLAN = Plan(batch=3)
TRACE = json.loads((ROOT / "deadlines.json").read_text())
OPTS = dict(device=GPU, requests=TRACE, prefill_chunk_size=512,
            max_num_batched_tokens=768, block=16)


class DualTests(unittest.TestCase):
    def test_tighter_first_token(self):
        base = predict(Q, PLAN, target_tpot_ms=8, **OPTS)
        self.assertIsNone(base.joint_slo)
        self.assertGreater(base.requests[1]["ttft_ms"], 19.5)
        r = predict(Q, PLAN, target_ttft_ms=19.5, target_tpot_ms=8, **OPTS)
        second = r.timeline[1]
        self.assertEqual([x["query"] for x in second["lanes"]], [1, 32, 189])
        self.assertEqual(second["chunk_decision"]["action"], "ttft_adjust")
        self.assertAlmostEqual(second["ttft_decision"]["remaining_ms"], 20.5-second["start_ms"])
        self.assertAlmostEqual(second["end_ms"], 20.4985546046)
        self.assertTrue(r.joint_slo["met"])
        self.assertEqual(r.tpot_slo["intervals"], 7)
        self.assertEqual(r.ttft_slo["requests"], 3)
        self.assertEqual(sum(x["tokens"] for x in r.timeline), 807)
        # Relax the deadline by 5 microseconds, keeping the same history.
        wider = predict(Q, PLAN, target_ttft_ms=19.505, target_tpot_ms=8, **OPTS)
        self.assertEqual(wider.timeline[1]["start_ms"], second["start_ms"])
        self.assertEqual(wider.timeline[1]["lanes"][2]["query"], 190)
        self.assertGreater(wider.requests[1]["ttft_ms"], 19.5)

    def test_relaxed_and_standalone(self):
        base = predict(Q, PLAN, target_tpot_ms=8, **OPTS)
        relaxed = predict(Q, PLAN, target_tpot_ms=8, target_ttft_ms=100, **OPTS)
        self.assertEqual(base.elapsed_ms, relaxed.elapsed_ms)
        solo = predict(Q, PLAN, target_ttft_ms=19.5, **OPTS)
        self.assertTrue(solo.ttft_slo["met"])
        self.assertIsNone(solo.joint_slo)
        self.assertIsNone(solo.tpot_slo)

    def test_multichunk_forecast(self):
        trace = [Request("a", 512, 1)]
        r = predict(Q, requests=trace, device=GPU, prefill_chunk_size=128,
                    target_ttft_ms=20, target_tpot_ms=8)
        info = r.timeline[0]["ttft_decision"]
        self.assertAlmostEqual(info["tail_ms"], sum(x["ms"] for x in r.timeline[1:]))
        self.assertEqual(info["status"], "at_risk")
        self.assertEqual(r.timeline[-1]["ttft_miss_phase"], {"a": "prior_rounds"})
        self.assertIsNone(r.tpot_slo["attainment"])
        self.assertEqual(r.joint_slo["failed_requests"], ["a"])

    def test_queue_and_pressure(self):
        r = predict(Q, requests=[Request("a", 1, 4), Request("b", 1, 1, 1, 8)],
                    device=GPU, scheduling_policy="priority", target_tpot_ms=8, target_ttft_ms=10)
        self.assertEqual(r.timeline[1]["ttft_decision"]["blocked_by"], "slots")
        self.assertEqual(r.timeline[-1]["ttft_miss_phase"], {"b": "queue"})
        self.assertEqual(r.requests[1]["ttft_ms"], r.timeline[-1]["end_ms"]-1)
        self.assertEqual(r.joint_slo["attainment"], .5)

    def test_decode_conflict(self):
        report = analyze(Q, PLAN, target_ttft_ms=19.5, target_tpot_ms=6, **OPTS)["prediction"]
        self.assertEqual(report["ttft_slo"]["missed"], 2)
        self.assertEqual(report["tpot_slo"]["missed"], 7)
        self.assertEqual(report["joint_slo"]["attainment"], 0)
        self.assertEqual(report["timeline"][1]["ttft_decision"]["blocked_by"], "decode_budget")

    def test_strict_search(self):
        opts = dict(OPTS, target_tpot_ms=8)
        r = predict(Q, PLAN, target_ttft_ms=18, **opts)
        self.assertLess(r.ttft_ms, 18)
        self.assertEqual(r.timeline[1]["ttft_miss_phase"], {"B": "final_chunk"})
        self.assertFalse(search(Q, 1, batches=[3], target_ttft_ms=18, **opts))
        self.assertTrue(search(Q, 1, batches=[3], target_ttft_ms=19.5, **opts))
        self.assertFalse(search(Q, 1, batches=[3], target_ttft_ms=19.5, max_ttft_ms=2, **opts))

    def test_dp_and_earliest_deadline(self):
        trace = [Request("a", 1, 1), Request("b", 1, 1), Request("c", 1, 1, 1),
                 Request("d", 1, 1, 2), Request("e", 1, 1, 3, 5)]
        r = predict(Q, Plan(dp=2), requests=trace, device=GPU, target_ttft_ms=100,
                    target_tpot_ms=8, scheduling_policy="priority", quant="nvfp4")
        self.assertTrue(r.joint_slo["met"])
        self.assertLess(r.requests[2]["start_ms"], r.requests[4]["start_ms"])
        self.assertEqual(r.requests[1]["start_ms"], 0)

    def test_invalid_targets(self):
        for value in (0, -2, True, "15", float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                predict(Q, PLAN, target_ttft_ms=value, **OPTS)
        with self.assertRaises(ValueError):
            predict(Q, PLAN, target_ttft_ms=20)
