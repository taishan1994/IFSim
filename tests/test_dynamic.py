import json
import unittest
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, analyze, predict, search

ROOT = Path(__file__).resolve().parents[1] / "examples/models/qwen3.8-27b"
Q = Model.from_hf(ROOT)
GPU = DEVICES["b200"]
PLAN = Plan(batch=2)
TRACE = json.loads((ROOT / "arrivals.json").read_text())
OPTIONS = dict(device=GPU, requests=TRACE, scheduling_policy="priority",
               max_num_batched_tokens=768, block=16, prefill_chunk_size=512)


class DynamicTests(unittest.TestCase):
    def test_budget_boundary(self):
        fixed = predict(Q, PLAN, **OPTIONS)
        self.assertIsNone(fixed.tpot_slo)
        self.assertAlmostEqual(fixed.timeline[6]["ms"], 7.847259231)
        r = predict(Q, PLAN, target_tpot_ms=8, **OPTIONS)
        self.assertEqual(r.tpot_slo["intervals"], 17)
        self.assertTrue(r.tpot_slo["met"])
        self.assertEqual(r.preemptions, 0)
        self.assertGreater(r.requests[2]["ttft_ms"], fixed.requests[2]["ttft_ms"])
        decision = r.timeline[9]["chunk_decision"]
        self.assertEqual(decision["action"], "shrink")
        self.assertEqual(decision["prefill_tokens"], 294)
        self.assertGreater(decision["unconstrained_ms"], 8)
        self.assertLessEqual(r.metrics["itl_ms"]["max"], 8)
        self.assertEqual(r.timeline[10]["chunk_decision"]["prefill_tokens"], 219)
        self.assertEqual(sum(x["tokens"] for x in r.timeline),
                         sum(j["prompt"]+j["output"]-1 for j in TRACE))

    def test_maximum_feasible_integer(self):
        opts = dict(device=GPU, requests=[Request("a", 8, 4), Request("b", 40, 1)],
                    prefill_chunk_size=16)
        r = predict(Q, PLAN, target_tpot_ms=6.8, **opts)
        self.assertEqual(r.timeline[1]["lanes"][1]["query"], 13)
        # Use static mixed rounds as an independent sweep over all possible sizes.
        costs = [predict(Q, device=GPU, prompt=16+q+1, output=1, cached_tokens=16,
                         prefill_chunk_size=q, decode_batch=1, decode_history=8)
                 .chunk_report[0]["ms"] for q in range(1, 17)]
        self.assertAlmostEqual(r.timeline[1]["ms"], costs[12])
        self.assertEqual(max(i+1 for i, t in enumerate(costs) if t <= 6.8), 13)

    def test_paused_cache(self):
        for mode in ("none", "recompute"):
            r = predict(Q, PLAN, device=GPU, preemption=mode, target_tpot_ms=6.72,
                        requests=[Request("a", 8, 4), Request("b", 40, 1)],
                        prefill_chunk_size=16, block=4)
            self.assertEqual(r.tpot_slo["actions"]["decode_only"], 3)
            self.assertEqual(r.timeline[1]["chunk_decision"]["paused"], ["b"])
            self.assertEqual(r.timeline[1]["pages"], 7)
            self.assertEqual(r.timeline[4]["lanes"][0]["history"], 16)
            self.assertEqual(r.recomputed_tokens, 0)
            self.assertAlmostEqual(r.requests[1]["wait_ms"], sum(x["ms"] for x in r.timeline[1:4]))
            self.assertTrue(r.tpot_slo["met"])

    def test_missed_deadlines(self):
        opts = dict(device=GPU, requests=[Request("a", 8, 4)], target_tpot_ms=1)
        r = analyze(Q, **opts)["prediction"]
        self.assertTrue(r["fits"])
        self.assertEqual(r["tpot_slo"]["missed"], 3)
        self.assertEqual(r["tpot_slo"]["actions"]["decode_overrun"], 3)
        self.assertEqual(r["requests"][0]["missed_intervals"], 3)
        self.assertFalse(search(Q, 1, batches=[1], **opts))
        self.assertTrue(search(Q, 1, batches=[2], target_tpot_ms=8, **OPTIONS))
        self.assertFalse(search(Q, 1, batches=[2], target_tpot_ms=8, max_tpot_ms=2, **OPTIONS))

    def test_replay_gap_counts(self):
        r = predict(Q, PLAN, device=GPU, requests=[Request(i, 4, 4) for i in "ab"],
                    block=4, max_cache_pages=2, target_tpot_ms=10)
        self.assertEqual(r.recomputed_tokens, 4)
        self.assertEqual(r.tpot_slo["missed"], 1)
        self.assertTrue(all(row["ms"] < 10 for row in r.timeline))
        event = next(row for row in r.timeline if row["missed_intervals_ms"])
        self.assertGreater(event["missed_intervals_ms"]["b"], 10)
        self.assertLess(event["chunk_decision"]["remaining_by_request_ms"]["b"], 0)

    def test_no_decode_and_parallel(self):
        r = predict(Q, Plan(dp=2), device=GPU, target_tpot_ms=1,
                    requests=[Request(i, 80, 1) for i in "ab"])
        self.assertIsNone(r.tpot_slo["attainment"])
        self.assertTrue(r.tpot_slo["met"])
        self.assertEqual(len(r.timeline), 2)
        self.assertEqual(r.timeline[1]["start_ms"], 0)

    def test_precision_and_budget(self):
        for quant in ("nvfp4", None):
            opts = dict(device=GPU, quant=quant, requests=[Request("a", 1, 4),
                        Request("b", 513, 2, 1)], target_tpot_ms=8,
                        max_num_batched_tokens=513, prefill_chunk_size=512)
            r = predict(Q, PLAN, **opts)
            self.assertTrue(r.tpot_slo["met"])
            self.assertTrue(all(row["tokens"] <= 513 for row in r.timeline))
            size = r.timeline[1]["chunk_decision"]["prefill_tokens"]
            if quant:
                self.assertEqual(size, 512)
            else:
                self.assertLess(size, 512)

    def test_validation(self):
        for t in (False, 0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                predict(Q, PLAN, target_tpot_ms=t, **OPTIONS)
        with self.assertRaises(ValueError):
            predict(Q, target_tpot_ms=8)
