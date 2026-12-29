import json
from dataclasses import replace
from pathlib import Path
import unittest

from ifsim import DEVICES, Model, Plan, Request, analyze, predict, search

ROOT = Path(__file__).resolve().parents[1] / "examples" / "models"
Q = Model.from_hf(ROOT / "qwen3.8-27b")
DENSE = Model.from_hf(ROOT / "qwen3-8b")
B200 = DEVICES["b200"]


class ContinuousTests(unittest.TestCase):
    def test_equivalent_static(self):
        for model, tp in [(Q, 1), (DENSE, 2), (Model.from_hf(ROOT / "deepseek-v32"), 8)]:
            opts = dict(prefill_chunk_size=7, device=B200, kv_dtype="fp8",
                        kv_group_size=128, quant="nvfp4")
            p = Plan(tp=tp, batch=2)
            static = predict(model, p, prompt=17, output=4, exact_decode=True, **opts)
            r = predict(model, p, requests=[Request(i, 17, 4) for i in "ab"], **opts)
            self.assertAlmostEqual(r.ttft_ms, static.ttft_ms)
            self.assertAlmostEqual(r.tpot_ms, static.tpot_ms)
            self.assertAlmostEqual(r.output_tps, static.output_tps)
            self.assertEqual(len(r.timeline), 6)
            scales = sum(row["work"]["kv_scale_bytes"] for row in r.timeline)
            self.assertAlmostEqual(scales, static.prefill_work["kv_scale_bytes"] +
                                   3*static.decode_work["kv_scale_bytes"])

    def test_device_capacity_and_partial_prompt_replay(self):
        trace = [Request("a", 12, 1), Request("b", 1, 1, 0.1, 2)]
        r = predict(Q, requests=trace, device=B200, prefill_chunk_size=5,
                    scheduling_policy="priority")
        self.assertEqual(r.recomputed_tokens, 5)
        self.assertEqual(r.timeline[2]["lanes"][0]["history"], 0)
        self.assertEqual(r.timeline[2]["logits_rows"], 0)
        self.assertIsNone(r.tpot_ms)
        with self.assertRaises(ValueError):
            predict(Q, requests=trace, device=replace(B200, gib=8))
        one = predict(Q, device=B200, requests=[Request("x", 1, 1)])
        small = replace(B200, gib=one.peak_bytes/2**30+0.01)
        two = predict(Q, Plan(batch=2), device=small, requests=[Request(i, 1, 1) for i in "xy"])
        self.assertEqual(len(two.timeline), 2)

    def test_ragged_and_budget(self):
        r = predict(Q, Plan(batch=2), requests=[Request("a", 3, 3), Request("b", 9, 1)],
                    device=B200, max_num_batched_tokens=6)
        self.assertEqual([row["tokens"] for row in r.timeline], [6, 6, 2])
        self.assertEqual([row["logits_rows"] for row in r.timeline], [1, 1, 2])
        self.assertAlmostEqual(r.mixed_max_ms, max(row["ms"] for row in r.timeline[1:]))
        self.assertEqual(r.timeline[1]["work"]["history_read_bytes"], 6*65536)
        self.assertEqual(r.timeline[1]["work"]["state_read_bytes"], 2*147.75*2**20)
        self.assertEqual(r.timeline[1]["work"]["matrix_bytes"], 48701112320+2542796800)
        self.assertIsNone(r.requests[1]["tpot_ms"])
        self.assertEqual(r.metrics["itl_ms"]["count"], 2)

    def test_fifo_refill_and_idle(self):
        trace = [Request("a", 1, 4), Request("b", 2, 1), Request("c", 3, 1),
                 Request("late", 1, 1, 1000)]
        r = predict(DENSE, Plan(batch=2), requests=trace)
        self.assertEqual(r.timeline[0]["waiting"], ["c"])
        self.assertEqual(r.requests[2]["queue_ms"], r.requests[1]["completion_ms"])
        self.assertEqual(r.timeline[-1]["start_ms"], 1000)
        self.assertAlmostEqual(r.elapsed_ms, 1000+r.timeline[-1]["ms"])
        self.assertEqual(r.preemptions, 0)

    def test_priority_resume(self):
        trace = json.loads((ROOT / "qwen3.8-27b/arrivals.json").read_text())
        opts = dict(requests=trace, device=B200, scheduling_policy="priority",
                    max_num_batched_tokens=768, prefill_chunk_size=512, block=16)
        r = predict(Q, Plan(batch=2), **opts)
        self.assertEqual(r.preemptions, 1)
        self.assertEqual(r.recomputed_tokens, 258)
        self.assertEqual(r.timeline[4]["preempted"], {"B": "priority"})
        self.assertEqual(r.requests[2]["start_ms"], r.timeline[3]["end_ms"])
        self.assertGreater(r.requests[1]["wait_ms"], r.requests[1]["queue_ms"])
        self.assertEqual(sum(x["tokens"] for x in r.timeline),
                         sum(j["prompt"]+j["output"]-1 for j in trace)+258)
        for j in r.requests:
            self.assertEqual(len(j["token_ms"]), j["output"])
        other = predict(Q, Plan(batch=2), preemption="none", **opts)
        self.assertEqual(other.preemptions, 0)
        self.assertGreater(other.requests[2]["ttft_ms"], r.requests[2]["ttft_ms"])

    def test_page_pressure(self):
        opts = dict(requests=[Request(i, 4, 4) for i in "ab"], block=4, max_cache_pages=2)
        r = predict(DENSE, Plan(batch=2), **opts)
        self.assertEqual(r.timeline[1]["preempted"], {"b": "capacity"})
        self.assertEqual(r.recomputed_tokens, 4)
        self.assertTrue(all(x["pages"] <= 2 for x in r.timeline))
        other = predict(DENSE, Plan(batch=2), preemption="none", **opts)
        self.assertEqual(other.preemptions, 0)
        self.assertEqual(other.timeline[0]["waiting"], ["b"])
        with self.assertRaises(ValueError):
            predict(DENSE, requests=[Request("a", 5, 1)], block=4, max_cache_pages=1)

    def test_search_and_report(self):
        trace = [Request(i, 5, 1) for i in "ab"]
        r = analyze(DENSE, Plan(dp=2), requests=trace)["prediction"]
        self.assertEqual([x["replica"] for x in r["requests"]], [0, 1])
        self.assertIsNone(r["tpot_ms"])
        rows = search(DENSE, 2, batches=[1, 2], requests=trace, chunk_sizes=[2, 8], objective="latency")
        means = [x.metrics["latency_ms"]["mean"] for x in rows]
        self.assertEqual(len(means), 12)
        self.assertEqual(means, sorted(means))
        self.assertFalse(search(DENSE, 1, requests=trace, max_ttft_ms=0))

    def test_validation(self):
        a = Request("a", 1, 1)
        for opts in (dict(requests=[]), dict(requests=[a, a]), dict(requests=[a], prefix=1),
                     dict(requests=[a], max_num_batched_tokens=0), dict(max_cache_pages=1),
                     dict(requests=[dict(id="x", prompt=2, output=1, arrival_ms=-1)])):
            with self.assertRaises(ValueError):
                predict(DENSE, **opts)
