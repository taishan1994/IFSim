import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from ifsim import DEVICES, Model, PDConfig, Plan, Request, analyze, predict, reshard_kv, search
from ifsim.pd import fair_rates
from ifsim.schedule import Incompatible

M = Model(128, 2, 8, 2, 16, 256, 512, 4096)
BASE = PDConfig(bandwidth_gbs=1, trace=True)


class PDTests(unittest.TestCase):
    def test_stage_costs(self):
        r = predict(M, pd=replace(BASE, startup_us=3), prompt=16, output=2)
        p = predict(M, device=DEVICES["b200"], prompt=16, output=1)
        d = predict(M, prompt=16, output=2)
        self.assertAlmostEqual(r.ttft_ms, p.ttft_ms)
        self.assertAlmostEqual(r.tpot_ms, .003+4096/1e6+d.tpot_ms)
        self.assertAlmostEqual(r.elapsed_ms, r.ttft_ms+r.tpot_ms)
        self.assertAlmostEqual(r.input_tps/r.output_tps, 8)
        self.assertEqual(r.cards, 2)

    def test_work_conserving_rates(self):
        rates = fair_rates([{"f": 1, "tx": 1}, {"f": 1}, {"f": 1}], {"f": 10, "tx": 2})
        self.assertEqual(rates, [2, 4, 4])
        self.assertEqual(fair_rates([{"f": 1, "hbm": .5}], {"f": 100, "hbm": 7}), [14])

    def test_competing_clients(self):
        cfg = replace(BASE, prefill_instances=2, request_count=2, receive_gbs=.5)
        r = predict(M, Plan(batch=2), pd=cfg, prompt=16, output=2)
        self.assertEqual(r.metrics["peak_flows"], 2)
        self.assertAlmostEqual(r.metrics["concurrent_ms"], 8192/500000)
        self.assertEqual(next(e for e in r.timeline if e["kind"] == "network")["rates_gbs"], [.25, .25])
        self.assertEqual([e["tokens"] for e in r.timeline if e["kind"] == "decode"], [2])

    def test_chunk_pipeline(self):
        opts = dict(prompt=65, output=4, prefill_chunk_size=16)
        plain = predict(M, pd=replace(BASE, pipeline=False), **opts)
        pipe = predict(M, pd=BASE, **opts)
        self.assertEqual(pipe.metrics["payload_bytes"], plain.metrics["payload_bytes"])
        self.assertAlmostEqual(pipe.ttft_ms, plain.ttft_ms)
        self.assertLess(pipe.elapsed_ms, plain.elapsed_ms)
        self.assertAlmostEqual(plain.elapsed_ms-pipe.elapsed_ms, pipe.metrics["overlap_request_ms"])
        self.assertEqual(len([x for x in pipe.timeline if x["kind"] == "send"]), 5)

    def test_flow_conservation(self):
        cfg = replace(BASE, prefill_plan=Plan(tp=2, cp=3), prefill_instances=2)
        target = Plan(tp=4, cp=2, dcp=2, batch=3)
        reqs = [Request("a", 31, 2), Request("b", 47, 3, .001), Request("c", 13, 3, .002)]
        r = predict(M, target, pd=cfg, requests=reqs, kv_dtype="int8", kv_group_size=8,
                    prefill_chunk_size=11)
        volume = sum((x["end_ms"]-x["start_ms"])*sum(x["rates_gbs"])*1e6
                     for x in r.timeline if x["kind"] == "network")
        self.assertAlmostEqual(volume, (31+47+13)*2*2*2*(16+4))
        self.assertAlmostEqual(volume, r.metrics["payload_bytes"])
        expected = {(x["id"], x["end_token"]): x["bytes"] for x in r.timeline if x["kind"] == "send"}
        for event in r.timeline:
            if event["kind"] == "network":
                for key, rate in zip(zip(event["ids"], event["end_tokens"]), event["rates_gbs"]):
                    expected[key] -= rate*1e6*(event["end_ms"]-event["start_ms"])
        for remaining in expected.values():
            self.assertAlmostEqual(remaining, 0)
        for j in r.requests:
            first = next(x for x in r.timeline if x["kind"] == "decode" and j["id"] in x["ids"])
            self.assertGreaterEqual(first["start_ms"], j["kv_ready_ms"])
            self.assertAlmostEqual(j["first_gap_ms"], j["transfer_tail_ms"]+j["decode_wait_ms"]+
                                   first["end_ms"]-first["start_ms"])

    def test_window_and_recurrent(self):
        qwen = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/qwen3.8-27b")
        for m in (replace(M, window=9), qwen):
            r = predict(m, pd=BASE, prompt=35, output=2, prefill_chunk_size=8)
            e = reshard_kv(m, Plan(), Plan(), 35)
            self.assertEqual(r.metrics["payload_bytes"], e["bytes"])
            if m.window:
                self.assertEqual([x["start_token"] for x in r.timeline if x["kind"] == "send"], [26, 32])

    def test_no_decode(self):
        r = predict(M, pd=BASE, requests=[Request("x", 20, 1, 100)], prefill_chunk_size=8)
        self.assertEqual(r.metrics["payload_bytes"], 0)
        self.assertIsNone(r.tpot_ms)
        self.assertAlmostEqual(r.elapsed_ms, r.ttft_ms)
        self.assertTrue(r.tpot_slo["met"])

    def test_source_retention_and_queue(self):
        opts = dict(prompt=32, output=2)
        r = predict(M, Plan(batch=2), pd=replace(BASE, request_count=2, source_slots=1), **opts)
        jobs = sorted(r.requests, key=lambda j: j["first_ms"])
        self.assertAlmostEqual(jobs[1]["queue_ms"], jobs[0]["kv_ready_ms"])
        self.assertAlmostEqual(jobs[1]["ttft_ms"], jobs[0]["ttft_ms"]+jobs[1]["queue_ms"])

    def test_closed_loop(self):
        cfg = replace(BASE, request_count=4, concurrency=1)
        r = predict(M, Plan(batch=2), pd=cfg, prompt=12, output=3)
        self.assertTrue(all(j["queue_ms"] == 0 for j in r.requests))
        for prev, nxt in zip(r.requests, r.requests[1:]):
            self.assertAlmostEqual(prev["end_ms"], nxt["arrival_ms"])

    def test_strict_gaps(self):
        opts = dict(pd=BASE, prompt=32, output=8, target_tpot_ms=.004, target_ttft_ms=.01)
        r = predict(M, **opts)
        self.assertLess(r.tpot_ms, .004)
        self.assertFalse(r.tpot_slo["met"])
        self.assertTrue(r.ttft_slo["met"])
        self.assertEqual(r.joint_slo["missed_ids"], ["0"])
        self.assertFalse(search(M, 3, batches=[2], **opts))
        self.assertFalse(search(M, 3, batches=[2], pd=BASE, max_ttft_ms=.000001))

    def test_budget_and_ranking(self):
        cfg = replace(BASE, request_count=4, prefill_card_limit=2)
        rows = search(M, 4, pd=cfg, prompt=32, output=4, batches=[2, 3], pd_concurrencies=[2, 4])
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(x.cards == 4 and x.pd.prefill_instances <= 2 for x in rows))
        self.assertEqual(rows[0].output_tps, max(x.output_tps for x in rows))
        self.assertEqual({x.pd.concurrency for x in rows}, {2, 4})
        self.assertFalse(search(M, 1, pd=BASE))
        self.assertFalse(search(M, 2, pd=BASE, device=replace(DEVICES["h100"], gib=.00001), reserve=0))

    def test_profile_and_report(self):
        report = analyze(M, pd=asdict(BASE), prompt=32, output=3, performance_model="hardware_aware",
                         cuda={"cuda_graph": True}, kernel_details=True)
        json.dumps(report)
        self.assertTrue(report["prediction"]["timeline"][0]["kernels"])
        self.assertGreater(report["prediction"]["metrics"]["decode_peak_bytes"], 0)

    def test_invalid(self):
        for kwargs in [dict(bandwidth_gbs=0), dict(source_slots=0), dict(prefill_device="bad"),
                       dict(layerwise=True, pipeline=False), dict(startup_us=-1)]:
            with self.assertRaises(ValueError):
                PDConfig(**kwargs)
        with self.assertRaises(ValueError):
            predict(M, pd=replace(BASE, concurrency=1), requests=[Request("x", 1, 1)])
        with self.assertRaises(Incompatible):
            predict(M, Plan(ep=2), pd=BASE)
        with self.assertRaises(ValueError):
            predict(M, pd=BASE, cached_tokens=8)
