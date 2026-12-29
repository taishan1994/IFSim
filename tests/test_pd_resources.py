import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ifsim import Model, PDConfig, Plan, Request, predict, reshard_kv, search
from ifsim.schedule import Incompatible

M = Model(128, 4, 8, 2, 16, 256, 512, 4096)
MOE = Model(256, 4, 4, 2, 64, 512, 1024, 8192, experts=8, top=2,
            expert_dim=128, shared_dim=128)
CFG = PDConfig(prefill_plan=Plan(batch=2), layerwise=True, dma_share=.5, trace=True)


class PDRounds(unittest.TestCase):
    def test_dynamic_fill(self):
        r = predict(M, Plan(batch=3), pd=CFG, max_num_batched_tokens=12,
                    requests=[Request("A", 20, 3), Request("B", 3, 1), Request("C", 7, 2)])
        pre = [x for x in r.timeline if x["kind"] == "prefill"]
        self.assertEqual(pre[0]["ids"], ["A", "B"])
        self.assertEqual(pre[1]["ids"], ["A", "C"])
        self.assertTrue(all(x["tokens"] <= 12 for x in pre))
        self.assertEqual(sum(x["tokens"] for x in pre), 30)
        self.assertFalse(any(x["kind"] == "send" and x["id"] == "B" for x in r.timeline))

    def test_source_slots_limit(self):
        cfg = replace(CFG, source_slots=1, request_count=3)
        r = predict(M, Plan(batch=3), pd=cfg, prompt=17, output=2)
        self.assertEqual(r.metrics["max_prefill_batch"], 1)

    def test_late_join(self):
        r = predict(M, Plan(batch=2), pd=CFG, prefill_chunk_size=8,
                    requests=[Request("A", 33, 2), Request("B", 7, 2, .00001)])
        pre = [x for x in r.timeline if x["kind"] == "prefill"]
        self.assertEqual(pre[0]["ids"], ["A"])
        self.assertEqual(pre[1]["ids"], ["A", "B"])

    def test_layer_transfer(self):
        pp = Plan(tp=2, pp=2, cp=3)
        dp = Plan(tp=4, cp=2, dcp=2)
        cfg = replace(CFG, prefill_plan=pp)
        r = predict(M, dp, pd=cfg, prompt=41, output=2, prefill_chunk_size=17)
        expected = reshard_kv(M, pp, dp, 41)
        self.assertEqual(r.metrics["payload_bytes"], expected["bytes"])
        sends = [x for x in r.timeline if x["kind"] == "send"]
        self.assertEqual([x["layer"] for x in sends], list(range(M.layers))*3)
        self.assertLess(sends[0]["start_ms"], r.timeline[0]["end_ms"])
        volume = Counter()
        for x in r.timeline:
            if x["kind"] == "network":
                for end, layer, rate in zip(x["end_tokens"], x["layers"], x["rates_gbs"]):
                    volume[end, layer] += (x["end_ms"]-x["start_ms"])*rate*1e6
        for s in sends:
            self.assertAlmostEqual(volume[s["end_token"], s["layer"]], s["bytes"], places=4)

    def test_gdn_once(self):
        m = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/qwen3.8-27b")
        r = predict(m, pd=CFG, prompt=64, output=2, prefill_chunk_size=32)
        sends = [x for x in r.timeline if x["kind"] == "send"]
        self.assertEqual(len(sends), 2*(m.layers-m.gdn_layers)+m.gdn_layers)
        self.assertEqual(r.metrics["payload_bytes"], reshard_kv(m, Plan(), Plan(), 64)["bytes"])
        self.assertTrue(all(x["end_token"] == 64 for x in sends
                            if m.layer_types[x["layer"]] == "linear_attention"))

    def test_shared_hbm(self):
        cfg = replace(CFG, bandwidth_gbs=5000, request_count=4)
        opts = dict(prompt=128, output=5, prefill_chunk_size=32)
        r = predict(M, Plan(batch=4), pd=cfg, **opts)
        isolated = predict(M, Plan(batch=4), pd=replace(cfg, dma_share=None), **opts)
        self.assertEqual(r.metrics["payload_bytes"], isolated.metrics["payload_bytes"])
        self.assertTrue(r.metrics["prefill_stalls_ms"])
        self.assertTrue(r.metrics["decode_stalls_ms"])
        self.assertEqual(isolated.metrics["hbm_stall_ms"], 0)
        samples = [s for e in r.timeline for s in e.get("hbm", [])]
        self.assertTrue(any(s["speed"] < 1 for s in samples))
        for s in samples:
            self.assertLessEqual(s["compute_gbs"]+s["dma_gbs"], s["hbm_gbs"]+1e-7)
        total = 0.
        for x in r.timeline:
            if x["kind"] in ("prefill", "decode"):
                total += x["hbm_stall_ms"]
                self.assertAlmostEqual(x["end_ms"]-x["start_ms"], x["isolated_ms"]+x["hbm_stall_ms"])
        self.assertAlmostEqual(r.metrics["hbm_stall_ms"], total)

    def test_dp_ep(self):
        layout = Plan(dp=2, ep=2, batch=2)
        cfg = replace(CFG, prefill_plan=layout, request_count=8)
        r = predict(MOE, layout, pd=cfg, prompt=17, output=3, prefill_chunk_size=10,
                    cuda={"cuda_graph": True})
        self.assertEqual(r.cards, 8)
        self.assertEqual({(x["p"], x["pr"]) for x in r.requests}, {(0,0), (0,1), (1,0), (1,1)})
        self.assertEqual({(x["d"], x["dr"]) for x in r.requests}, {(0,0), (0,1), (1,0), (1,1)})
        self.assertEqual(r.metrics["max_prefill_batch"], 4)
        self.assertEqual(r.metrics["payload_bytes"], 8*reshard_kv(MOE, Plan(), Plan(), 17)["bytes"])
        self.assertEqual(r.timeline[0]["ep_tokens"], [20, 20])

    def test_forecast_routing(self):
        reqs = [Request("a", 50, 10), Request("b", 50, 2), Request("c", 50, 2)]
        def destination(policy):
            r = predict(M, Plan(batch=3), requests=reqs,
                        pd=replace(CFG, decode_instances=2, route_policy=policy))
            return next(x["d"] for x in r.requests if x["id"] == "c")
        self.assertEqual(destination("earliest_finish"), 1)
        self.assertEqual(destination("least_loaded"), 0)

    def test_no_contention(self):
        a = predict(M, pd=CFG, prompt=32, output=1)
        b = predict(M, pd=replace(CFG, dma_share=None, layerwise=False), prompt=32, output=1)
        self.assertAlmostEqual(a.elapsed_ms, b.elapsed_ms)
        self.assertEqual(a.metrics["hbm_stall_ms"], 0)


class PDBudget(unittest.TestCase):
    def test_same_device_inventory(self):
        cfg = PDConfig(prefill_device="h100", inventory={"h100": 2})
        self.assertFalse(search(M, 3, pd=cfg, batches=[1]))
        rows = search(M, 3, pd=replace(cfg, allow_unused=True), batches=[1], prompt=9, output=3)
        self.assertEqual([r.cards for r in rows], [2])
        with self.assertRaises(Incompatible):
            predict(M, Plan(dp=2), pd=cfg)

    def test_hourly(self):
        cfg = PDConfig(prefill_hourly=4, decode_hourly=2.5, budget_per_hour=9,
                       inventory={"b200": 2, "h100": 3}, allow_unused=True)
        rows = search(M, 5, pd=cfg, batches=[1], prompt=9, output=2, objective="goodput")
        self.assertEqual({r.metrics["hourly_cost"] for r in rows}, {6.5, 9})
        for r in rows:
            self.assertAlmostEqual(r.metrics["cost_per_million_good_tokens"],
                                   r.metrics["run_cost"]*1e6/2)

    def test_goodput(self):
        opts = dict(pd=PDConfig(), requests=[Request("s", 4, 1), Request("l", 512, 5)],
                    batches=[1], max_ttft_ms=.001)
        self.assertFalse(search(M, 2, **opts))
        r, = search(M, 2, objective="goodput", **opts)
        self.assertEqual(r.joint_slo["missed_ids"], ["l"])
        self.assertAlmostEqual(r.metrics["goodput_tps"], r.output_tps/6)

    def test_axes(self):
        rows = search(MOE, 8, pd=CFG, dp_sizes=[2], ep_sizes=[2], batches=[2],
                      pd_prefill_plans=[dict(dp=2, ep=2, batch=2)],
                      pd_routings=["least_loaded", "round_robin"], prompt=32, output=3)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(x.cards == 8 for x in rows))

    def test_invalid(self):
        for invalid in (dict(inventory={"h100": -1}), dict(route_policy="bad"),
                        dict(budget_per_hour=10), dict(dma_share=0), dict(dma_share=1)):
            with self.assertRaises(ValueError):
                PDConfig(**invalid)
        with self.assertRaises(ValueError):
            reshard_kv(M, Plan(), Plan(), 5, layer=4)
