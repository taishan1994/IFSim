import unittest
from dataclasses import replace

from ifsim import (DEVICES, Model, MoEConfig, Plan, Request, Topology, analyze,
                   expert_routes, predict, search, sensitivity)
from ifsim.schedule import Incompatible

M = Model(256, 2, 4, 2, 64, 512, 1024, 8192, experts=8, top=2, expert_dim=128, shared_dim=128)
GPU = DEVICES["b200"]
P = Plan(ep=4)
CFG = MoEConfig(hot_schedule=[0, .5, 1], hot_stride=2, chunks=3, overlap=1)
TRACE = [Request(str(i), 4+i, 3, .001*i) for i in range(7)]


class EPContinuousTests(unittest.TestCase):
    def test_unequal_routes(self):
        tokens = (0, 3, 1, 17)
        for step in range(5):
            for placement in ("contiguous", "striped"):
                cfg = replace(CFG, placement=placement)
                parts = list(expert_routes(tokens, 8, 2, 4, cfg, step=step))
                _, rows, flow = next(expert_routes(tokens, 8, 2, 4, replace(cfg, chunks=1), step=step))
                self.assertEqual([sum(row) for row in flow], [0, 6, 2, 34])
                for src in range(4):
                    for dst in range(4):
                        self.assertEqual(flow[src][dst], sum(x[src][dst] for _, _, x in parts))
                    self.assertEqual(sum(rows[src]), sum(x[src] for x in flow))
                    for e in range(2):
                        self.assertEqual(rows[src][e], sum(x[src][e] for _, x, _ in parts))
        for bad in ((0, 0), (1, -1), (2,), (True, 1)):
            with self.assertRaises(ValueError):
                list(expert_routes(bad, 8, 2, 2))

    def test_idle_source_can_be_critical_expert(self):
        r = predict(M, P, requests=[Request("a", 4, 5)], moe=CFG)
        for step, row in enumerate(r.timeline):
            ep = row["ep"]
            self.assertEqual(ep["step"], step)
            self.assertEqual(ep["hot_fraction"], [0, .5, 1, 1, 1][step])
            self.assertEqual(sum(ep["rank_assignments"]), row["tokens"]*M.top*M.layers)
            self.assertEqual(row["ms"], max(ep["source_ms"]))
            self.assertEqual(row["peak_bytes"], max(ep["rank_peak_bytes"]))
            self.assertEqual(row["lanes"][0]["ep_rank"], 0)
        hot = r.timeline[2]["ep"]
        self.assertEqual(hot["source_tokens"], (1, 0, 0, 0))
        self.assertEqual(hot["rank_assignments"], [0, 0, 4, 0])
        self.assertEqual(hot["stages"][0]["critical_rank"], 2)
        self.assertGreater(hot["rank_workspace"][2], 0)
        self.assertEqual(r.metrics["ep"]["imbalance"]["max"], 4)

    def test_static_parity(self):
        opts = dict(device=GPU, quant="nvfp4", performance_model="hardware_aware",
                    moe=MoEConfig(.25, chunks=2, overlap=1), prefill_chunk_size=7)
        a = predict(M, P, prompt=13, output=4, exact_decode=True, **opts)
        b = predict(M, P, requests=[Request(str(i), 13, 4) for i in range(4)], **opts)
        self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
        self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)
        self.assertAlmostEqual(a.output_tps, b.output_tps)
        self.assertEqual(len(b.timeline), 5)
        self.assertEqual(b.metrics["ep"]["source_tokens"], [16]*4)

    def test_admission_and_pinning(self):
        trace = [Request("long", 16, 3), Request("short", 1, 1), Request("next", 2, 2)]
        opts = dict(requests=trace, prefill_chunk_size=3)
        rr = predict(M, Plan(ep=2), ep_policy="round_robin", **opts)
        least = predict(M, Plan(ep=2), **opts)
        self.assertEqual(rr.requests[2]["ep_rank"], 0)
        self.assertEqual(least.requests[2]["ep_rank"], 1)
        self.assertLess(least.requests[2]["start_ms"], rr.requests[2]["start_ms"])
        for job in least.requests:
            self.assertEqual({x["ep_rank"] for row in least.timeline for x in row["lanes"]
                              if x["id"] == job["id"]}, {job["ep_rank"]})

    def test_page_budget_and_replay(self):
        trace = [Request(str(i), 4, 4) for i in range(4)]
        r = predict(M, Plan(ep=2, batch=2), requests=trace, block=4, max_cache_pages=2,
                    max_num_batched_tokens=8, ep_policy="round_robin", moe=CFG)
        self.assertGreater(r.preemptions, 0)
        for row in r.timeline:
            self.assertLessEqual(max(row["ep"]["reserved_pages"]), 2)
            self.assertLessEqual(max(row["ep"]["source_tokens"]), 8)
            self.assertEqual(row["pages"], sum(row["ep"]["pages"]))
        self.assertEqual(sum(r.metrics["ep"]["source_tokens"]), 28+r.recomputed_tokens)
        self.assertEqual(r.metrics["ep"]["assignments"], (28+r.recomputed_tokens)*4)
        with self.assertRaises(Incompatible):
            predict(M, P, requests=[Request("a", 9, 1)], block=4, max_cache_pages=2)

    def test_cross_source_deadline(self):
        trace = [Request("a", 1, 4), Request("b", 256, 2, .0001)]
        opts = dict(requests=trace, device=GPU, moe=MoEConfig(.2),
                    prefill_chunk_size=128, ep_policy="round_robin")
        base = predict(M, Plan(ep=2), **opts)
        r = predict(M, Plan(ep=2), target_tpot_ms=.001, target_ttft_ms=.1, **opts)
        self.assertTrue(r.joint_slo["met"])
        self.assertEqual(r.timeline[1]["chunk_decision"]["action"], "shrink")
        self.assertLess(r.timeline[1]["tokens"], base.timeline[1]["tokens"])
        self.assertTrue(all(len(job["token_ms"]) == job["output"] for job in r.requests))
        fail = predict(M, Plan(ep=2), target_tpot_ms=1e-9, target_ttft_ms=1e-9, **opts)
        self.assertFalse(fail.joint_slo["met"])
        self.assertEqual(fail.tpot_slo["missed"], 4)

    def test_dp_and_closed_loop(self):
        r = predict(M, Plan(ep=2, dp=2), requests=[Request(str(i), 2, 3) for i in range(8)],
                    moe=CFG, closed_loop=True)
        self.assertEqual(sum(j["arrival_ms"] == 0 for j in r.requests), 4)
        for replica in (0, 1):
            rows = [x for x in r.timeline if x["replica"] == replica]
            self.assertEqual([x["ep"]["step"] for x in rows], list(range(6)))
            self.assertEqual(rows[0]["start_ms"], 0)
        self.assertAlmostEqual(r.output_tps*r.elapsed_ms, 24000)

    def test_search_topology_and_reports(self):
        opts = dict(requests=TRACE, moe=CFG, topology=Topology(2, 50, 25), kernel_details=True)
        r = analyze(M, P, **opts)["prediction"]
        self.assertTrue(any(x["work"]["moe_dispatch_inter_bytes"] for x in r["timeline"]))
        for x in r["timeline"]:
            self.assertAlmostEqual(x["ms"], sum(x["ops_ms"].values()))
        rows = search(M, 4, batches=[1], ep_policies=["least_loaded", "round_robin"], **opts)
        self.assertEqual({x.execution["ep_policy"] for x in rows if x.plan.ep == 4},
                         {"least_loaded", "round_robin"})
        self.assertEqual(len(sensitivity(M, P, "ep_policy", ["round_robin", "least_loaded"], **opts)), 2)
        self.assertEqual(len(sensitivity(M, P, "moe_hot_stride", [0, 1], **opts)), 2)

    def test_ep_search_consistent_pricing(self):
        rows = search(M, 2, batches=[1], requests=[Request("x", 2, 3)], ep_sizes=[1, 2])
        self.assertEqual({r.plan.ep for r in rows}, {1, 2})
        self.assertTrue(all("moe" in r.execution for r in rows))
        self.assertEqual({r.plan.ep for r in search(M, 2, requests=TRACE, ep_sizes=[2], batches=[1])}, {2})
        with self.assertRaises(ValueError):
            search(M, 2, ep_sizes=[3], requests=TRACE)

    def test_invalid(self):
        for opts in (dict(hot_schedule=[1.1]), dict(hot_stride=-1), dict(hot_schedule="invalid")):
            with self.assertRaises(ValueError):
                MoEConfig(**opts)
        with self.assertRaises(ValueError):
            predict(M, P, moe=CFG)
        with self.assertRaises(ValueError):
            predict(M, P, requests=TRACE, ep_policy="invalid")
        with self.assertRaises(ValueError):
            search(M, 4, requests=TRACE, ep_policy="round_robin", ep_policies=["least_loaded"])
