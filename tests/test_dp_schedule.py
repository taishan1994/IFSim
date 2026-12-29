import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, ServingConfig, Topology, analyze, predict, search, sensitivity
from ifsim.schedule import Incompatible

M = Model(256, 2, 4, 2, 64, 512, 1024, 8192)
P = Plan(dp=2, batch=2)
TRACE = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 16, 1])]
CFG = ServingConfig("fixed", 16, dp_migration="balance", startup_us=1)
ROOT = Path(__file__).resolve().parents[1]


def replay(overlap=1, cfg=CFG, trace=TRACE, **kwargs):
    return predict(M, P, requests=trace, serving=replace(cfg, copy_overlap=overlap), **kwargs)


class DPTests(unittest.TestCase):
    def test_clock_and_ownership(self):
        for ratio in (0, .5, 1):
            r = replay(ratio, block=4)
            dp = r.metrics["dp"]
            self.assertEqual(dp["count"], 1)
            e = dp["events"][0]
            self.assertEqual((e["source_dp"], e["destination_dp"], e["request"]), (0, 1, "0"))
            self.assertAlmostEqual(e["hidden_ms"], ratio*e["ms"])
            self.assertAlmostEqual(dp["hidden_ms"]+dp["exposed_ms"], dp["copy_ms"])
            self.assertEqual(e["bytes"], 5120)
            self.assertEqual(e["pinned_pages"], 2)
            self.assertEqual(e["destination_stage"]["cache"], 8192)
            self.assertEqual(r.metrics["migration"]["count"], 1)
            self.assertEqual(r.recomputed_tokens, 0)
            self.assertEqual([len(j["token_ms"]) for j in r.requests], [8, 1, 16, 1])
            lanes = [(row, x) for row in r.timeline for x in row["lanes"] if x["id"] == "0"]
            self.assertEqual([x["history"] for _, x in lanes], [0]+list(range(5, 12)))
            self.assertTrue(all(row["start_ms"] >= e["end_ms"] and row["replica"] == 1
                                for row, _ in lanes[1:]))
            self.assertEqual((r.requests[0]["initial_replica"], r.requests[0]["replica"]), (0, 1))
            self.assertAlmostEqual(r.elapsed_ms, max(x["completion_ms"] for x in r.requests))

    def test_real_overlap_and_idle_tail(self):
        sync, async_ = replay(0), replay()
        self.assertAlmostEqual(sync.elapsed_ms-async_.elapsed_ms, async_.metrics["dp"]["copy_ms"])
        slow = replay(cfg=replace(CFG, startup_us=100))
        self.assertGreater(slow.metrics["dp"]["exposed_ms"], 0)
        self.assertGreater(slow.metrics["dp"]["hidden_ms"], 0)
        self.assertTrue(any("pinned_pages" in row for row in slow.timeline))

    def test_dp_load_and_mid_round_arrival(self):
        trace = [Request("A", 200, 3), Request("B", 4, 2), Request("C", 4, 1, .0001)]
        r = replay(cfg=replace(CFG, dp_migration="off", dp_policy="least_loaded"), trace=trace)
        self.assertEqual([a["replica"] for a in r.metrics["dp"]["assignments"]], [0, 1, 1])
        self.assertGreaterEqual(r.requests[2]["start_ms"], r.requests[1]["token_ms"][0])
        self.assertEqual(r.metrics["dp"]["count"], 0)

    def test_no_future_label(self):
        b = [replace(x, output=20) if x.id == "0" else x for x in TRACE]
        for estimator in ("fixed", "online"):
            cfg = replace(CFG, estimator=estimator)
            a, other = replay(cfg=cfg), replay(cfg=cfg, trace=b)
            self.assertEqual(a.metrics["dp"]["events"][0], other.metrics["dp"]["events"][0])
            self.assertEqual(a.timeline[:8], other.timeline[:8])

    def test_cost_and_slo(self):
        r = replay(cfg=replace(CFG, dp_migration="cost_aware", startup_us=0))
        self.assertGreater(r.metrics["dp"]["events"][0]["estimated_gain_ms"], 0)
        for reason, opts in [("cost", {}), ("deadline", dict(target_tpot_ms=.2, target_ttft_ms=1))]:
            r = replay(cfg=replace(CFG, dp_migration="cost_aware", startup_us=1000), **opts)
            self.assertEqual(r.metrics["dp"]["count"], 0)
            self.assertIn(reason, r.metrics["dp"]["rejected"])

    def test_closed_loop(self):
        trace = [Request(str(i), 6, 2+i%4) for i in range(14)]
        r = replay(cfg=replace(CFG, dp_policy="least_loaded"), trace=trace, closed_loop=True)
        self.assertEqual(len(r.requests), 14)
        for j in r.requests:
            active = [x for x in r.requests if x["arrival_ms"] <= j["arrival_ms"] < x["completion_ms"]]
            self.assertLessEqual(len(active), 4)
            self.assertEqual(len(j["token_ms"]), j["output"])

    def test_hybrid_state(self):
        m = Model.from_hf(ROOT/"examples/models/qwen3.8-27b")
        r = predict(m, P, device=DEVICES["b200"], requests=[replace(x, prompt=512) for x in TRACE],
                    serving=replace(CFG, copy_overlap=1), block=16)
        e = r.metrics["dp"]["events"][0]
        self.assertEqual((e["kv_bytes"], e["state_bytes"]), (33554432, 154927104))
        self.assertEqual(e["destination_stage"]["cache"], e["bytes"])
        active = next(row for row in r.timeline if "pinned_rank" in row)
        self.assertGreaterEqual(active["peak_stage"]["cache"], 2*e["bytes"])

    def test_remote_shards(self):
        p = replace(P, tp=2, pp=2)
        t = Topology(4, 50, 25)
        r = predict(M, p, requests=TRACE, topology=t, serving=CFG)
        e = r.metrics["dp"]["events"][0]
        self.assertTrue(e["inter_node"])
        self.assertAlmostEqual(e["link_ms"], 1000*e["bytes"]/p.tp/t.network_rate(p))
        self.assertFalse(predict(M, p, requests=TRACE, topology=Topology(8, 50, 25),
                                 serving=CFG).metrics["dp"]["events"][0]["inter_node"])

    def test_ep_inside_dp(self):
        m = replace(M, experts=8, top=2, expert_dim=128, shared_dim=128)
        r = predict(m, replace(P, ep=2), requests=TRACE, serving=replace(CFG, copy_overlap=1),
                    ep_policy="round_robin")
        self.assertEqual(r.metrics["dp"]["count"], 1)
        self.assertEqual(r.metrics["ep"]["assignments"], sum(x.prompt+x.output-1 for x in TRACE)*4)

    def test_entrypoints(self):
        opts = dict(requests=TRACE, serving=CFG)
        self.assertEqual(analyze(M, P, **opts)["prediction"]["metrics"]["dp"]["count"], 1)
        rows = search(M, 2, batches=[2], copy_overlaps=[0, 1], dp_policies=["round_robin", "least_loaded"],
                      dp_migration_policies=["balance"], **opts)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(x.plan.dp == 2 for x in rows))
        self.assertEqual(len(sensitivity(M, P, "copy_overlap", [0, 1], **opts)), 2)

    def test_simultaneous_endpoints(self):
        trace = [Request(str(i), 5, n) for i, n in enumerate([8, 2, 16, 1, 10, 1])]
        r = predict(M, replace(P, batch=3), requests=trace, serving=replace(CFG, copy_overlap=1))
        event = r.metrics["dp"]["events"][0]
        self.assertEqual({row["replica"] for row in r.timeline if row.get("copy_request") == "0"}, {0, 1})
        self.assertAlmostEqual(event["hidden_ms"], event["ms"])
        self.assertEqual(sum(r.metrics["dp"]["tokens"]), sum(x.prompt+x.output-1 for x in trace))

    def test_page_capacity_during_dma(self):
        # The source can run a single 6-row stream, but the five live rows
        # being copied would push that launch over the ten-page cap.
        r = replay(trace=[replace(x, output=min(x.output, 5)) for x in TRACE], max_cache_pages=10)
        self.assertEqual(r.metrics["dp"]["count"], 1)
        self.assertEqual(r.metrics["dp"]["hidden_ms"], 0)
        self.assertTrue(all(x["reserved_pages"]+x.get("pinned_pages", 0) <= 10 for x in r.timeline))

    def test_dp_size_search(self):
        rows = search(M, 2, requests=TRACE, dp_sizes=[2], batches=[2], copy_overlaps=[0, 1],
                      dp_migration_policies=["off", "balance"])
        self.assertEqual(len(rows), 3)
        self.assertEqual({r.plan.dp for r in rows}, {2})
        with self.assertRaises(ValueError):
            search(M, 2, requests=TRACE, dp_sizes=[3])

    def test_invalid(self):
        for bad in (dict(dp_policy="unknown"), dict(copy_overlap=True), dict(copy_overlap=1.1),
                    dict(copy_overlap=float("nan")), dict(dp_migration="local")):
            with self.assertRaises(ValueError):
                ServingConfig(**bad)
        with self.assertRaises(Incompatible):
            predict(M, Plan(), requests=TRACE, serving=CFG)
