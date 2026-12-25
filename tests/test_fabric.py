import unittest
from dataclasses import replace

from ifsim import Model, Plan, Request, ServingConfig, Topology, analyze, predict, search, sensitivity
from ifsim.fabric import rates

M = Model(256, 2, 4, 2, 64, 512, 1024, 8192)
P = Plan(dp=2, batch=4)
TRACE = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 16, 1, 10, 1, 14, 1])]
CFG = ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=1, max_inflight=2)


def run(plan=P, trace=TRACE, cfg=CFG, **opts):
    return predict(M, plan, requests=trace, serving=cfg, **opts)


class FabricTests(unittest.TestCase):
    def test_max_min(self):
        # First three share a bottleneck. The fourth consumes the spare capacity of b.
        self.assertEqual(rates([]), [])
        speeds = rates([{"a": 1, "b": 1}, {"a": 1}, {"a": 1}, {"b": 1}, {"c": 1}])
        for x, expected in zip(speeds, [1/3, 1/3, 1/3, 2/3, 1]):
            self.assertAlmostEqual(x, expected)

    def test_same_ports(self):
        dp = run().metrics["dp"]
        self.assertEqual((dp["count"], dp["peak_inflight"]), (2, 2))
        self.assertAlmostEqual(dp["copy_ms"], 2*dp["copy_wall_ms"])
        for e in dp["events"]:
            self.assertAlmostEqual(e["ms"], 2*e["isolated_ms"])
            self.assertAlmostEqual(e["link_wait_ms"], e["link_ms"])
            self.assertAlmostEqual(e["hbm_wait_ms"], e["hbm_ms"])
            self.assertAlmostEqual(e["link_gbs"], e["rate_Bps"]/2e9)
            self.assertEqual(e["destination_pages"], 5 if e is dp["events"][0] else 10)

    def test_release_and_byte_conservation(self):
        trace = [replace(x, prompt=n) for x, n in zip(TRACE, [6, 6, 15, 15, 5, 5, 5, 5])]
        events = run(trace=trace).metrics["dp"]["events"]
        big = max(events, key=lambda e: e["bytes"])
        self.assertEqual([s["fraction"] for s in big["slices"] if s["phase"] == "link"][:2], [.5, 1])
        for e in events:
            self.assertAlmostEqual(sum(s["bytes"] for s in e["slices"]), e["bytes"])
            self.assertAlmostEqual(e["end_ms"]-e["start_ms"], e["ms"])

    def test_node_injection(self):
        trace = [Request(str(i), 8, n) for i, n in enumerate([9, 9, 1, 1]*2)]
        for topo, factor in [(None, 0), (Topology(2, 50, 50), 1), (Topology(2, 100, 50), 0)]:
            d = run(Plan(dp=4, batch=2), trace, topology=topo).metrics["dp"]
            self.assertEqual(d["peak_inflight"], 2)
            self.assertEqual(d["hbm_wait_ms"], 0)
            self.assertAlmostEqual(d["link_wait_ms"], factor*sum(e["link_ms"] for e in d["events"]))

    def test_compute_and_copy_both_slow(self):
        plan = replace(P, tp=2)
        base, hbm, full = [run(plan, cfg=replace(CFG, contention=x)) for x in ("none", "hbm", "full")]
        d0, d1, d2 = [r.metrics["dp"] for r in (base, hbm, full)]
        for key in ("compute_stall_ms", "copy_wall_ms"):
            self.assertLess(d0[key], d1[key])
            self.assertLess(d1[key], d2[key])
        self.assertAlmostEqual(d1["link_wait_ms"], d0["link_wait_ms"])
        self.assertGreater(d2["link_wait_ms"], d1["link_wait_ms"])
        self.assertAlmostEqual(sum(x.get("contention_ms", 0) for x in full.timeline), d2["compute_stall_ms"])
        for row in full.timeline:
            self.assertAlmostEqual(row["end_ms"]-row["start_ms"], row["ms"])
            self.assertAlmostEqual(row["ms"], sum(row["ops_ms"].values()))
            for lane in row["lanes"]:
                if lane["emit"]:
                    self.assertIn(row["end_ms"], full.requests[int(lane["id"])]["token_ms"])

    def test_resource_capacity_and_progress(self):
        r = run(replace(P, tp=2), cfg=replace(CFG, contention="full"))
        slices = [s for e in r.metrics["dp"]["events"] for s in e["slices"]]
        for row in r.timeline:
            parts = row.get("contention_slices", [])
            self.assertAlmostEqual(sum((s["end_ms"]-s["start_ms"])*(1-s["fraction"]) for s in parts),
                                   row.get("contention_ms", 0))
            slices.extend(parts)
        for start in {s["start_ms"] for s in slices}:
            active = [s for s in slices if s["start_ms"] <= start < s["end_ms"]]
            for key in set().union(*(s["resources"] for s in active)):
                self.assertLessEqual(sum(s["resources"].get(key, 0)*s["fraction"] for s in active), 1+1e-10)

    def test_serial_and_startup(self):
        d = run(cfg=replace(CFG, contention="full", copy_overlap=0, startup_us=10)).metrics["dp"]
        self.assertEqual(d["compute_stall_ms"], 0)
        self.assertEqual(d["hidden_ms"], 0)
        for e in d["events"]:
            self.assertAlmostEqual(e["ms"], .01+2*(e["link_ms"]+e["hbm_ms"]))
            self.assertAlmostEqual(e["unblock_ms"], e["end_ms"])

    def test_no_execution_during_copy(self):
        r = run(cfg=replace(CFG, startup_us=1, copy_overlap=.4, contention="full"), block=4)
        self.assertEqual(r.metrics["dp"]["peak_inflight"], 2)
        active = next(x for x in r.timeline if "copy_requests" in x)
        self.assertEqual(active["pinned_pages"], 4)
        for e in r.metrics["dp"]["events"]:
            self.assertGreater(e["unblock_ms"], e["start_ms"])
            for row in r.timeline:
                if row["start_ms"] < e["end_ms"] and row["end_ms"] > e["start_ms"]:
                    self.assertNotIn(e["request"], [x["id"] for x in row["lanes"]])
                    self.assertGreaterEqual(row["start_ms"], e["unblock_ms"])

    def test_pipeline_and_window(self):
        r = predict(replace(M, window=3), replace(P, pp=2, tp=2), requests=TRACE, serving=CFG,
                    kv_dtype="int8", kv_group_size=32, attention_backend="paged", block=2)
        e = r.metrics["dp"]["events"][0]
        self.assertEqual(len(e["stage_bytes"]), 2)
        self.assertEqual(e["bytes"], 3*2*2*2*68)
        self.assertAlmostEqual(sum(x["bytes"] for x in e["slices"]), e["bytes"])

    def test_budget_and_forecast(self):
        d = run(cfg=replace(CFG, max_inflight=1)).metrics["dp"]
        self.assertEqual(d["peak_inflight"], 1)
        self.assertEqual(d["link_wait_ms"], 0)
        a, b = run(cfg=replace(CFG, contention="hbm")).metrics["dp"]["events"]
        self.assertGreater(b["estimated_copy_ms"], a["estimated_copy_ms"])
        self.assertGreater(a["estimated_source_stall_ms"], 0)

    def test_planner(self):
        opts = dict(requests=TRACE, serving=CFG)
        rows = search(M, 2, batches=[4], dp_sizes=[2], inflight_limits=[1, 2],
                      contention_modes=["none", "hbm", "full"], **opts)
        self.assertEqual(len(rows), 6)
        self.assertEqual({x.metrics["dp"]["peak_inflight"] for x in rows}, {1, 2})
        self.assertEqual(analyze(M, P, **opts)["prediction"]["metrics"]["dp"]["count"], 2)
        self.assertEqual(len(sensitivity(M, P, "max_inflight", [1, 2], **opts)), 2)
        self.assertEqual(len(sensitivity(M, P, "contention", ["none", "full"], **opts)), 2)

    def test_invalid(self):
        for bad in (dict(max_inflight=True), dict(max_inflight=0), dict(contention="auto")):
            with self.assertRaises(ValueError):
                ServingConfig(**bad)
        with self.assertRaises(ValueError):
            search(M, 2, requests=TRACE, inflight_limits=[])
