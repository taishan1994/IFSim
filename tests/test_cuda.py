import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import CudaConfig, Model, Plan, Request, ServingConfig, analyze, predict, search, sensitivity
from ifsim.fabric import arbitrate

M = Model(256, 4, 4, 2, 64, 512, 1024, 8192)
P = Plan(dp=2, batch=4)
TRACE = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 16, 1, 10, 1, 14, 1])]
SERVE = ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=1, max_inflight=2, contention="full")
CFG = CudaConfig(copy_streams=2, dma_engines=2, kernel_trace=True)
ROOT = Path(__file__).resolve().parents[1]


def replay(cfg=CFG, plan=P, **kw):
    return predict(M, plan, requests=TRACE, serving=SERVE, cuda=cfg, **kw)


class CudaTests(unittest.TestCase):
    def test_fifo_vs_engine(self):
        for streams, engines, reason in ((1, 2, "stream"), (2, 1, "engine"), (2, 2, None)):
            d = replay(replace(CFG, copy_streams=streams, dma_engines=engines)).metrics["dp"]
            a, b = d["events"]
            self.assertEqual(d["peak_dma"], min(streams, engines))
            for name in ("stream", "engine"):
                self.assertEqual(d[name+"_wait_ms"] > 0, reason == name)
            self.assertAlmostEqual(b["dma_start_ms"], a["end_ms"] if reason else a["start_ms"])
            self.assertEqual(b["estimated_queue_ms"] > 0, bool(reason))
            for e in (a, b):
                self.assertAlmostEqual(e["ms"], e["end_ms"]-e["start_ms"])
                self.assertAlmostEqual(e["ms"], sum(e[k] for k in ("isolated_ms", "stream_wait_ms",
                                       "engine_wait_ms", "link_wait_ms", "hbm_wait_ms")))
                self.assertAlmostEqual(sum(x["bytes"] for x in e["slices"]), e["bytes"])

    def test_separate_endpoints(self):
        trace = [Request(str(i), 8, n) for i, n in enumerate([9, 9, 1, 1]*2)]
        r = predict(M, Plan(dp=4, batch=2), requests=trace, serving=SERVE,
                    cuda=CudaConfig(copy_streams=1, dma_engines=1))
        self.assertEqual(r.metrics["dp"]["peak_dma"], 2)
        self.assertEqual(r.metrics["dp"]["engine_wait_ms"], 0)

    def test_progress_and_dependencies(self):
        r = replay(plan=replace(P, tp=2, pp=2))
        for row in r.timeline:
            ops = row["stream_trace"]
            self.assertAlmostEqual(row["start_ms"], ops[0]["start_ms"])
            self.assertAlmostEqual(row["end_ms"], ops[-1]["end_ms"])
            self.assertAlmostEqual(sum(row["ops_ms"].values()), row["ms"])
            self.assertAlmostEqual(sum(x["stall_ms"] for x in ops), row.get("contention_ms", 0))
            for a, b in zip(ops, ops[1:]):
                self.assertEqual(a["end_ms"], b["start_ms"])
            self.assertEqual(sum(x["op"] == "pipeline" for x in ops), 1)
            for layer in range(M.layers):
                names = [x["op"] for x in ops if x["layer"] == layer]
                self.assertLess(names.index("qkv"), names.index("attention"))
                self.assertLess(names.index("attention"), names.index("out"))
                self.assertLess(names.index("out"), names.index("attention_reduce"))
            self.assertTrue(any(x["stream"] == "comm" for x in ops))

    def test_priority(self):
        demands = [{"h": 1}, {"h": 1}, {"x": 1}]
        self.assertEqual(arbitrate(demands, 1, "compute_first"), [0, 1, 1])
        self.assertEqual(arbitrate(demands, 1, "copy_first"), [1, 0, 1])
        self.assertEqual(arbitrate(demands, 1, "fair"), [.5, .5, 1])
        for priority in ("fair", "copy_first", "compute_first"):
            r = replay(replace(CFG, priority=priority))
            dp = r.metrics["dp"]
            if priority == "compute_first":
                self.assertAlmostEqual(dp["compute_stall_ms"], 0)
            else:
                self.assertGreater(dp["compute_stall_ms"], 0)
            for event in dp["events"]:
                for row in r.timeline:
                    if row["end_ms"] > event["start_ms"] and row["start_ms"] < event["end_ms"]:
                        self.assertNotIn(event["request"], [x["id"] for x in row["lanes"]])

    def test_round_parity(self):
        baseline = replay(None)
        old = replay(CudaConfig(arbitration="round"))
        self.assertEqual(baseline.elapsed_ms, old.elapsed_ms)
        self.assertEqual(baseline.metrics["dp"]["events"], old.metrics["dp"]["events"])

    def test_graph_static_and_capture_once(self):
        cfg = CudaConfig(cuda_graph=True, capture_us=100, replay_us=5, launch_us=1)
        for exact in (True, False):
            opts = dict(prompt=128, output=11, exact_decode=exact)
            base = predict(M, **opts)
            graph = predict(M, cuda=cfg, **opts)
            eager = predict(M, cuda=replace(cfg, cuda_graph=False), **opts)
            cost = graph.execution["cuda_totals"]
            self.assertEqual((cost["captures"], cost["replays"]), (2, 11))
            self.assertAlmostEqual(cost["overhead_ms"], .255)
            self.assertAlmostEqual(graph.ttft_ms-base.ttft_ms, .105)
            self.assertAlmostEqual(graph.tpot_ms-base.tpot_ms, .015)
            self.assertAlmostEqual(eager.execution["cuda_totals"]["overhead_ms"], cost["kernels"]/1000)
            self.assertEqual(graph.peak, base.peak)

    def test_decode_graph_scope(self):
        cfg = CudaConfig(cuda_graph=True, graph_scope="decode", launch_us=1, replay_us=2, capture_us=10)
        r = predict(M, cuda=cfg, prompt=6, output=4)
        self.assertEqual(r.execution["cuda_totals"]["replays"], 3)
        self.assertEqual(r.execution["cuda_totals"]["captures"], 1)
        r = predict(M, cuda=cfg, requests=[Request("x", 6, 4)], prefill_chunk_size=3)
        self.assertEqual([x["cuda"]["mode"] for x in r.timeline], ["eager"]*2+["graph"]*3)
        self.assertEqual(r.metrics["cuda"]["captures"], 1)
        self.assertEqual(r.metrics["cuda"]["replays"], 3)

    def test_probe_isolation(self):
        cfg = CudaConfig(cuda_graph=True, capture_us=10, replay_us=2, kernel_trace=True)
        r = predict(M, Plan(dp=2), requests=[Request(str(i), 8, 4) for i in range(2)],
                    cuda=cfg, target_ttft_ms=5, target_tpot_ms=5)
        self.assertEqual(r.metrics["cuda"]["captures"], 4)
        self.assertEqual(r.metrics["cuda"]["replays"], 8)
        self.assertAlmostEqual(r.metrics["cuda"]["overhead_ms"], .056)
        for i in range(2):
            rows = [x for x in r.timeline if x["replica"] == i]
            self.assertEqual([x["cuda"]["captured"] for x in rows], [True, True, False, False])
            self.assertEqual(rows[0]["stream_trace"][0]["op"], "graph_submit")

    def test_graph_different_batch_and_slo(self):
        cfg = CudaConfig(cuda_graph=True, capture_us=100, replay_us=2)
        opts = dict(requests=[Request("a", 4, 3), Request("b", 4, 2)], target_tpot_ms=.05)
        r = predict(M, Plan(batch=2), cuda=cfg, **opts)
        self.assertEqual(r.metrics["cuda"]["captures"], 3)
        self.assertFalse(r.tpot_slo["met"])
        self.assertFalse(search(M, 1, batches=[2], cuda=cfg, **opts))

    def test_search_and_analysis(self):
        rows = search(M, 1, batches=[1], cuda_graph_modes=[True, False], cuda={"launch_us": 1})
        self.assertEqual({x.execution["cuda"]["cuda_graph"] for x in rows}, {True, False})
        opts = dict(requests=TRACE, serving=SERVE)
        rows = search(M, 2, batches=[4], dp_sizes=[2], copy_stream_counts=[1, 2],
                      dma_engine_counts=[1, 2], **opts)
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(sensitivity(M, P, "priority", ["fair", "copy_first"], cuda=CFG, **opts)), 2)
        data = analyze(M, Plan(), cuda={"launch_us": 1})
        self.assertAlmostEqual(data["decode_scenario_ms"]["communication"], 0)
        self.assertGreater(data["decode_scenario_ms"]["cuda_submit"], 0)

    def test_hybrid_order(self):
        m = Model.from_hf(ROOT/"examples/models/qwen3.8-27b")
        r = predict(m, requests=[Request("a", 8, 2)], cuda=CudaConfig(kernel_trace=True))
        for row, delta in zip(r.timeline, ["delta_chunk", "delta_step"]):
            ops = row["stream_trace"]
            names = [x["op"] for x in ops if x["layer"] == 0]
            self.assertLess(names.index("conv1d"), names.index(delta))
            self.assertLess(names.index(delta), names.index("gated_norm"))
            self.assertEqual(sum(x["op"] == "attention" for x in ops), 16)

    def test_config(self):
        for invalid in (dict(dma_engines=0), dict(copy_streams=False), dict(cuda_graph=1),
                        dict(replay_us=-1), dict(launch_us=float("nan")), dict(arbitration="bad"),
                        dict(priority="bad"), dict(kernel_trace=True, arbitration="round")):
            with self.assertRaises(ValueError):
                CudaConfig(**invalid)
        with self.assertRaises(ValueError):
            predict(M, cuda=CFG)
