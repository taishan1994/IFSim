import json
import unittest
from dataclasses import replace

from ifsim import (
    CacheTopology,
    Model,
    PDConfig,
    Plan,
    PrefixCacheConfig,
    Request,
    analyze,
    predict,
    search,
)

M = Model(128, 2, 8, 2, 16, 256, 512, 4096)
T = CacheTopology(gpus_per_node=1, engines=1)
BASE = PrefixCacheConfig(block_tokens=8, hbm_bytes=4096, topology=T, trace=True)


def prompt(key, at=0, length=9, output=1, token=1, **kwargs):
    return Request(key, length, output, at, token_ids=[token] * length, **kwargs)


def turns(think=0.1):
    return [
        prompt("p", length=9, output=8, generated_ids=list(range(8))),
        prompt("tool", length=1, parent_id="p", think_ms=think),
    ]


class TurnTests(unittest.TestCase):
    def test_turn_dependencies_and_last_sample(self):
        r = predict(M, prefix_cache=BASE, requests=turns()[::-1])
        parent, child = r.requests
        self.assertAlmostEqual(child["arrival_ms"], parent["end_ms"] + 0.1)
        self.assertEqual(child["prompt_tokens"], 18)
        self.assertEqual(child["cache_hit_tokens"], 16)
        self.assertEqual(r.metrics["prefix_cache"]["decoded_blocks"], 1)
        trace = [
            prompt("p", length=8, output=8, generated_ids=[3] * 8),
            prompt("tool", length=1, parent_id="p"),
        ]
        r = predict(M, prefix_cache=BASE, requests=trace)
        self.assertEqual(r.requests[1]["cache_hit_tokens"], 8)

    def test_parallel_tools(self):
        tr = turns(0) + [prompt("b", length=1, parent_id="p", think_ms=0.3, token=5)]
        r = predict(M, Plan(batch=2), prefix_cache=BASE, requests=tr)
        self.assertEqual(r.metrics["dependent_turns"], 2)
        self.assertAlmostEqual(r.requests[2]["arrival_ms"], r.requests[0]["end_ms"] + 0.3)
        self.assertEqual(r.requests[2]["cache_hit_tokens"], 16)

    def test_pd_return(self):
        r = predict(M, prefix_cache=BASE, pd=PDConfig(), requests=turns())
        m = r.metrics["prefix_cache"]
        self.assertEqual(m["return_bytes"], 2048)
        self.assertEqual(r.requests[-1]["cache_hit_tokens"], 16)
        self.assertAlmostEqual(m["link_bytes"]["rdma@0"], 9 * 256 + 2048)
        self.assertAlmostEqual(m["link_bytes"]["rdma@1"], 9 * 256 + 2048)
        self.assertEqual(sum(x["kind"] == "cache_return" for x in r.timeline), 1)

    def test_invalid_turns(self):
        for tr in [
            [prompt("orphan", parent_id="x")],
            [prompt("x", parent_id="y"), prompt("y", parent_id="x")],
            [prompt("p"), prompt("child", parent_id="p")],
            [prompt("p", generated_ids=[0]), prompt("child", parent_id="p", cache_namespace="x")],
        ]:
            with self.assertRaises(ValueError):
                predict(M, prefix_cache=BASE, requests=tr)
        with self.assertRaises(ValueError):
            predict(M, requests=turns())


class TopologyTests(unittest.TestCase):
    def test_colocation(self):
        cfg = replace(BASE, topology=replace(T, gpus_per_node=2, colocate=True))
        r = predict(M, prefix_cache=cfg, pd=PDConfig(), requests=[prompt("x", output=2)])
        self.assertEqual(set(r.metrics["prefix_cache"]["link_bytes"]), {"nvlink@0"})
        self.assertAlmostEqual(r.metrics["prefix_cache"]["link_bytes"]["nvlink@0"], 9 * 256)

    def test_pd_and_cache_share_pcie(self):
        cfg = replace(BASE, hbm_bytes=0, dram_bytes=8192, topology=replace(T, pcie_gbs=1.0))
        r = predict(M, prefix_cache=cfg, pd=PDConfig(), requests=[prompt("x", output=2)])
        m = r.metrics["prefix_cache"]
        self.assertGreater(m["pd_overlap_ms"], 0.0)
        self.assertAlmostEqual(m["link_bytes"]["pcie@0"], 2048 + 9 * 256)
        for x in r.timeline:
            if x["kind"] == "fabric":
                self.assertLessEqual(x["links_gbs"].get("pcie@0", 0), 1.0 + 1e-9)
        self.assertAlmostEqual(r.requests[0]["transfer_tail_ms"], (2048 + 9 * 256) / 1e6)

    def test_nvme_stages(self):
        cfg = replace(BASE, hbm_bytes=0, nvme_bytes=4096, startup_us=2)
        r = predict(M, prefix_cache=cfg, requests=[prompt("a"), prompt("b", 0.1)])
        m = r.metrics["prefix_cache"]
        self.assertEqual(m["nvme_tokens"], 8)
        self.assertEqual(m["offload_bytes"], 4096)
        self.assertEqual(m["reload_bytes"], 4096)
        self.assertAlmostEqual(m["link_bytes"]["nvme@0"], 4096)
        self.assertAlmostEqual(m["link_bytes"]["pcie@0"], 8192)
        self.assertAlmostEqual(r.requests[-1]["cache_fetch_ms"], 0.004 + 2048 / 7e6 + 2048 / 64e6)
        self.assertEqual(m["peak_engines"], 1)

    def test_kernel_and_dma_bound(self):
        cfg = replace(BASE, hbm_bytes=0, dram_bytes=2**20, topology=replace(T, pcie_gbs=8000, dram_gbs=8000))
        r = predict(M, prefix_cache=cfg, requests=[prompt("a", length=129)], prefill_chunk_size=16)
        self.assertGreater(r.metrics["hbm_stall_ms"], 0)
        samples = [s for x in r.timeline if x["kind"] == "fabric" for s in x["hbm"]]
        self.assertTrue(samples)
        for s in samples:
            self.assertLessEqual(s["dma_gbs"] + s["compute_gbs"], s["hbm_gbs"] + 1e-7)

    def test_replica_paths(self):
        for n, link in [(1, "rdma@0"), (2, "nvlink@0")]:
            cfg = replace(BASE, replicate_after=1, topology=replace(T, gpus_per_node=n))
            tr = [prompt("a"), prompt("b", 0.1), prompt("c", 0.2)]
            r = predict(M, Plan(dp=2), prefix_cache=cfg, requests=tr)
            m = r.metrics["prefix_cache"]
            self.assertEqual(m["replica_blocks"], 1)
            self.assertEqual(m["replica_bytes"], 2048)
            self.assertAlmostEqual(m["link_bytes"][link], 2048)

    def test_pending_data_guard(self):
        cfg = replace(BASE, hbm_bytes=0, dram_bytes=4096, topology=replace(T, pcie_gbs=0.05))
        r = predict(M, Plan(batch=2), prefix_cache=cfg, requests=[prompt("a"), prompt("b", 0.001)])
        self.assertEqual(r.requests[-1]["cache_hit_tokens"], 8)
        self.assertGreater(r.requests[-1]["cache_fetch_ms"], 0.08)
        self.assertGreaterEqual(r.requests[-1]["first_ms"], r.requests[-1]["cache_ready_ms"])

    def test_invalid_config(self):
        for options in ({"pcie_gbs": 0}, {"dma_share": 1}, {"engines": 0}):
            with self.assertRaises(ValueError):
                CacheTopology(**options)
        with self.assertRaises(ValueError):
            PrefixCacheConfig(read_policy="fastest")
        with self.assertRaises(ValueError):
            replace(BASE, sharing=False, replicate_after=1)


class PolicyTests(unittest.TestCase):
    def test_deadline_vs_fastest(self):
        cfg = replace(BASE, hbm_bytes=0, dram_bytes=4096, topology=replace(T, pcie_gbs=0.05))
        for policy, limit, hit in [
            ("reuse", 0.01, 8),
            ("fastest", 1, 0),
            ("deadline", 0.01, 0),
            ("deadline", 1, 8),
        ]:
            r = predict(
                M,
                prefix_cache=replace(cfg, read_policy=policy),
                requests=[prompt("a"), prompt("b", 0.2, ttft_budget_ms=limit)],
            )
            self.assertEqual(r.requests[-1]["cache_hit_tokens"], hit)
            self.assertEqual(r.metrics["prefix_cache"]["recomputed_tokens"], 8 - hit)
            self.assertEqual(r.ttft_slo["met"], policy != "reuse")

    def test_prefetch_slack(self):
        trace = [
            prompt("a"),
            prompt("b", 0.1, token=2),
            prompt("late", 0.2, ttft_budget_ms=0.1),
            prompt("urgent", 0.2, token=2, ttft_budget_ms=0.01),
        ]
        for policy, first in [("fifo", "late"), ("slack", "urgent")]:
            cfg = replace(BASE, hbm_bytes=0, dram_bytes=4096, prefetch_policy=policy)
            r = predict(M, Plan(batch=2), prefix_cache=cfg, requests=trace)
            self.assertEqual(next(x["id"] for x in r.timeline if x["kind"] == "cache_reload"), first)

    def test_search_and_analyze(self):
        opts = {"requests": turns(), "target_ttft_ms": 1.0}
        rows = search(
            M,
            1,
            batches=[1],
            objective="goodput",
            cache_configs=[replace(BASE, read_policy="fastest"), replace(BASE, read_policy="deadline")],
            **opts,
        )
        self.assertEqual(len(rows), 2)
        report = analyze(M, prefix_cache=BASE, **opts)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["prediction"]["metrics"]["dependent_turns"], 1)
