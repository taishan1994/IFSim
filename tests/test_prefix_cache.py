import json
import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import (Model, Plan, PDConfig, PrefixCacheConfig, RadixTree, Request,
                   analyze, predict, reshard_kv, search)
from ifsim.schedule import Incompatible


M = Model(128, 2, 8, 2, 16, 256, 512, 4096)
C = PrefixCacheConfig(block_tokens=8, hbm_bytes=8192, trace=True)


def req(name, blocks, at, output=1, namespace="default", tail=1):
    ids = [token for token in blocks for _ in range(8)]
    return Request(name, len(ids)+tail, output, at, token_ids=ids, cache_namespace=namespace)


def hits(r):
    return {j["id"]: j["cache_hit_tokens"] for j in r.requests}


class PrefixTests(unittest.TestCase):
    def test_radix_identity(self):
        t = RadixTree(2)
        a = t.path([1,2,3,4,5])
        b = t.path([1,2,4,3])
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        self.assertNotEqual(t.path([5,6,3,4])[1], a[1])
        self.assertNotEqual(t.path([1,2], "tenant")[0], a[0])

    def test_branch_isolation_and_full_prompt(self):
        tr = [req("a", [1,2], 0), req("b", [1,3], .1), req("c", [1,2], .2, tail=0),
              req("d", [1,2], .3, namespace="separate"), req("e", [1,2], .4)]
        r = predict(M, requests=tr, prefix_cache=replace(C, hbm_bytes=5*2048))
        self.assertEqual(hits(r), dict(a=0, b=8, c=8, d=0, e=16))
        m = r.metrics["prefix_cache"]
        self.assertAlmostEqual(m["hit_rate"], 32/84)
        self.assertEqual(m["computed_tokens"], sum(x["tokens"] for x in r.timeline if x["kind"]=="prefill"))

    def test_simultaneous_miss(self):
        r = predict(M, Plan(batch=2), requests=[req("a",[1],0), req("b",[1],0)], prefix_cache=C)
        self.assertEqual(hits(r), dict(a=0, b=0))
        self.assertEqual(r.metrics["prefix_cache"]["peak_blocks"]["hbm"], 1)

    def test_three_tiers(self):
        c = replace(C, hbm_bytes=4096, dram_bytes=2048, nvme_bytes=2048)
        rows = [req("a", [1,2,3,4], 0), req("b", [1,2,3,4], .1)]
        r = predict(M, prefix_cache=c, requests=rows)
        m = r.metrics["prefix_cache"]
        self.assertEqual(m["block_bytes"], 2048)
        self.assertEqual(m["peak_blocks"], dict(hbm=2,dram=1,nvme=1))
        self.assertEqual(r.requests[-1]["cache_tiers"], {"hbm":16, "dram":8, "nvme":8})
        self.assertEqual(m["reload_bytes"], 3*2048)
        self.assertEqual(m["offload_bytes"], 3*2048)
        self.assertGreater(r.requests[-1]["cache_fetch_ms"], 0)
        ports = {}
        for e in r.timeline:
            if "port" in e:
                self.assertGreaterEqual(e["start_ms"], ports.get(e["port"], 0))
                ports[e["port"]] = e["end_ms"]

    def test_async_prefetch(self):
        trace = [req("a",[1],0), Request("b",1000,1,.1), req("c",[1],.1)]
        opts = dict(requests=trace)
        c = replace(C, hbm_bytes=0, dram_bytes=2048, dram_gbs=.1)
        async_result = predict(M, Plan(batch=2), prefix_cache=c, **opts)
        sync = predict(M, Plan(batch=2), prefix_cache=replace(c, prefetch=False), **opts)
        self.assertEqual(hits(async_result), hits(sync))
        self.assertGreater(async_result.metrics["prefix_cache"]["overlap_request_ms"], 0)
        self.assertLess(async_result.elapsed_ms, sync.elapsed_ms)
        first = next(x for x in async_result.timeline if x["kind"]=="prefill" and "c" in x["ids"])
        self.assertGreaterEqual(first["start_ms"], async_result.requests[-1]["cache_ready_ms"])

    def test_promotion(self):
        c = replace(C, hbm_bytes=2048, dram_bytes=2048)
        tr = [req(str(i), [k], i*.1) for i,k in enumerate([1,2,1,1])]
        r = predict(M, prefix_cache=c, requests=tr)
        self.assertEqual([x["cache_tiers"] for x in r.requests], [{},{},{"dram":8},{"hbm":8}])
        self.assertEqual(r.metrics["prefix_cache"]["promotions"], 1)

    def test_disabled_does_not_evict(self):
        r = predict(M, requests=[req("a",[1,2],0)], prefix_cache=replace(C,hbm_bytes=0))
        self.assertEqual(r.metrics["prefix_cache"]["evicted_blocks"], 0)
        self.assertEqual(r.metrics["prefix_cache"]["rejected_blocks"], 2)

    def test_cache_misses_are_private(self):
        tr = [Request(str(i), 25, 1, i*.1) for i in range(3)]
        r = predict(M, requests=tr, prefix_cache=C)
        self.assertEqual(r.metrics["prefix_cache"]["hit_rate"], 0)
        self.assertEqual(r.metrics["prefix_cache"]["radix_nodes"], 0)

    def test_live_pin(self):
        tr = [req("a",[1],0),req("b",[1],.1,tail=100),req("c",[2],.1),
              req("d",[1],.2)]
        r = predict(M,Plan(batch=2),requests=tr,prefill_chunk_size=16,
                    prefix_cache=replace(C,hbm_bytes=2048))
        self.assertEqual(hits(r)["d"], 8)
        self.assertLessEqual(r.metrics["prefix_cache"]["peak_blocks"]["hbm"],1)

    def test_eviction(self):
        tr = [req(str(i), [key], i*.1) for i, key in enumerate([1,1,1,2,3,1])]
        observed = {}
        for policy in ("lru", "lfu", "cost"):
            c = replace(C, hbm_bytes=4096, policy=policy)
            r = predict(M, requests=tr, prefix_cache=c)
            self.assertGreater(r.metrics["prefix_cache"]["evicted_blocks"], 0)
            observed[policy] = hits(r)["5"]
        self.assertEqual(observed, {"lru":0, "lfu":8, "cost":8})

    def test_root_survives_capacity_pressure(self):
        tr = [req("a", [1,2,3],0), req("b", [1,2,3],.1)]
        r = predict(M, requests=tr, prefix_cache=replace(C,hbm_bytes=4096))
        self.assertEqual(hits(r)["b"], 16)

    def test_peer_and_routing(self):
        tr = [req("a",[1],0), req("b",[1],.1)]
        cfg = PDConfig(prefill_instances=2, route_policy="round_robin")
        peer = predict(M, requests=tr, prefix_cache=C, pd=cfg)
        private = predict(M, requests=tr, prefix_cache=replace(C,sharing=False), pd=cfg)
        local = predict(M, requests=tr, prefix_cache=C, pd=replace(cfg,route_policy="cache_aware"))
        self.assertEqual(peer.metrics["prefix_cache"]["peer_bytes"],2048)
        self.assertEqual(hits(private)["b"],0)
        self.assertEqual(local.requests[-1]["cache_tiers"], {"hbm":8})
        self.assertEqual(local.requests[-1]["p"],local.requests[0]["p"])

    def test_pd_transfer_includes_cached_rows(self):
        tr = [req("a",[1,2],0,3), req("b",[1,2],.1,3)]
        for layerwise in [True, False]:
            cfg = PDConfig(layerwise=layerwise,prefill_plan=Plan(tp=2))
            r = predict(M, Plan(tp=4, dcp=2), requests=tr, prefix_cache=C,
                        pd=cfg, prefill_chunk_size=8, kv_dtype="int8", kv_group_size=8)
            expected = reshard_kv(M,cfg.prefill_plan,r.plan,17,kv_dtype="int8",kv_group_size=8)
            self.assertEqual(hits(r)["b"],16)
            self.assertEqual(r.requests[-1]["payload_bytes"],expected["bytes"])

    def test_single_pool(self):
        r = predict(M, Plan(batch=2), requests=[req("a",[1],0,4),req("b",[1,2],0,3)],
                    prefix_cache=C,prefill_chunk_size=8)
        self.assertEqual(r.cards,1)
        self.assertEqual(r.metrics["payload_bytes"],0)
        self.assertTrue(r.metrics["unified"])
        spans = [e for e in r.timeline if e["kind"] in ("prefill","decode")]
        self.assertTrue(all(a["end_ms"] <= b["start_ms"] for a,b in zip(spans,spans[1:])))

    def test_single_pool_report(self):
        tr = [req("a",[1],0,3),req("b",[1],.1,3)]
        report = analyze(M, prefix_cache=vars(C), requests=tr)
        json.dumps(report)
        self.assertEqual(report["prediction"]["metrics"]["prefix_cache"]["computed_tokens"],10)

    def test_gdn_snapshot(self):
        m = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/qwen3.8-27b")
        cache = replace(C, hbm_bytes=2**30)
        r = predict(m, requests=[req("a",[1,2],0),req("b",[1,2],100)], prefix_cache=cache)
        self.assertEqual(hits(r)["b"],16)
        self.assertEqual(r.metrics["prefix_cache"]["block_bytes"],reshard_kv(m,Plan(),Plan(),8)["bytes"])

    def test_joint_search(self):
        tr = [req("a",[1,2],0),req("b",[1,2],.1)]
        configs = [replace(C,hbm_bytes=size) for size in (0,2048,4096,8192)]
        rows = search(M,1,batches=[1],requests=tr,cache_configs=configs,
                      min_cache_hit_rate=.4,max_cache_hbm_bytes=4096,objective="goodput")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0].metrics["prefix_cache"]["config"]["hbm_bytes"],4096)
        self.assertFalse(search(M,1,batches=[1],requests=tr,prefix_cache=replace(C,hbm_bytes=2**40)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Request("x",1,1,token_ids=[1,2])
        with self.assertRaises(ValueError):
            predict(M,prefix_cache=C,requests=[req("x",[1],0)],cached_tokens=1)
        with self.assertRaises(Incompatible):
            predict(M,block=3,prefix_cache=C)
        with self.assertRaises(ValueError):
            search(M,2,cache_configs=[C,replace(C,shared_tokens=16)])
        with self.assertRaises(ValueError):
            search(M,2,prefix_cache=C,min_cache_hit_rate=2)
