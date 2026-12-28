"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


class CacheState(unittest.TestCase):
    def test_reuse_and_eviction(self):
        from ifsim.hardware.cache_state import DeviceCache, Domain
        from ifsim.planner.integration import Transactions
        for n in (256, 512):
            c = DeviceCache(n)
            self.assertEqual(c.access("A", 256, write=True, back=True), (0, 256, 0))
            self.assertEqual(c.access("B", 256)[2], 256 if n == 256 else 0)
            self.assertEqual(c.access("A", 256)[0], 0 if n == 256 else 256)
        d = Domain(Transactions(state="cold", l2_bytes=512))
        rejected, actual = d.preview(), d.preview()
        rejected.cache(0).access("B", 64)
        actual.cache(0).access("A", 128)
        actual.commit()
        self.assertEqual([x["key"] for x in d.snapshot()], ["A"])
        with self.assertRaisesRegex(ValueError, "stale"):
            rejected.commit()
        self.assertEqual(d.preview(1).cache(0).access("A", 128)[0], 0)

    def test_commit_rounds_and_snapshot(self):
        def price(state, namespace="m", initial=(), **kw):
            return run(integrated=dict(trace=True, required=["cache_state"],
                       transactions=dict(l2_bytes=2**22, state=state, namespace=namespace,
                                         initial=initial, l2_gbs=15000)), **kw)
        cold = price("cold")
        hot = price("steady")
        snapshot = cold.execution["l2_snapshot"]
        self.assertLess(hot.ttft_ms, cold.ttft_ms)
        self.assertEqual(price("snapshot", initial=snapshot).ttft_ms, hot.ttft_ms)
        self.assertEqual(price("snapshot", "other", snapshot).ttft_ms, cold.ttft_ms)
        self.assertLess(cold.tpot_ms, run(integrated=True).tpot_ms)
        single = price("cold", requests=[s.Request("x", 16, 4)])
        self.assertAlmostEqual(single.tpot_ms, cold.tpot_ms)
        self.assertFalse(any("_cache_pending" in r for r in single.timeline))

    def test_writeback_and_rollback(self):
        cfg = dict(trace=True, fusion=False, transactions=dict(state="cold", l2_bytes=65536, write_back=True))
        r = run(integrated=cfg, theory=dict(verification=dict(strict=True)))
        v = r.execution["integrated_trace"][0]["summary"]
        self.assertGreater(v["writeback_bytes"], 0)
        self.assertEqual(v["read_bytes"] + v["write_bytes"] + v["writeback_bytes"],
                         v["hbm_bytes"] + v["l2_hit_bytes"] + v["deferred_bytes"])
        def stream(target):
            return run(plan=s.Plan(batch=2), requests=[s.Request("a", 32, 4), s.Request("b", 256, 2)],
                       prefill_chunk_size=128, target_tpot_ms=target, integrated=cfg,
                       experiment=dict(pipeline=dict(microbatch_size=2, streaming=True)))
        x, y = stream(None), stream(30)
        self.assertEqual(x.execution["l2_snapshot"], y.execution["l2_snapshot"])
        self.assertEqual(x.elapsed_ms, y.elapsed_ms)


class StagedPipeline(unittest.TestCase):
    def test_equal_and_ragged(self):
        from ifsim.hardware.inner_loop import pipeline_time
        from ifsim.hardware.stages import schedule
        for buffers in (1, 2, 4):
            for load, compute in ((2, 5), (4, 1)):
                ts, _ = schedule([(load, 0, 0, compute, 0)]*7, buffers, 1)
                self.assertEqual(ts, pipeline_time(7, buffers, load, compute))
        ts, steps = schedule([(2, 1, 1, 5, 1), (3, 2, 1, 2, 1), (1, 1, 1, 1, 1)], 2, 1, trace=True)
        self.assertEqual(steps, [[0, 2, 3, 4, 9, 10], [2, 5, 7, 8, 11, 12], [10, 11, 12, 13, 14, 15]])
        self.assertEqual(ts, 15)

    def test_queue_reaches_planner(self):
        def price(q):
            return run(prompt=256, performance_model="hardware_aware",
                       integrated=dict(required=["staged"], trace=True,
                                       buffering=dict(latency_us=.1, buffers=3, queue_depth=q, keep_steps=True)),
                       theory=dict(verification=dict(strict=True)))
        a, b = price(1), price(3)
        self.assertGreater(a.ttft_ms, b.ttft_ms)
        self.assertGreater(a.tpot_ms, b.tpot_ms)
        k = next(x for x in b.execution["integrated_trace"][0]["kernels"] if "tail_k" in x)
        self.assertIsNone(k["sfu_ms"])
        self.assertEqual(len(k["pipeline_timepoints"]), k["k_tiles"])
        self.assertEqual(k["selected_tile"]["stages"], 3)

    def test_candidate_uses_staged_price(self):
        from ifsim.hardware.execution import kernel_cost
        from ifsim.planner.integration import Buffering
        from dataclasses import replace
        p = s.PROFILES["b200_sxm"]
        cfg = Buffering(staged=True, latency_us=.4, queue_depth=2)
        def quote(tiles):
            return kernel_cost(s.Work(2*257*130*128, 2*(257*130 + 130*128 + 257*128)),
                               B.hardware(), replace(p, tiles=tiles), s.Scenario(),
                               (257, 130, 128, 1, 1), buffering=cfg)
        trials = [quote([t]) for t in p.tiles]
        self.assertEqual(min(x["pipeline_us"] for x in trials), quote(p.tiles)["pipeline_us"])
