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
