"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


class ResourceClock(unittest.TestCase):
    def test_serial_overlap_and_partial(self):
        from ifsim.execution_engine.fair import Joint
        from types import SimpleNamespace
        for same, start, end in [(True, 0, 5), (False, 0, 4), (True, 1, 5), (True, 4, 5)]:
            engine = Joint(None, SimpleNamespace(contention="full", max_inflight=2), None)
            engine.phases = lambda e: [(e["ms"], {e["resource"]: 1.})]
            a = engine.preview(0, dict(ms=4, resource="hbm/0"), 0)
            engine.commit(a)
            if start:
                self.assertEqual(engine.advance(0, start), start)
            b = engine.preview(start, dict(ms=1, resource="hbm/0" if same else "hbm/1"), 0)
            engine.commit(b)
            while engine.running or engine.queue:
                start = engine.advance(start, 10)
            self.assertEqual(start, end)
            if len(a["segments"]) == 3:
                self.assertEqual([(v["end"], v["speed"]) for v in a["segments"]], [(1, 1), (3, .5), (5, 1)])

    def test_one_stage(self):
        opts = dict(plan=s.Plan(batch=2), requests=[s.Request("a", 16, 6), s.Request("b", 16, 4)])
        base = run(**opts, integrated=True)
        x = run(**opts, integrated=dict(timeline=True, required=["timeline"]))
        for r, t in zip(base.requests, x.requests):
            self.assertEqual(len(r["token_ms"]), len(t["token_ms"]))
            for a, b in zip(r["token_ms"], t["token_ms"]):
                self.assertAlmostEqual(a, b)
        self.assertEqual(x.metrics["resource_clock"]["commits"], 10)

    def test_actual_slices(self):
        def case(gpu, at=0):
            window = dict(resource=f"sm/{gpu}", start_ms=at, end_ms=at+2)
            return run(plan=s.Plan(pp=2, batch=2),
                       requests=[s.Request("a", 16, 4), s.Request("b", 16, 4)],
                       performance_model="hardware_aware", target_tpot_ms=5,
                       cuda=dict(cuda_graph=True, capture_us=10, replay_us=5, cta_schedule=True),
                       integrated=dict(timeline=dict(reservations=[window], microbatch_size=1)))
        a, b, c = case(0), case(2), case(1, 5)
        self.assertAlmostEqual(b.elapsed_ms, c.elapsed_ms)
        self.assertAlmostEqual(a.elapsed_ms - b.elapsed_ms, 2 - .015)
        self.assertLessEqual(max(a.metrics["resource_clock"]["peak_load"].values()), 1.000001)
        self.assertEqual(a.metrics["resource_clock"]["commits"], 8)
        self.assertGreater(a.metrics["pipeline"]["max_inflight"], 1)
        self.assertEqual(a.metrics["cuda"]["captures"], 2)
        self.assertTrue(any(0 < s["load"].get("sm/0", 0) < 1 for v in a.timeline
                            for s in v["pipeline"]["events"][0]["segments"]))
        self.assertAlmostEqual(a.timeline[0]["end_ms"], a.requests[0]["token_ms"][0])

    def test_rollback_and_import(self):
        common = dict(requests=[s.Request("a", 16, 6), s.Request("b", 16, 4)],
                      plan=s.Plan(pp=2, batch=2), integrated=dict(timeline=dict(microbatch_size=1)))
        x = run(**common, experiment=dict(speculation=dict(k=2, acceptance=0, rollback_us=10)))
        self.assertEqual(x.metrics["resource_clock"]["commits"], 10)
        self.assertGreater(sum(r["rollback_ms"] for r in x.timeline), 0)
        y = run(**common, cached_tokens=4, kv_source=s.Plan(), block=2,
                cuda=dict(dma_engines=2, copy_streams=2), serving=dict(max_inflight=2))
        self.assertIn("import/0", y.metrics["resource_clock"]["service"])
        self.assertGreater(y.metrics["pipeline"]["dma"]["resource_wait_ms"], 0)
        window = dict(resource="hbm/0", start_ms=0, end_ms=2)
        with self.assertRaisesRegex(ValueError, "overcommitted"):
            run(integrated=dict(timeline=dict(reservations=[window, window])))
