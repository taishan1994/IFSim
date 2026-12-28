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


class Lifecycle(unittest.TestCase):
    def test_capacity_boundary(self):
        for block, delta in [(1, 768), (16, 4096)]:
            options = dict(block=block, integrated=dict(arena=dict(mode="simultaneous")))
            r = run(**options)
            mem = r.execution["residency"]
            cap, = mem["simultaneous_bytes"]
            self.assertEqual(mem["reserved_bytes"][0] - cap, delta)
            self.assertEqual(max(x["bytes"][0] for x in mem["rounds"]), cap)
            self.assertEqual(run(**options, requests=[s.Request("a", 16, 4)]).peak_bytes, cap)
            for mode in ("reserved", "simultaneous"):
                x = run(block=block, integrated=dict(arena=dict(mode=mode, capacity_bytes=cap)))
                self.assertEqual(x.fits, mode == "simultaneous")

    def test_contiguity(self):
        from ifsim.execution_engine.calendar import sweep
        def case(b):
            return sweep([dict(bytes=2, start=0, end=stop) for stop in b]
                         + [dict(bytes=4, start=1, end=2)], 1, 6)
        good, bad = case([1, 1, 2]), case([1, 2, 1])
        self.assertIsNone(good["oom"])
        self.assertEqual(bad["peak"], good["peak"])
        self.assertTrue(bad["oom"]["fragmentation"])
        self.assertEqual((bad["trace"][-1]["external"], bad["oom"]["largest"]), (2, 2))
        normal = run(integrated=dict(arena=dict(mode="simultaneous")))
        held = run(integrated=dict(arena=dict(mode="simultaneous", release_us=1), trace=True))
        self.assertGreater(held.stages[0].activation, normal.stages[0].activation)
        trace = held.execution["integrated_trace"][0]
        self.assertTrue(all(t["released_at_ms"] >= 0.001 for t in trace["tensors"].values()
                            if t["kind"] == "activation" and not t["alias"]))

    def test_retry_returns_pool(self):
        for pool in ("off", "shared", "private"):
            opts = dict(requests=[s.Request("a", 16, 4)],
                        cuda=dict(cuda_graph=True, graph_pool=pool, pool_alignment=256))
            base = run(integrated=dict(arena=dict(mode="simultaneous")), **opts)
            lease = dict(bytes=2**20, start=0, end=10, cancel_ms=1, delay_ms=2)
            cfg = dict(mode="simultaneous", capacity_bytes=int(base.peak_bytes), leases=[lease])
            x = run(integrated=dict(arena=cfg), **opts)
            self.assertAlmostEqual(x.elapsed_ms-base.elapsed_ms, 3)
            self.assertEqual(x.metrics["residency"]["wait_ms"], 3)
            self.assertEqual(x.metrics["cuda"], base.metrics["cuda"])
            self.assertEqual(x.peak_bytes, base.peak_bytes)

    def test_source_not_released_early(self):
        x = run(plan=s.Plan(dp=2, pp=2, batch=3),
                requests=[s.Request(str(i), 12, 8 if i%2 == 0 else 2) for i in range(8)],
                integrated=dict(arena=dict(mode="simultaneous"), timeline=dict(microbatch_size=2)),
                serving=dict(dp_migration="balance", copy_overlap=1, max_inflight=2))
        self.assertTrue(x.metrics["residency"]["source_pins"])
        for lease, e in zip(x.metrics["residency"]["source_pins"], x.metrics["pipeline"]["copies"]):
            self.assertEqual(lease["release_ms"], e["segments"][-1]["end"])
            self.assertFalse(any(r["start_ms"] < lease["release_ms"] and r["end_ms"] > lease["start_ms"]
                                 and any(q["id"] == lease["storage"] for q in r["lanes"]) for r in x.timeline))


class PhysicalRoutes(unittest.TestCase):
    def test_directed_pd_conservation(self):
        pd = s.PDConfig(trace=True, request_count=2, prefill_instances=2, decode_instances=2)
        def case(paths):
            return run(pd=pd, integrated=dict(network=dict(links={"a":.01, "b":.01}, paths=paths),
                                               required=["paths"]))
        a = case([dict(kind="pd", src=i, links=[k]) for i,k in enumerate("ab")])
        b = case([dict(kind="pd", links=["a", "b"])])
        self.assertEqual(a.metrics["payload_bytes"], b.metrics["payload_bytes"])
        self.assertEqual(a.metrics["path_bytes"], {"path/a":4096, "path/b":4096})
        self.assertEqual(b.metrics["path_bytes"], {"path/a":8192, "path/b":8192})
        self.assertAlmostEqual(b.elapsed_ms-a.elapsed_ms, .4096)
        self.assertLessEqual(max(sum(t["rates_gbs"]) for t in b.timeline if t["kind"] == "network"), .01)

    def test_tp_and_pipeline(self):
        def test(plan, kind):
            cfg = dict(network=dict(links={"u":.01}, paths=[dict(kind=kind, links=["u"])]), trace=True)
            x = run(plan=plan, integrated=cfg)
            y = run(plan=plan, integrated=cfg, requests=[s.Request("a",16,4)])
            self.assertAlmostEqual(x.ttft_ms, y.ttft_ms)
            n = sum(v["summary"]["path_bytes"] for v in x.execution["integrated_trace"])
            self.assertAlmostEqual(n, y.metrics["resource_clock"]["path_bytes"]["path/u"])
            self.assertIn("paths", y.pricing["applied"])
        for plan, kind in [(s.Plan(tp=2),"tp"), (s.Plan(pp=2),"pp")]:
            test(plan, kind)
        with self.assertRaisesRegex(ValueError, "defined links"):
            run(integrated=dict(network=dict(links={"a":1}, paths=[dict(kind="pd", links=["b"])])))

    def test_draft_and_kv(self):
        opts = dict(requests=[s.Request("a", 16, 4)])
        cfg = dict(network=dict(links={"u":.01}, paths=[dict(kind="*", links=["u"])]),
                   required=["paths"])
        imp = run(**opts, cached_tokens=8, kv_source=s.Plan(), integrated=cfg)
        n = imp.metrics["reshard"]["bytes"]
        self.assertAlmostEqual(imp.metrics["resource_clock"]["path_bytes"]["path/u"], n)
        opts["experiment"] = dict(speculation=dict(k=2, acceptance=1, draft=M, draft_pool={"workers":1}))
        x = run(**opts, integrated=cfg)
        b = sum(f["bytes"] for r in x.timeline for w in r.get("draft", {}).get("workers", [])
                for f in w["transfers"])
        self.assertAlmostEqual(x.metrics["resource_clock"]["path_bytes"]["path/u"], b)
        self.assertGreater(x.elapsed_ms, run(**opts, integrated=True).elapsed_ms)
        m = run(plan=s.Plan(dp=2, pp=2, batch=3),
                requests=[s.Request(str(i), 12, 8 if i%2 == 0 else 2) for i in range(8)],
                integrated=dict(network=dict(links={"u":.1},paths=[dict(kind="migrate", links=["u"])]),
                                required=["paths"], timeline=dict(microbatch_size=2)),
                serving=dict(dp_migration="balance", copy_overlap=1, max_inflight=2))
        self.assertAlmostEqual(sum(t["bytes"] for t in m.metrics["pipeline"]["copies"]),
                               m.metrics["resource_clock"]["path_bytes"]["path/u"])

    def test_cp_ep_and_offload(self):
        from dataclasses import replace
        for m, p, options in [(M, s.Plan(cp=2), {}),
                              (replace(M, experts=8, top=2, expert_dim=256),
                               s.Plan(ep=2), dict(moe=dict(chunks=1)))]:
            x = run(m, plan=p, integrated=dict(network=dict(
                links={"u":1}, paths=[dict(kind="*", links=["u"])])), **options)
            self.assertGreater(x.prefill_work["integrated_path_bytes"], 0)
            self.assertEqual(x.prefill_work["integrated_wire_bytes"], x.prefill_work["integrated_path_bytes"])
        prefix = s.PrefixCacheConfig(block_tokens=8, hbm_bytes=0, nvme_bytes=4096, startup_us=2,
                                     topology=s.CacheTopology(gpus_per_node=1, engines=1), trace=True)
        cfg = dict(network=dict(links={"u":1, "d":.5},
                   paths=[dict(kind="offload", links=["u"]), dict(kind="prefetch", links=["d"])]))
        r = s.predict(M, prefix_cache=prefix, requests=[
            s.Request(k,9,1,t,token_ids=[1]*9) for k,t in [("a",0),("b",.1)]], integrated=cfg)
        self.assertEqual(r.metrics["path_bytes"], {"path/u":4096., "path/d":4096.})
        self.assertAlmostEqual(r.requests[-1]["cache_fetch_ms"], .004 + 4096/5e5)
