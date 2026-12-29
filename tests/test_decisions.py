"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


class ServiceLimits(unittest.TestCase):
    def cases(self, metric, cap=0.01, pd=None):
        cfg = dict(qps=1000, arrivals="regular", warmup_ms=0, duration_ms=10,
                   min_samples=1, seeds=[1], min_success=1.)
        log = []
        target = "target_" + metric + "_ms"
        host = {"schedule_us" if metric == "ttft" else "sample_us": 100}
        s.search(M, 2 if pd else 1, batches=[1], device=B, prompt=16, output=4,
                 integrated={"host": host}, pd=pd, traffic=cfg,
                 **{"max_" + metric + "_ms": cap},
                 certify=dict(plans=[{}], log=log,
                              variants=dict(default={}, disabled={target: None},
                                            slow={target: 5}, strict={target: .001}),
                              cases=dict(relaxed={target: 5})))
        return {r["variant"]: r for r in log}

    def test_caps_survive_every_patch(self):
        for name in ("ttft", "tpot"):
            for item in self.cases(name).values():
                self.assertEqual(item["status"], "rejected")
                for case in item["cases"].values():
                    self.assertEqual(case[0]["success"], 0)
                    self.assertEqual(case[0]["good_qps"], 0)
                    self.assertEqual(case[0]["arrivals"], 10)

    def test_tighter_target_and_pool(self):
        for pd in (None, dict(prefill_device="b200")):
            rows = self.cases("ttft", cap=1, pd=pd)
            self.assertEqual(rows["default"]["status"], "accepted")
            self.assertEqual(rows["strict"]["status"], "rejected")
            self.assertEqual(rows["strict"]["targets"]["base"]["ttft_ms"], .001)
            self.assertEqual(rows["slow"]["targets"]["relaxed"]["ttft_ms"], 1)


class FinalResidency(unittest.TestCase):
    def test_same_boundary_both_entry_points(self):
        base = int(run(integrated=True).peak.total)
        allocation = dict(storage="tmp", start=0, end=1, bytes=4096)
        for delta in (0, -256, -3072):
            for standalone in (True, False):
                arena = dict(capacity_bytes=base+4096+delta)
                opts = dict(integrated=dict(arena=arena))
                if standalone:
                    opts["experiment"] = dict(lifetime=dict(allocations=[allocation]))
                else:
                    arena.update(allocations=[allocation])
                x = run(**opts, theory=dict(verification=dict(strict=True)))
                self.assertEqual(x.fits, delta == 0)
                self.assertEqual(x.peak.total, base+4096)
                self.assertEqual(x.execution["integrated_memory"][0]["peak_bytes"], x.peak.total)
                if standalone:
                    self.assertEqual(x.extensions["lifetime"][0]["oom"] is None, delta == 0)
                log = []
                winners = s.search(M, 1, batches=[1], prompt=16, output=4, device=B, **opts,
                                   certify=dict(plans=[{}], log=log))
                self.assertEqual(bool(winners), delta == 0)

    def test_no_resurrection_and_no_double_padding(self):
        opts = dict(integrated=dict(arena=dict(page=4096, capacity_bytes=1024,
                          allocations=[dict(bytes=512, start=1, end=2)])))
        x = run(**opts)
        y = run(**opts, experiment=dict(lifetime=dict(allocations=[])))
        self.assertEqual(x.peak, y.peak)
        self.assertFalse(y.fits)
        self.assertEqual(x.execution["integrated_memory"], y.execution["integrated_memory"])


class TileAdmission(unittest.TestCase):
    def test_six_to_one_and_empty(self):
        from dataclasses import replace
        p = s.PROFILES["b200_sxm"]
        def search(tiles, limit):
            return s.search(M, 1, batches=[1], device=B, prompt=1024, output=2,
                            performance_model="hardware_aware",
                            integrated=dict(trace=True, buffering=dict(smem_bytes=limit)),
                            execution_profile=replace(p, tiles=tiles), certify=dict(plans=[{}]))
        a = search(p.tiles, 12288)
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0].ttft_ms, search(p.tiles[:1], 10240)[0].ttft_ms)
        self.assertFalse(search(p.tiles[1:], 12288))
        self.assertFalse(search(p.tiles, 10239))
        self.assertEqual(a[0].tpot_ms, search(p.tiles[::-1], 12288)[0].tpot_ms)

    def test_minimum_over_legal_tiles(self):
        from dataclasses import replace
        from ifsim.hardware.execution import kernel_cost
        from ifsim.planner.integration import Buffering
        from ifsim.serving.schedule import Incompatible

        p = s.PROFILES["b200_sxm"]
        def cost(tiles, policy):
            return kernel_cost(s.Work(2*1024**3, 6*1024**2), B.hardware(),
                               replace(p, tiles=tiles), s.Scenario(),
                               (1024, 1024, 1024, 1, 1), buffering=policy)
        for policy in (Buffering(buffers=3), Buffering(smem_bytes=12288),
                       Buffering(tile_k=64, buffers=1), Buffering(tile_k=32)):
            legal = []
            for t in p.tiles:
                try:
                    legal.append(cost([t], policy)["us"])
                except Incompatible:
                    pass
            chosen = cost(p.tiles, policy)
            self.assertEqual(chosen["us"], min(legal))
            self.assertLessEqual(chosen["shared_per_cta"] * chosen["resident"], p.smem_per_sm)


class NetworkBill(unittest.TestCase):
    def test_routed_exchanges(self):
        from dataclasses import replace
        from ifsim.validation.billing import check_kernel_bill
        import json

        t = replace(M, experts=8, top=2, expert_dim=256)
        for chunks in (1, 2, 3):
            opts = dict(plan=s.Plan(ep=2), moe=dict(chunks=chunks, overlap=1))
            a = run(t, integrated=dict(trace=True), theory=dict(verification=dict(strict=True)), **opts)
            b = run(t, integrated=True, **opts)
            self.assertEqual((a.ttft_ms, a.tpot_ms), (b.ttft_ms, b.tpot_ms))
            for row in a.execution["integrated_trace"]:
                self.assertTrue(check_kernel_bill(json.loads(json.dumps(row))))
                self.assertEqual(row["summary"]["wire_bytes"], 33280 if row["phase"] == "prefill" else 2080)
                kernels = [k for k in row["kernels"] if "flow_records" in k]
                self.assertEqual({k["direction"] for k in kernels}, {"dispatch", "combine"})
                self.assertTrue(any(k["loopback_bytes"] for k in kernels))
                for k in kernels:
                    self.assertEqual(k["wire_bytes"] * 2, k["endpoint_bytes"])
                kernels[0]["flow_records"][0]["bytes"] += 1
                self.assertFalse(check_kernel_bill(row))

    def test_final_windows(self):
        from dataclasses import replace
        for mode in (False, dict(startup_us=2)):
            old = 0
            for reserved in (0, .9):
                cfg = dict(trace=True, network=mode,
                           events=dict(compute_reserved=reserved, hbm_reserved=reserved))
                a = run(replace(M, experts=8, top=2, expert_dim=256), plan=s.Plan(ep=2),
                        prompt=256, moe=dict(chunks=3, overlap=1, startup_us=2),
                        integrated=cfg, theory=dict(verification=dict(strict=True)))
                kernels = a.execution["integrated_trace"][0]["kernels"]
                window = sum(k["ms"] for k in kernels if k["name"].startswith("expert_"))
                self.assertAlmostEqual(window, a.prefill_work["moe_expert_ms"])
                self.assertAlmostEqual(window, a.prefill_work["moe_hidden_ms"])
                self.assertGreater(window, old)
                old = window
                for k in kernels:
                    if "rank_us" in k:
                        self.assertEqual(k["rank_us"][k["critical_rank"]], max(k["rank_us"]))
                b = run(plan=s.Plan(cp=2), prompt=1024, ring_overlap=1, integrated=cfg)
                for trace in b.execution["integrated_trace"][:1]:
                    ops = trace["kernels"]
                    for i, k in enumerate(ops):
                        if k["name"] == "cp_ring_kv":
                            pairs = k["step_pairs"]
                            expected = min(ops[i+1]["ms"] * pairs[0] / sum(pairs), k["network_raw_ms"])
                            self.assertAlmostEqual(k["hidden_ms"], expected)
                            self.assertAlmostEqual(k["network_raw_ms"], expected + k["ms"])


class PipelineAdmission(unittest.TestCase):
    def test_non_draining_dual_deadlines(self):
        from pathlib import Path
        q = s.Model.from_hf(Path(__file__).parents[1] / "examples/models/qwen3.8-27b")
        for pp in (1, 2):
            result = s.predict(
                q, plan=s.Plan(batch=2, pp=pp), device=B, integrated=True,
                requests=[s.Request("A", 16, 6), s.Request("B", 2048, 2, arrival_ms=.1)],
                prefill_chunk_size=2048, max_num_batched_tokens=4096,
                target_tpot_ms=10, target_ttft_ms=65,
                experiment=dict(pipeline=dict(microbatch_size=2, streaming=True)))
            self.assertTrue(result.tpot_slo["met"])
            self.assertTrue(result.ttft_slo["met"])
            decision = result.timeline[1]["chunk_decision"]
            self.assertLess(decision["cap"], 2048)
            self.assertEqual(decision["forecast"]["reason"], "feasible")
            self.assertGreater(decision["trials"][0]["itl_excess_ms"], 30)
            self.assertEqual(sum(x["query"] for r in result.timeline
                                 for x in r["lanes"] if x["id"] == "B"), 2049)

    def test_infeasible_and_speculation_rng(self):
        def sim(target):
            result = s.predict(
                M, device=B, plan=s.Plan(batch=2), integrated=True,
                requests=[s.Request("A", 8, 9), s.Request("B", 512, 3, arrival_ms=.0001)],
                prefill_chunk_size=512, max_num_batched_tokens=1024,
                target_tpot_ms=target, target_ttft_ms=.0001 if target else None,
                experiment=dict(pipeline=dict(microbatch_size=2, streaming=True),
                                speculation=dict(k=2, acceptance=.55, seed=8)))
            return result, [r["speculation"]["A"]["accepted"] for r in result.timeline
                            if "A" in r.get("speculation", {})]
        a, path = sim(.0001)
        self.assertEqual(path, sim(None)[1])
        row = a.timeline[1]["chunk_decision"]
        self.assertEqual(row["forecast"]["reason"], "decoder_deadline")
        self.assertGreater(row["forecast"]["ttft_excess_ms"], 0)
        self.assertEqual(min(x["itl_excess_ms"] for x in row["trials"]),
                         row["forecast"]["itl_excess_ms"])


class WorkloadGates(unittest.TestCase):
    def test_expert_equivalence(self):
        from dataclasses import replace
        t = replace(M, experts=8, top=2, expert_dim=256)
        routes = [[list(range(8)) for _ in range(16)] for _ in range(2)]
        variants = {k: dict(experiment=dict(experts=dict(routes=routes, overflow=k, replicas=[[0, 1]])))
                    for k in ("drop", "reroute")}
        log = []
        rows = s.search(t, 2, device=B, batches=[1], prompt=16, output=4, integrated=True,
                        certify=dict(plans=[dict(ep=2)], variants=variants, log=log,
                                     workload=dict(zero_drop=True, require_routes=True)))
        self.assertEqual(len(rows), 1)
        q = log[0]["cases"]["base"][0]["workload"]
        self.assertEqual((q["dropped"], q["missing_routes"], q["assignments"]), (40, 40, 64))
        self.assertFalse(q["same_volume"])
        self.assertIn("base/zero_drop", log[0]["reasons"])
        self.assertTrue(log[1]["cases"]["base"][0]["workload"]["changed_routing"])

    def test_peak_itl_and_average(self):
        from pathlib import Path
        q = s.Model.from_hf(Path(__file__).parents[1] / "examples/models/qwen3.8-27b")
        args = dict(requests=[s.Request("A", 16, 6), s.Request("B", 2048, 2, arrival_ms=.1)],
                    prefill_chunk_size=2048, max_num_batched_tokens=4096,
                    batches=[2], max_tpot_ms=30, device=B, integrated=True)
        self.assertTrue(s.search(q, 1, **args, certify=dict(plans=[{}])))
        log = []
        self.assertFalse(s.search(q, 1, **args, certify=dict(plans=[{}], log=log, max_itl_ms=30)))
        self.assertEqual(log[0]["reasons"], ["base/max_itl_ms"])

    def test_absence_is_not_a_zero_measurement(self):
        log = []
        s.search(M, 1, batches=[1], prompt=16, output=1, device=B, integrated=True,
                 certify=dict(plans=[{}], log=log, max_itl_ms=30, variants={"fast": {}, "full": {}},
                              workload=dict(required_checks=["integrated.kernels"], no_downgrade=True,
                                            downgraded_variants=["fast"])))
        row = log[0]["cases"]["base"][0]
        self.assertEqual((row["itl_ms"], row["itl_status"], row["tpot_samples"]), (None, "no_samples", 0))
        self.assertIn("base/no_downgrade", log[0]["reasons"])
        self.assertIn("base/unchecked:integrated.kernels", log[1]["reasons"])
