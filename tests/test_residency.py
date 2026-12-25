import heapq
import unittest
from dataclasses import replace

from ifsim import (CudaConfig, DEVICES, ExecutionProfile, Model, Plan, Request,
                   ServingConfig, Tile, analyze, predict, search, sensitivity)
from ifsim.graph_pool import GraphPool
from ifsim.planner import GIB, Memory
from ifsim.residency import capacity, schedule_grid
from ifsim.schedule import Incompatible

M = Model(256, 4, 4, 2, 64, 512, 1024, 8192)
GPU = DEVICES["b200"]
PROFILE = ExecutionProfile(4, 100, 100)
SM = CudaConfig(cta_schedule=True, sm_preemption="suspend", preempt_layer=0,
                preempt_sms=2, preempt_phase="prefill", preempt_duration_us=5)
POOL = CudaConfig(cuda_graph=True, graph_pool="private", pool_alignment=1024, graph_extra_bytes=512)


class ResidencyTests(unittest.TestCase):
    def test_allocation_units(self):
        g = capacity(PROFILE, 128, 65, 4097, SM)
        self.assertEqual(g["registers_per_cta"], 4*2304)
        self.assertEqual(g["shared_per_cta"], 4352)
        self.assertEqual(g["resident"], 7)
        self.assertEqual(g["limiting"], ["registers"])
        self.assertIsNone(capacity(PROFILE, 128, 256, 1, SM))

    def test_reference_slot_schedule(self):
        # Independently dispatch individual CTAs onto the earliest free slot.
        geometry = capacity(replace(PROFILE, ctas_per_sm=2), 64, 32, 1024, SM)
        for n in (1, 7, 8, 9, 17, 42, 315):
            for mode in ("drain", "suspend"):
                for take in (1, 2, 4):
                    cfg = replace(SM, sm_preemption=mode, preempt_sms=take, preempt_at_us=.25)
                    info = schedule_grid("gate_up", n, (n+7)//8, geometry, PROFILE, cfg, 1e12)
                    pause = 5+2*info["switch_each_us"]
                    ready = [1+pause*(i % 4 < take) for i in range(8)]
                    end = 1+pause if mode == "suspend" else 1
                    heapq.heapify(ready)
                    for _ in range(max(0, n-8)):
                        finish = heapq.heappop(ready)+1
                        heapq.heappush(ready, finish)
                        end = max(end, finish)
                    self.assertAlmostEqual(info["isolated_us"]+info["delay_us"], end)

    def test_tail_and_switch(self):
        geom = capacity(PROFILE, 64, 32, 1024, SM)
        cfg = replace(SM, preempt_at_us=1.1, switch_us=.2)
        x = schedule_grid("gate_up", 4*geom["resident"]+1, 2, geom, PROFILE, cfg, 1e12)
        self.assertEqual(x["tail_ctas"], 1)
        self.assertEqual(x["affected_ctas"], 1)
        self.assertEqual(x["checkpoint_bytes"], 9216)
        self.assertAlmostEqual(x["delay_us"], 5+2*(.2+.009216))
        y = schedule_grid("gate_up", 1, 1, geom, PROFILE, cfg, 1e12)
        self.assertEqual(y["preemptions"], 0)

    def test_no_double_wave_charge(self):
        p = ExecutionProfile(4, 100, 100, tiles=(Tile(16, 64, 32),))
        opts = dict(device=GPU, prompt=64, output=4, execution_profile=p, performance_model="hardware_aware")
        base = predict(M, **opts)
        r = predict(M, **opts, cuda=CudaConfig(cta_schedule=True))
        self.assertAlmostEqual(base.ttft_ms, r.ttft_ms)
        self.assertAlmostEqual(base.tpot_ms, r.tpot_ms)
        self.assertGreater(r.execution["sm_totals"]["cta_blocks"], 0)

    def test_stage_and_phase(self):
        r = predict(M, Plan(pp=2), cuda=SM, prompt=64, output=4, kernel_details=True)
        self.assertGreater(r.stages[0].checkpoint, 0)
        self.assertEqual(r.stages[1].checkpoint, 0)
        self.assertEqual(r.execution["sm_totals"]["sm_preemptions"], 1)
        self.assertEqual(r.decode_work["sm_delay_ms"], 0)
        x = next(x for x in r.chunk_report[0]["kernels"] if x["op"] == "gate_up")
        self.assertAlmostEqual(x["cta"]["isolated_us"]+x["cta"]["delay_us"], x["us"])

    def test_continuous_slo(self):
        cfg = replace(SM, preempt_phase="decode", preempt_duration_us=2000, kernel_trace=True)
        r = predict(M, requests=[Request("a", 5, 3)], cuda=cfg, target_tpot_ms=.5)
        self.assertFalse(r.tpot_slo["met"])
        self.assertEqual(r.metrics["sm"]["sm_preemptions"], 2)
        self.assertEqual(r.preemptions, 0)
        for row in r.timeline:
            self.assertAlmostEqual(row["ms"], sum(x["isolated_ms"] for x in row["stream_trace"]))

    def test_grouped_and_attention(self):
        moe = replace(M, experts=8, top=2, expert_dim=128, shared_dim=128)
        r = predict(moe, Plan(ep=2), requests=[Request("a", 8, 3), Request("b", 8, 3)],
                    cuda=replace(SM, preempt_op="expert_gate_up"), kernel_details=True,
                    attention_backend="split_kv")
        self.assertGreater(r.metrics["sm"]["sm_preemptions"], 0)
        self.assertTrue(any(x["op"] == "attention" and "cta" in x for x in r.timeline[0]["kernels"]))

    def test_graph_high_water(self):
        pool = GraphPool(POOL, 1)
        m = Memory(1, 2, 512, 3)
        a, pending = pool.preview("a", [m])
        self.assertEqual(pool.reserved, (0,))
        self.assertEqual(a[0].total, 1030)
        pool.commit(pending)
        for size, expected in [(513, 2048), (1, 2048)]:
            rows, pending = pool.preview("a", [replace(m, activation=size)])
            pool.commit(pending)
            self.assertEqual(rows[0].graph_pool, expected)
        eager, _ = pool.preview(None, [m])
        self.assertEqual(eager[0].activation, 512)
        self.assertEqual(eager[0].graph_pool, 2048)

    def test_pool_shapes(self):
        for policy, expected in [("shared", 263168), ("private", 268288)]:
            cuda = replace(POOL, graph_pool=policy)
            r = predict(M, prompt=64, output=5, cuda=cuda)
            self.assertEqual(r.peak.graph_pool, expected)
            self.assertEqual(r.peak.activation, 0)
            d = predict(M, Plan(dp=2), requests=[Request(str(i), 64, 5) for i in range(2)],
                        cuda=cuda, target_ttft_ms=10, target_tpot_ms=10)
            self.assertEqual(d.metrics["cuda"]["pool_bytes_by_replica"], [(expected,)]*2)
            self.assertEqual(d.metrics["cuda"]["captures"], 4)
            self.assertTrue(all(x["cuda"]["pool_growth_bytes"] == 0 for x in d.timeline[-4:]))

    def test_capacity_filter(self):
        shared = replace(POOL, graph_pool="shared")
        opts = dict(prompt=64, output=5, reserve=0)
        size = predict(M, cuda=shared, **opts).peak.total
        device = replace(GPU, gib=(size+1)/GIB)
        self.assertFalse(predict(M, cuda=POOL, device=device, **opts).fits)
        rows = search(M, 1, batches=[1], cuda=POOL, graph_pools=["private", "shared"], device=device, **opts)
        self.assertEqual([x.execution["cuda"]["graph_pool"] for x in rows], ["shared"])

    def test_pool_oom_continuous(self):
        opts = dict(requests=[Request("a", 64, 5)], reserve=0, cuda=POOL)
        peak = predict(M, **opts).peak_bytes
        device = replace(GPU, gib=(peak-1)/GIB)
        with self.assertRaises(Incompatible):
            predict(M, device=device, **opts)
        self.assertEqual(search(M, 1, batches=[1], device=device, **opts), [])

    def test_pool_migration(self):
        trace = [Request(str(i), 4, n) for i, n in enumerate([4, 1, 4, 1])]
        d = predict(M, Plan(dp=2, batch=2), requests=trace, cuda=POOL,
                    serving=ServingConfig(dp_migration="balance", copy_overlap=1))
        e = d.metrics["dp"]["events"][0]
        self.assertGreater(e["destination_stage"]["graph_pool"], 0)
        self.assertEqual(d.metrics["migration"]["count"], 1)

    def test_entry_points(self):
        self.assertIn("sm_totals", analyze(M, cuda=SM)["prediction"]["execution"])
        self.assertEqual(len(sensitivity(M, Plan(), "preempt_sms", [1, 2], cuda=SM)), 2)
        rows = search(M, 1, batches=[1], cuda=SM, sm_preemption_modes=["off", "suspend"])
        self.assertEqual(len(rows), 2)

    def test_validation(self):
        for bad in (dict(preempt_at_us=-1), dict(preempt_sms=0), dict(preempt_phase="none"),
                    dict(graph_pool="bad"), dict(preempt_layer=True), dict(sm_preemption="suspend"),
                    dict(pool_alignment=0), dict(graph_extra_bytes=-1), dict(register_unit=False)):
            with self.assertRaises(ValueError):
                CudaConfig(**bad)
        with self.assertRaises(Incompatible):
            predict(M, cuda=replace(SM, preempt_sms=1000))
