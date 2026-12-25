import unittest
from dataclasses import replace

from ifsim import (DEVICES, PROFILES, MoEConfig, Model, Plan, Quantization, Request, Topology,
                   analyze, expert_routes, gemm_candidates, predict, search, sensitivity)
from ifsim.moe import exchange, pipeline

M = Model(256, 2, 4, 2, 64, 512, 1024, 8192, experts=8, top=2, expert_dim=128, shared_dim=128)
GPU = DEVICES["b200"]
P = Plan(ep=4)
OPTS = dict(device=GPU, prompt=128, output=5, performance_model="hardware_aware", kernel_details=True)


class MoETests(unittest.TestCase):
    def test_route_conservation_and_chunk_invariance(self):
        for frac in (0, .13, .5, 1):
            for layout in ("striped", "contiguous"):
                for t in (1, 7, 24):
                    cfg = MoEConfig(frac, layout)
                    _, rows, flow = next(expert_routes(t, 12, 5, 3, cfg))
                    parts = list(expert_routes(t, 12, 5, 3, replace(cfg, chunks=4)))
                    self.assertEqual(sum(n for n, _, _ in parts), t)
                    for rank in range(3):
                        self.assertEqual(sum(flow[rank]), t*5)
                        self.assertEqual(sum(rows[rank]), sum(col[rank] for col in flow))
                        self.assertLessEqual(max(rows[rank]), 3*t)
                        for e in range(4):
                            self.assertEqual(rows[rank][e], sum(r[rank][e] for _, r, _ in parts))
                        for dst in range(3):
                            self.assertEqual(flow[rank][dst], sum(f[rank][dst] for _, _, f in parts))

    def test_endpoint_traffic(self):
        _, rows, flow = next(expert_routes(5, 8, 2, 4, MoEConfig(1)))
        self.assertEqual(rows[0], (20, 20))
        self.assertEqual(exchange(flow, P, None), (30, 0))
        net = Topology(2, 50, 25)
        self.assertEqual(exchange(flow, P, net), (10, 20))
        r = predict(M, P, moe=MoEConfig(1, startup_us=2), topology=net, **dict(OPTS, prompt=5))
        w = r.prefill_work
        self.assertEqual(w["moe_dispatch_bytes"], 30*520*2)
        self.assertEqual(w["moe_combine_bytes"], 30*512*2)
        self.assertEqual(w["moe_dispatch_inter_bytes"], 20*520*2)
        self.assertAlmostEqual(w["moe_dispatch_ms"], 2*(2e-3+520*1e3*(
            10/GPU.hardware().link+20/net.network_rate(P))))
        self.assertEqual(w["moe_max_imbalance"], 4)
        self.assertEqual(w["moe_peak_expert_rows"], 20)

    def test_grouped_gemm_geometry(self):
        profile = PROFILES["b200_sxm"]
        for r in gemm_candidates(64, 64, 128, GPU.hardware(), profile, group_rows=(1, 0, 63)):
            x, y, z = (r["tile"][axis] for axis in "mnk")
            rows = 1+(63+x-1)//x
            self.assertEqual(r["row_tiles"], rows)
            self.assertEqual(r["blocks"], rows*((128+y-1)//y))
            self.assertEqual(r["padded_flops"], 2*r["blocks"]*x*y*((64+z-1)//z)*z)
            self.assertEqual(r["l2_bytes"], 2*(64*64*((128+y-1)//y)+128*64*rows+64*128))
        with self.assertRaises(ValueError):
            gemm_candidates(2, 64, 64, GPU.hardware(), profile, group_rows=(1, 0))

    def test_weights_and_placement(self):
        a = predict(M, P, moe=MoEConfig(1), **OPTS)
        b = predict(M, P, moe=MoEConfig(1, "striped"), **OPTS)
        c = predict(M, P, **OPTS)
        self.assertEqual(a.peak.weights, b.peak.weights)
        self.assertEqual(a.peak.weights, c.peak.weights)
        self.assertEqual(a.stage_parameters, c.stage_parameters)
        self.assertEqual(a.prefill_work["moe_weight_bytes"], 2*b.prefill_work["moe_weight_bytes"])
        self.assertEqual(a.prefill_work["moe_group_weight_bytes"], b.prefill_work["moe_group_weight_bytes"])
        self.assertEqual(a.prefill_work["moe_logical_flops"], 6*256*128*128*2*4*2)
        self.assertEqual(b.prefill_work["moe_max_imbalance"], 2)
        self.assertIn("gate_up", a.prefill_ms)  # shared expert
        self.assertIn("expert_gate_up", a.prefill_ms)
        self.assertEqual(a.prefill_work["weighted_sum.flops"], 2*128*256*3)

    def test_serial_and_pipelined(self):
        self.assertEqual(pipeline([7], [100], [5], 1), ([7], [5]))
        d, r = pipeline([2]*3, [10, 2, 1], [3]*3, 1)
        self.assertAlmostEqual(sum(d+r), 10)
        self.assertEqual((d[0], r[-1]), (2, 3))
        cfg = MoEConfig(.25, "striped", chunks=4)
        serial = predict(M, P, moe=cfg, **OPTS)
        full = predict(M, P, moe=replace(cfg, overlap=1), **OPTS)
        half = predict(M, P, moe=replace(cfg, overlap=.5), **OPTS)
        self.assertAlmostEqual(serial.ttft_ms-full.ttft_ms, full.prefill_work["moe_hidden_ms"])
        self.assertAlmostEqual(2*half.ttft_ms, serial.ttft_ms+full.ttft_ms)
        self.assertEqual(serial.tpot_ms, full.tpot_ms)
        self.assertEqual(full.decode_work["moe_hidden_ms"], 0)
        self.assertGreater(full.prefill_work["moe_exposed_ms"], 0)
        self.assertEqual(full.prefill_work["moe_weight_bytes"], 4*full.prefill_work["moe_resident_weight_bytes"])
        self.assertAlmostEqual(full.ttft_ms, sum(full.prefill_ms.values()))

    def test_quantization_and_rank_detail(self):
        q = Quantization("int4", mode="separate", zero_point=True)
        opts = dict(OPTS, quant="fp8", quant_overrides={"expert_down": q})
        a = predict(M, P, moe=MoEConfig(.5, chunks=2), **opts)
        self.assertIn("expert_down.dequantize", a.prefill_ms)
        self.assertNotIn("down.dequantize", a.prefill_ms)
        self.assertGreater(a.stage_storage[0]["zeros"], 0)
        kernels = a.chunk_report[0]["kernels"]
        self.assertAlmostEqual(sum(k["us"]*k["count"]/1000 for k in kernels), a.prefill_work["local_ms"])
        for k in kernels:
            if k["op"] == "expert_gate_up":
                detail = k["moe"]
                self.assertEqual(detail["compute_us"], max(detail["rank_us"]))
                self.assertEqual(k["shape"][0], detail["rank_rows"][detail["critical_rank"]])
                self.assertEqual(sum(detail["rank_rows"]), 64*4*2)

    def test_chunked_and_replay(self):
        opts = dict(device=GPU, prefill_chunk_size=7, moe=MoEConfig(.25, chunks=2, overlap=1),
                    quant="nvfp4", kernel_details=True)
        a = predict(M, prompt=15, output=3, exact_decode=True, **opts)
        r = predict(M, requests=[Request("a", 15, 3)], **opts)
        self.assertAlmostEqual(a.ttft_ms, r.ttft_ms)
        self.assertAlmostEqual(a.tpot_ms, r.tpot_ms)
        self.assertEqual(a.prefill_work["moe_dispatch_bytes"], 0)
        self.assertEqual(a.prefill_work["moe_hidden_ms"], 0)
        self.assertEqual(a.prefill_work["moe_assignments"], 2*15*2)
        self.assertEqual(a.prefill_work["moe_workspace_bytes"],
                         max(x["moe"]["moe_workspace_bytes"] for x in a.chunk_report))

    def test_report_and_search(self):
        opts = dict(OPTS, moe=MoEConfig(.25, chunks=2, overlap=1))
        report = analyze(M, P, **opts)
        pre = report["prefill_scenario_ms"]
        self.assertAlmostEqual(pre["scheduled"]+pre["moe_hidden"], pre["serialized"])
        self.assertEqual(len(sensitivity(M, P, "moe_hot_fraction", [0, .25, 1], **opts)), 3)
        rows = search(M, 4, batches=[1], moe_chunk_counts=[1, 3],
                      moe_placements=["contiguous", "striped"], **opts)
        self.assertEqual({(r.execution["moe"]["chunks"], r.execution["moe"]["placement"])
                          for r in rows if r.plan == P}, {(n, x) for n in (1, 3) for x in ("contiguous", "striped")})

    def test_weight_rereads(self):
        opts = dict(OPTS, prompt=1024, moe=MoEConfig(1), performance_model="scenario")
        a = predict(M, P, scenario={"l2_reuse": 1}, **opts).prefill_work
        b = predict(M, P, scenario={"l2_reuse": 0}, **opts).prefill_work
        self.assertEqual(a["moe_operand_b_hbm_bytes"], a["moe_weight_bytes"])
        self.assertGreater(a["moe_operand_b_l2_bytes"], a["moe_weight_bytes"])
        self.assertEqual(b["moe_operand_b_hbm_bytes"], b["moe_operand_b_l2_bytes"])
        self.assertEqual(a["moe_max_expert_imbalance"], 4)

    def test_invalid(self):
        for kwargs in (dict(hot_fraction=1.1), dict(chunks=0), dict(placement="unknown"),
                       dict(overlap=float("nan")), dict(startup_us=-1)):
            with self.assertRaises(ValueError):
                MoEConfig(**kwargs)
        with self.assertRaises(ValueError):
            predict(M, P, routing="uniform", moe=MoEConfig())
        with self.assertRaises(ValueError):
            predict(replace(M, experts=0, top=0, shared_dim=0), moe=MoEConfig())
