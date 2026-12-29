"""Checks for the integrated phase compiler, service loops, and search."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)


def price(**opts):
    return s.predict(M, **dict(dict(prompt=16, output=4), **opts))


class Billing(unittest.TestCase):
    def test_phase_cost(self):
        opts = dict(exact_decode=True, prefill_chunk_size=8, cuda={"launch_us": 0.2})
        base = price(**opts)
        self.assertEqual(base, price(**opts, integrated=False))
        self.assertAlmostEqual(
            base.ttft_ms, price(**opts, integrated={"auto": False}).ttft_ms
        )
        r = price(**opts, integrated=dict(auto=False, kernel_us=1, trace=True))
        self.assertEqual(len(r.execution["integrated_trace"]), 5)
        self.assertAlmostEqual(
            r.ttft_ms - base.ttft_ms, r.prefill_work["integrated_kernels"] / 1000
        )
        self.assertAlmostEqual(
            r.tpot_ms - base.tpot_ms, r.decode_work["integrated_kernels"] / 1000
        )
        self.assertAlmostEqual(sum(r.decode_intervals), r.tpot_ms * 3)
        self.assertAlmostEqual(r.output_tps, 4000 / (r.ttft_ms + 3 * r.tpot_ms))
        self.assertAlmostEqual(sum(c["ms"] for c in r.chunk_report), r.ttft_ms)
        self.assertAlmostEqual(sum(r.prefill_ms.values()), r.ttft_ms)
        self.assertEqual(price(**opts), base)

    def test_search_and_scope(self):
        config = dict(auto=False, kernel_us=2)
        opts = dict(prompt=16, output=4, batches=[1], max_tpot_ms=0.01)
        self.assertTrue(s.search(M, 1, **opts))
        self.assertFalse(s.search(M, 1, integrated=config, **opts))
        self.assertFalse(s.search(M, 1, integrated=config, refinement={}, **opts))
        self.assertFalse(
            s.search(M, 1, integrated=config, capacity={"multiple": 2}, **opts)
        )
        self.assertGreater(
            s.analyze(M, integrated=config)["prediction"]["ttft_ms"], 0.01
        )
        with self.assertRaises(ValueError):
            price(integrated=dict(unknown=1))
        with self.assertRaises(ValueError):
            price(integrated=config, output=999999)
        self.assertIsNone(price().execution)

    def test_clock_replay(self):
        for plan in [s.Plan(), s.Plan(tp=2, pp=2)]:
            opts = dict(integrated=dict(kernel_us=0.5, auto=False), prompt=16, output=4)
            a = s.predict(M, plan, exact_decode=True, **opts)
            for experiment in [
                None,
                dict(pipeline=dict(microbatch_size=1, streaming=True)),
            ]:
                b = s.predict(
                    M,
                    plan,
                    requests=[s.Request("a", 16, 4)],
                    experiment=experiment,
                    **opts,
                )
                self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
                self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)
                self.assertGreater(b.timeline[0]["work"]["integrated_setup_ms"], 0)
        t = s.TrafficConfig(qps=1000, arrivals="regular", duration_ms=10, warmup_ms=0)
        self.assertGreater(
            price(traffic=t, **opts).requests[0]["ttft_ms"],
            price(traffic=t).requests[0]["ttft_ms"],
        )


class Fusion(unittest.TestCase):
    def test_gate_and_search(self):
        a = price()
        b = price(integrated=dict(auto=False, fusion=True, trace=True))
        self.assertEqual(
            b.prefill_work["integrated_fusion_saved_bytes"], 2 * 8 * 16 * 256
        )
        self.assertEqual(b.decode_work["integrated_fusion_saved_bytes"], 2 * 8 * 256)
        for k in ("ttft_ms", "tpot_ms"):
            self.assertLess(getattr(b, k), getattr(a, k))
        self.assertGreater(b.output_tps, a.output_tps)
        self.assertIn(
            ("gate_up", "silu_mul"),
            [k["origin"] for k in b.execution["integrated_trace"][0]["kernels"]],
        )
        opts = dict(
            prompt=16, output=4, batches=[1], max_tpot_ms=(a.tpot_ms + b.tpot_ms) / 2
        )
        self.assertFalse(s.search(M, 1, **opts))
        self.assertEqual(
            len(s.search(M, 1, integrated=dict(auto=False, fusion=True), **opts)), 1
        )
        limited = price(integrated=dict(auto=False, fusion=dict(registers=32)))
        self.assertAlmostEqual(limited.output_tps, a.output_tps)

    def test_no_duplicate_submission(self):
        cfg = dict(kernel_trace=True, launch_us=1)
        r = price(integrated=True, cuda=cfg)
        sub = r.execution["submissions"][0]
        self.assertAlmostEqual(sub["kernels"] / 1000, sub["overhead_ms"])
        self.assertAlmostEqual(
            r.ttft_ms,
            sub["overhead_ms"] + sum(x["isolated_ms"] for x in sub["program"]),
        )
        self.assertEqual(sub["kernels"], r.prefill_work["integrated_kernels"])

    def test_mixed_layers(self):
        q = s.Model.from_hf("examples/models/qwen3.8-27b")
        x = s.predict(
            q, prompt=8, output=2, integrated=dict(auto=False, fusion=True, trace=True)
        )
        for trace in x.execution["integrated_trace"]:
            self.assertEqual(
                sum(k.get("fusion") == "rotary" for k in trace["kernels"]),
                q.layers - q.gdn_layers,
            )
            self.assertEqual(
                sum(k.get("fusion") == "gate" for k in trace["kernels"]), q.layers
            )
        batch = s.Plan(batch=2)
        req = [s.Request("x", 8, 3), s.Request("y", 4, 2)]
        a = price(plan=batch, requests=req, integrated=dict(auto=False, fusion=True))
        self.assertTrue(any(x["work"]["integrated_fusions"] for x in a.timeline))


class Transactions(unittest.TestCase):
    def test_periodic(self):
        from ifsim.hardware.traffic import footprint

        for rows in (1, 3, 16, 1025):
            for pitch in (7, 32, 129):
                expected = sum(
                    ((3 + i * pitch) % 32 + 6 + 31) // 32 * 32 for i in range(rows)
                )
                self.assertEqual(footprint(rows, 6, 32, 3, pitch - 6), expected)
        self.assertEqual(footprint(2, 16, 32, 1, 0), 64)

    def test_reuse(self):
        def evaluate(**mem):
            return price(integrated=dict(auto=False, transactions=mem))

        base = evaluate()
        hit = evaluate(l2_bytes=2**20)
        steady = evaluate(l2_bytes=2**20, warm_weights=True)
        self.assertLess(hit.ttft_ms, base.ttft_ms)
        self.assertEqual(hit.ttft_ms, steady.ttft_ms)
        self.assertLess(steady.tpot_ms, hit.tpot_ms)
        self.assertGreater(evaluate(offset=1, row_padding=2).ttft_ms, base.ttft_ms)
        self.assertEqual(
            evaluate(l2_bytes=32, warm_weights=True).decode_work[
                "integrated_weight_hits"
            ],
            0,
        )
        self.assertAlmostEqual(base.output_tps, evaluate().output_tps)
        for w in (steady.prefill_work, steady.decode_work):
            self.assertAlmostEqual(
                w["integrated_hbm_bytes"],
                w["integrated_transaction_bytes"] - w["integrated_l2_hit_bytes"],
            )
        self.assertGreater(evaluate(l2_bytes=2**20, l2_gbs=1).tpot_ms, base.tpot_ms)

    def test_formats(self):
        for quant in ("fp8", "nvfp4", "int4", dict(weight="int8", mode="separate")):
            a = price(
                device=s.DEVICES["b200"],
                quant=quant,
                integrated=dict(transactions=dict(l2_bytes=128)),
            )
            self.assertGreater(a.prefill_work["integrated_hbm_bytes"], 0)
            self.assertGreater(a.tpot_ms, 0)


class Buffering(unittest.TestCase):
    def test_recurrence(self):
        from ifsim.hardware.inner_loop import pipeline_time

        for count in (1, 2, 17):
            for n in (1, 2, 3):
                for a, b in [(1, 2), (3, 1)]:
                    r = price(
                        theory={
                            "buffering": dict(
                                tiles=count,
                                buffers=n,
                                load_bytes=0,
                                latency_us=a,
                                flops=0,
                                issue_ops=1000 * b,
                                issue_gops=1,
                            )
                        }
                    )
                    self.assertAlmostEqual(
                        r.extensions["theory"]["buffering"]["ms"],
                        pipeline_time(count, n, a / 1000, b / 1000),
                    )

    def test_buffered_time_and_constraints(self):
        def run(n):
            return price(
                integrated=dict(
                    auto=False, buffering=dict(buffers=n, tile_k=32), trace=True
                )
            )

        a, b = run(1), run(2)
        self.assertGreater(a.ttft_ms, b.ttft_ms)
        self.assertGreater(a.tpot_ms, b.tpot_ms)
        self.assertGreater(b.tpot_ms, price().tpot_ms)
        self.assertAlmostEqual(
            a.tpot_ms - price().tpot_ms, a.decode_work["integrated_pipeline_delta_ms"]
        )
        self.assertFalse(
            s.search(M, 1, batches=[1], integrated=dict(buffering=dict(smem_bytes=1)))
        )
        with self.assertRaises(ValueError):
            price(integrated=dict(buffering=dict(buffers=0)))

    def test_profile(self):
        a = price(performance_model="hardware_aware", integrated=dict(trace=True))
        r = a.execution["integrated_trace"][0]
        self.assertEqual(
            r["summary"]["pipeline_steps"],
            sum(k.get("k_tiles", 0) for k in r["kernels"]),
        )
        self.assertGreater(r["summary"]["pipeline_steps"], 0)
        self.assertAlmostEqual(sum(k["ms"] for k in r["kernels"]), r["summary"]["ms"])


class Branches(unittest.TestCase):
    def test_projection_schedule(self):
        for name in ("qwen3.8-27b", "deepseek-v32"):
            m = s.Model.from_hf("examples/models/" + name)

            def run(n):
                return s.predict(
                    m,
                    prompt=32,
                    output=2,
                    integrated=dict(
                        auto=False, kernel_us=0.2, trace=True, events={"streams": n}
                    ),
                )

            a, b = run(1), run(4)
            self.assertLess(b.ttft_ms, a.ttft_ms)
            self.assertLess(b.tpot_ms, a.tpot_ms)
            self.assertAlmostEqual(
                a.ttft_ms - b.ttft_ms, b.prefill_work["integrated_parallel_saved_ms"]
            )
            path = b.execution["integrated_trace"][0]["kernels"]
            group = [
                x
                for x in path
                if x.get("fork") == next(y["fork"] for y in path if "fork" in y)
            ]
            self.assertAlmostEqual(sum(x["ms"] for x in group), group[0]["fork_ms"])
            self.assertAlmostEqual(
                max(x["fork_end_ms"] for x in group), group[0]["fork_ms"]
            )
            if m.latent:
                ops = {x["name"]: x for x in group}
                for op in ("q_up", "index_query"):
                    self.assertGreaterEqual(
                        ops[op]["fork_start_ms"], ops["q_down"]["fork_end_ms"]
                    )

    def test_reservation(self):
        a = price()
        cfg = dict(auto=False, events=dict(hbm_reserved=0.5))
        b = price(integrated=cfg)
        self.assertGreater(b.tpot_ms, a.tpot_ms * 1.9)
        self.assertAlmostEqual(
            b.tpot_ms - a.tpot_ms, b.decode_work["integrated_reservation_ms"]
        )
        with self.assertRaises(ValueError):
            price(integrated=dict(events=dict(hbm_reserved=1)))


class Network(unittest.TestCase):
    def test_ring(self):
        self.assertEqual(
            price(integrated=True).prefill_work["integrated_network_ms"], 0
        )
        p = s.Plan(tp=2)
        a = price(
            plan=p,
            integrated=dict(
                auto=False, network=dict(algorithm="ring", startup_us=1), trace=True
            ),
        )
        k = next(
            x
            for x in a.execution["integrated_trace"][0]["kernels"]
            if x["name"] == "embedding_reduce"
        )
        self.assertAlmostEqual(
            k["ms"], 2 / 1000 + 4096 / (s.DEVICES["h100"].link * 1e6)
        )
        self.assertEqual(k["wire_bytes"], 8192)
        self.assertGreater(a.tpot_ms, price(plan=p).tpot_ms)

    def test_ports(self):
        opts = dict(plan=s.Plan(tp=2, pp=2), topology=s.Topology(2, 10, 100))

        def pp(res):
            r = price(
                **opts, integrated=dict(network=dict(nic_reserved=res), trace=True)
            )
            return next(
                x
                for x in r.execution["integrated_trace"][0]["kernels"]
                if x["name"] == "pipeline"
            )

        k = pp(0)
        self.assertEqual(k["flows"], 2)
        self.assertAlmostEqual(k["ms"], k["wire_bytes"] / 1e7)
        self.assertAlmostEqual(pp(0.5)["ms"], 2 * k["ms"])
        with self.assertRaises(ValueError):
            pp(1)

    def test_ring_and_ep(self):
        r = price(
            plan=s.Plan(cp=2),
            ring_overlap=1,
            integrated=dict(network=dict(startup_us=12)),
        )
        w = r.prefill_work
        self.assertAlmostEqual(
            w["ring_raw_ms"], w["ring_hidden_ms"] + w["ring_exposed_ms"]
        )
        self.assertGreater(w["ring_exposed_ms"], 0.02)
        from dataclasses import replace

        m = replace(M, experts=4, top=2, expert_dim=128)
        opt = dict(plan=s.Plan(ep=2), prompt=16, output=4, moe={"chunks": 2})
        a = s.predict(m, **opt, integrated=True)
        b = s.predict(m, **opt, integrated=dict(network=dict(startup_us=2)))
        self.assertAlmostEqual(b.ttft_ms - a.ttft_ms, 0.016)
        self.assertEqual(
            a.prefill_work["integrated_wire_bytes"], a.prefill_work["moe_wire_bytes"]
        )

    def test_auto_choice(self):
        def total(alg):
            return price(
                plan=s.Plan(tp=4),
                topology=s.Topology(2, 40, 80),
                integrated=dict(network=dict(algorithm=alg, startup_us=10)),
            ).ttft_ms

        self.assertAlmostEqual(
            total("auto"), min(total(a) for a in ("ring", "tree", "hierarchical"))
        )


class Arena(unittest.TestCase):
    def test_holes(self):
        blocks = [
            dict(bytes=100, start=0, end=1),
            dict(bytes=200, start=0, end=4),
            dict(bytes=150, start=2, end=3),
        ]
        base = int(price().peak.total)
        config = dict(
            auto=False,
            arena=dict(page=1, allocations=blocks, capacity_bytes=base + 400),
        )
        r = price(integrated=config)
        self.assertFalse(r.fits)
        self.assertEqual(r.peak.total, base + 450)
        self.assertEqual(r.execution["integrated_memory"][0]["holes_bytes"], 100)
        self.assertFalse(
            s.search(M, 1, batches=[1], prompt=16, output=4, integrated=config)
        )
        config["arena"]["capacity_bytes"] += 50
        self.assertTrue(price(integrated=config).fits)

    def test_pool_and_dynamic(self):
        cfg = dict(cuda_graph=True, graph_pool="private")
        req = [s.Request("a", 16, 4)]
        a = price(cuda=cfg, requests=req)
        b = price(
            cuda=cfg, requests=req, integrated=dict(auto=False, arena=dict(page=1))
        )
        self.assertEqual(a.peak_bytes, b.peak_bytes)
        self.assertEqual(
            b.timeline[0]["integrated_memory"][0]["logical_bytes"],
            a.timeline[0]["peak_bytes"],
        )
        self.assertEqual(
            price(cuda=cfg).peak.total,
            price(cuda=cfg, integrated=dict(auto=False, arena=dict(page=1))).peak.total,
        )
        with self.assertRaisesRegex(ValueError, "insufficient"):
            price(requests=req, integrated=dict(arena=dict(capacity_bytes=2048)))

    def test_alias_and_delay(self):
        opts = dict(storage="s", bytes=1024, start=0, end=1)
        alloc = [opts, dict(opts, delay_ms=2), dict(bytes=512, start=2, end=3, stage=1)]
        r = price(plan=s.Plan(pp=2), integrated=dict(arena=dict(allocations=alloc)))
        self.assertEqual(
            [x["extra_extent_bytes"] for x in r.execution["integrated_memory"]],
            [1024, 1536],
        )
        with self.assertRaises(ValueError):
            price(
                integrated=dict(arena=dict(allocations=[opts, dict(opts, bytes=512)]))
            )


class Client(unittest.TestCase):
    def test_simultaneous(self):
        cfg = dict(auto=False, host=dict(tokenize_us=125, sample_us=1000))
        base = price(plan=s.Plan(batch=2))
        r = price(plan=s.Plan(batch=2), integrated=cfg, token_slo=dict(max_itl_ms=0.5))
        self.assertAlmostEqual(r.ttft_ms, base.ttft_ms + 6)
        self.assertAlmostEqual(r.tpot_ms, 2)
        self.assertAlmostEqual(sum(r.decode_ms.values()), r.tpot_ms)
        self.assertAlmostEqual(r.output_tps, 8000 / (r.ttft_ms + 3 * r.tpot_ms))
        self.assertFalse(r.extensions["tokens"]["met"])
        self.assertAlmostEqual(
            price(output=1, integrated=cfg).ttft_ms, price(output=1).ttft_ms + 3
        )
        self.assertIsNone(price(output=1, integrated=cfg).tpot_ms)
        with self.assertRaises(ValueError):
            price(integrated=dict(host=dict(bytes_per_token=4)))

    def test_arrival(self):
        r = price(
            requests=[s.Request("a", 16, 3), s.Request("b", 2, 2, 1)],
            integrated=dict(host=dict(tokenize_us=1000, workers=2, sample_us=1000)),
            target_ttft_ms=10,
            target_tpot_ms=0.5,
        )
        rows = {x["id"]: x for x in r.requests}
        self.assertEqual(r.timeline[0]["start_ms"], 3)
        self.assertGreater(rows["a"]["ttft_ms"], 16)
        self.assertFalse(r.tpot_slo["met"])
        self.assertFalse(r.ttft_slo["met"])
        self.assertFalse(r.joint_slo["met"])
        self.assertAlmostEqual(r.output_tps, 5000 / rows["a"]["completion_ms"])

    def test_capacity_credit(self):
        cfg = dict(
            auto=False, host=dict(schedule_us=1000, sample_us=2000, outbound_ms=0.5)
        )
        r = price(
            requests=[s.Request(str(i), 16, 3) for i in range(3)],
            closed_loop=True,
            integrated=cfg,
        )
        for a, b in zip(r.requests, r.requests[1:]):
            self.assertEqual(a["completion_ms"], b["arrival_ms"])
        self.assertAlmostEqual(r.elapsed_ms, 3 * (7.5 + price(output=3).ttft_ms))
        self.assertFalse(
            s.search(
                M,
                1,
                integrated=cfg,
                prompt=16,
                output=3,
                batches=[1],
                capacity={"multiple": 2},
                max_ttft_ms=2,
            )
        )
        self.assertFalse(
            s.search(
                M, 1, integrated=cfg, prompt=16, output=3, batches=[1], max_tpot_ms=1
            )
        )

    def test_pipeline(self):
        r = price(
            plan=s.Plan(batch=2),
            experiment={"pipeline": {"batches": [1, 1]}},
            integrated=dict(host=dict(bytes_per_token=125, mbps=1)),
        )
        self.assertAlmostEqual(r.tpot_ms, 2)
        self.assertGreater(r.ttft_ms, 34)


class Fleet(unittest.TestCase):
    cfg = dict(
        qps=5000,
        duration_ms=2,
        warmup_ms=0,
        arrivals="regular",
        max_replicas=2,
        scale_interval_ms=0.1,
        idle_ms=0.1,
        startup_ms=0.2,
        min_samples=1,
        trace=True,
    )

    def test_scale_and_spec(self):
        opts = dict(
            plan=s.Plan(pp=2), traffic=self.cfg, integrated=dict(kernel_us=10), output=5
        )
        r = price(**opts)
        a = r.metrics["runs"][0]
        self.assertGreater(a["starts"], 0)
        self.assertGreater(a["stops"], 0)
        self.assertAlmostEqual(
            a["loaded_bytes"], r.metrics["weights_bytes"] * a["starts"]
        )
        self.assertLessEqual(
            a["loading_card_ms"] + a["busy_card_ms"], a["card_ms"] + 1e-8
        )
        self.assertEqual(len(r.requests), 10)
        self.assertEqual(sum(a["counts"].values()), 10)
        self.assertIn("backlog_growth", a["violations"])
        exp = dict(speculation=dict(k=2, acceptance=1))
        x = price(**opts, experiment=exp)
        self.assertLess(x.metrics["runs"][0]["rounds"], a["rounds"])
        self.assertGreater(x.metrics["good_qps"], r.metrics["good_qps"])
        self.assertTrue(any(t.get("speculation") for t in x.timeline))
        self.assertEqual(x, price(**opts, experiment=exp))

    def test_timeout_and_limits(self):
        t = dict(self.cfg, min_replicas=0, timeout_ms=0.01, startup_ms=100)
        x = price(traffic=t, integrated=True)
        self.assertEqual(x.metrics["counts"], dict(timeout=10))
        t = dict(self.cfg, tenants=[dict(name="a", rate_qps=1)])
        self.assertEqual(
            price(traffic=t, integrated=True).metrics["counts"]["limited"], 9
        )
        x = price(
            traffic=self.cfg,
            integrated=dict(kernel_us=10, elastic=dict(timeout_ms=0.001)),
        )
        self.assertEqual(x.metrics["counts"], dict(cancelled=10))
        self.assertTrue(all(len(r["token_ms"]) == 1 for r in x.requests))
        self.assertFalse(x.metrics["sustainable"])

    def test_slo_inventory(self):
        opts = dict(
            prompt=16,
            output=3,
            batches=[1],
            traffic=dict(
                self.cfg, qps=100, duration_ms=100, max_replicas=1, seeds=(3, 5)
            ),
            max_ttft_ms=0.5,
        )
        self.assertFalse(
            s.search(M, 1, integrated=dict(host=dict(schedule_us=1000)), **opts)
        )
        exp = dict(
            speculation=dict(draft=M, draft_pool=dict(workers=1), k=2, acceptance=1)
        )
        self.assertFalse(s.search(M, 1, integrated=True, experiment=exp, **opts))
        r = s.search(M, 2, integrated=True, experiment=exp, **opts)[0]
        self.assertEqual(r.cards, 2)
        self.assertEqual([a["speculation"]["seed"] for a in r.metrics["runs"]], [3, 5])
        self.assertEqual(len(r.requests), 20)

    def test_open_multirank(self):
        from dataclasses import replace

        m = replace(M, experts=4, top=2, expert_dim=128)
        r = s.predict(
            m,
            s.Plan(dp=2, ep=2),
            traffic=self.cfg,
            moe=dict(chunks=1),
            prompt=16,
            output=3,
            integrated=True,
        )
        self.assertEqual(r.cards, 8)
        self.assertEqual(r.metrics["counts"], dict(completed=10))
        self.assertGreater(r.metrics["runs"][0]["ep"]["assignments"], 0)


class Prefix(unittest.TestCase):
    cfg = dict(
        qps=1000,
        duration_ms=8,
        warmup_ms=0,
        arrivals="regular",
        min_samples=1,
        trace=True,
    )
    pool = dict(tokens=96, pages=12)

    def play(self, **opts):
        return price(
            **dict(
                dict(
                    traffic=self.cfg,
                    plan=s.Plan(pp=2),
                    prompt=128,
                    output=5,
                    block=8,
                    experiment=dict(speculation=dict(k=2, acceptance=0.9)),
                    integrated=dict(prefix=self.pool, trace=True),
                ),
                **opts,
            )
        )

    def test_copy_and_visibility(self):
        r = self.play()
        a = self.play(integrated=True)
        self.assertAlmostEqual(r.metrics["hit_rate"], 7 / 8)
        self.assertLess(r.metrics["ttft_ms"]["mean"], a.metrics["ttft_ms"]["mean"])
        rows = [t for t in r.timeline if t["kind"] == "round"]
        self.assertEqual(rows[0]["work"]["prefix_fill_bytes"], 2 * 24576)
        self.assertEqual(
            sum(t["work"].get("prefix_read_bytes", 0) for t in rows), 7 * 2 * 24576
        )
        self.assertGreater(r.metrics["peak_bytes"], a.metrics["peak_bytes"])
        for row in rows:
            self.assertAlmostEqual(
                sum(t["ms"] for t in row["integrated_trace"]["kernels"]),
                row["pipeline"]["service_ms"],
            )
        with self.assertRaisesRegex(ValueError, "no private"):
            self.play(max_cache_pages=12)

    def test_concurrent_and_eviction(self):
        x = self.play(
            plan=s.Plan(batch=2),
            traffic=dict(self.cfg, qps=10000, duration_ms=0.4),
            integrated=dict(kernel_us=20, prefix=self.pool),
        )
        self.assertEqual([r["cached_tokens"] for r in x.requests], [0, 0, 96, 96])
        r = self.play(
            integrated=dict(prefix=dict(self.pool, common_tokens=32, variants=2))
        )
        self.assertEqual([a["cached_tokens"] for a in r.requests], [0] + [32] * 7)
        self.assertEqual(r.metrics["runs"][0]["prefix"]["evictions"], 56)
        partial = self.play(integrated=dict(prefix=dict(self.pool, pages=4)))
        self.assertAlmostEqual(partial.metrics["hit_rate"], 7 / 24)

    def test_reset_and_tenants(self):
        cfg = dict(
            self.cfg, tenants=[dict(name=k, prefix_group="test") for k in ("a", "b")]
        )
        a = self.play(traffic=cfg)
        b = self.play(
            traffic=cfg, integrated=dict(prefix=dict(self.pool, sharing=True))
        )
        self.assertGreater(b.metrics["hit_rate"], a.metrics["hit_rate"])
        self.assertEqual(a.requests[1]["cached_tokens"], 0)
        c = self.play(
            traffic=dict(
                self.cfg,
                min_replicas=0,
                startup_ms=0,
                idle_ms=0.1,
                scale_interval_ms=0.1,
            )
        )
        self.assertEqual(c.metrics["hit_rate"], 0)
        self.assertEqual(c.metrics["runs"][0]["prefix"]["invalidated"], 96)


class Certificate(unittest.TestCase):
    def test_enumeration(self):
        log = []
        cases = dict(busy=dict(integrated=dict(events=dict(hbm_reserved=0.25))))
        cfg = dict(
            plans=[{}, dict(tp=2)],
            variants=dict(base={}, slow=dict(integrated=dict(kernel_us=1))),
            cases=cases,
            log=log,
        )
        r = s.search(
            M, 1, batches=[1, 2], prompt=16, output=4, certify=cfg, max_ttft_ms=0.01
        )
        self.assertEqual(len(log), 8)
        self.assertEqual(len(r), 2)
        self.assertEqual(sum("base/inventory" in x["reasons"] for x in log), 4)
        self.assertEqual(sum("busy/max_ttft_ms" in x["reasons"] for x in log), 2)
        expected = [
            price(
                plan=s.Plan(batch=i),
                exact_decode=True,
                integrated=cases["busy"]["integrated"],
            )
            for i in (1, 2)
        ]
        self.assertEqual(r[0].plan, max(expected, key=lambda x: x.output_tps).plan)
        for row in r:
            info = row.extensions["certificate"]
            self.assertTrue(info["exhaustive"])
            self.assertEqual(info["evaluations"], 16)
            self.assertAlmostEqual(
                info["worst"]["output_tps"], expected[row.plan.batch - 1].output_tps
            )
            self.assertEqual(len(row.decode_intervals), 3)

    def test_robust_and_pareto(self):
        cfg = dict(
            plans=[{}],
            variants={"slow": {"integrated": {"kernel_us": 2}}, "fast": {}},
            pareto=True,
        )
        r = s.search(M, 1, certify=cfg, batches=[1], prompt=16, output=2)
        self.assertEqual([x.extensions["certificate"]["variant"] for x in r], ["fast"])
        cfg.update(cases={"out": dict(integrated={"host": dict(outbound_ms=1)})})
        self.assertEqual(
            s.search(M, 1, certify=cfg, prompt=16, output=2, max_ttft_ms=0.5), []
        )
        with self.assertRaises(ValueError):
            s.search(M, 1, certify=dict(variants={"bad": {"output": 1}}))

    def test_credit_and_traffic(self):
        cfg = dict(plans=[{}], multiple=2, hourly=3)
        r = s.search(
            M,
            1,
            certify=cfg,
            prompt=16,
            output=2,
            batches=[1, 2],
            objective="concurrency",
        )[0]
        self.assertEqual(len(r.requests), 4)
        self.assertAlmostEqual(
            r.metrics["certificate"]["worst"]["cost_per_good"],
            r.elapsed_ms * 3 / 3600000 / 4,
        )
        traffic = dict(
            qps=1000, duration_ms=4, warmup_ms=0, arrivals="regular", min_samples=1
        )
        r = s.search(
            M,
            1,
            certify={"plans": [{}]},
            traffic=traffic,
            qps_values=[1000, 2000],
            prompt=16,
            output=2,
            holdout_seeds=[7],
            objective="sustainable_qps",
        )[0]
        a = r.metrics["certificate"]
        self.assertEqual(a["worst"]["qps"], 2000)
        self.assertEqual([x["holdout"] for x in a["cases"]["base"]], [False, True])


class Reuse(unittest.TestCase):
    def test_compiled_equivalence(self):
        for arch in ("qwen3-8b", "qwen3.8-27b", "deepseek-v32"):
            model = s.Model.from_hf("examples/models/" + arch)
            settings = dict(prompt=64, output=2, device=s.DEVICES["b200"], quant="fp8")
            a, b = [
                s.predict(model, integrated=dict(trace=t), **settings)
                for t in (False, True)
            ]
            for left, right in (
                (a.prefill_work, b.prefill_work),
                (a.decode_work, b.decode_work),
            ):
                for key in (
                    "integrated_ms",
                    "integrated_hbm_bytes",
                    "integrated_fusions",
                    "integrated_original_kernels",
                    "integrated_kernels",
                    "integrated_forks",
                ):
                    self.assertAlmostEqual(left[key], right[key], places=8)
            self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
            self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)

    def test_batch_isolation(self):
        opt = dict(
            requests=[s.Request(str(i), 16, 4) for i in range(6)],
            plan=s.Plan(batch=2),
            closed_loop=True,
        )
        a, b = [price(**opt, integrated=dict(trace=t)) for t in (False, True)]
        self.assertAlmostEqual(a.elapsed_ms, b.elapsed_ms)
        self.assertEqual(len(a.requests), 6)
        for x, y in zip(a.requests, b.requests):
            self.assertEqual(x["id"], y["id"])
            self.assertAlmostEqual(x["completion_ms"], y["completion_ms"])
        self.assertIsNot(a.timeline[0]["work"], a.timeline[4]["work"])
        self.assertNotEqual(
            a.timeline[0]["lanes"][0]["id"], a.timeline[4]["lanes"][0]["id"]
        )


class Paired(unittest.TestCase):
    def test_seed_bootstrap(self):
        from ifsim.validation.paired import resample

        rows = [dict(seed=i, good_qps=2 * i) for i in range(3)]
        a = resample(rows, draws=500)
        self.assertEqual(a, resample(rows[::-1], draws=500))
        self.assertEqual(a["metrics"]["good_qps"]["mean"], 2)
        self.assertLess(a["metrics"]["good_qps"]["low"], 2)
        self.assertEqual(resample(rows[:1])["status"], "insufficient_seeds")
        with self.assertRaises(ValueError):
            resample(rows + rows)

    def test_same_trace(self):
        traffic = dict(
            qps=1000,
            duration_ms=4,
            warmup_ms=0,
            arrivals="regular",
            min_samples=1,
            seeds=[1, 2, 3],
        )
        log = []
        cfg = dict(
            log=log,
            variants={
                "ref": {},
                "late": dict(integrated=dict(host=dict(outbound_ms=0.1))),
            },
            uncertainty=dict(draws=50, upper=dict(ttft_ms=0.05)),
        )
        results = s.search(
            M,
            1,
            traffic=traffic,
            holdout_seeds=[4, 5],
            prompt=16,
            output=3,
            certify=cfg,
            experiment=dict(speculation=dict(k=2, acceptance=0.7)),
        )
        self.assertEqual(len(results), 1)
        data = log[1]["uncertainty"]["cases"]["base"]
        self.assertEqual(data["holdout"]["estimate"]["n"], 2)
        self.assertEqual(data["train"]["delta"]["n"], 3)
        self.assertAlmostEqual(data["train"]["delta"]["metrics"]["ttft_ms"]["low"], 0.1)
        self.assertIn("base/upper_ttft_ms", log[1]["reasons"])
        self.assertEqual(results[0].metrics["certificate"]["accepted"], 1)

    def test_insufficient(self):
        traffic = dict(
            qps=1000, duration_ms=4, warmup_ms=0, arrivals="regular", min_samples=1
        )
        self.assertFalse(
            s.search(
                M,
                1,
                traffic=traffic,
                prompt=16,
                output=2,
                certify=dict(uncertainty=dict(lower=dict(good_qps=1))),
            )
        )


class Auxiliary(unittest.TestCase):
    config = dict(
        vision=dict(
            height=32, width=32, patch=8, merge=2, images=2, hidden=32, layers=2
        ),
        draft=dict(model=M, stage=1),
        adapters=[dict(id="q", rank=2)],
    )

    def test_vision(self):
        cfg = dict(
            integrated=dict(trace=True, kernel_us=1),
            plan=s.Plan(pp=2),
            experiment=dict(multimodal=self.config),
            exact_decode=True,
        )
        r = price(**cfg)
        info = r.extensions["multimodal"]
        self.assertEqual(info["vision"]["kernels"], 12)
        self.assertEqual(info["adapters"]["q"]["prefill"]["kernels"], 4)
        self.assertAlmostEqual(
            info["vision_ms"], sum(x["ms"] for x in info["vision"]["trace"])
        )
        self.assertGreater(info["vision_ms"], 0.012)
        self.assertEqual(info["inserted_tokens"], 8)
        self.assertAlmostEqual(r.tpot_ms * 3, sum(r.decode_intervals))
        self.assertAlmostEqual(r.output_tps, 4000 / (r.ttft_ms + 3 * r.tpot_ms))
        for m, b in zip(r.stages, r.execution["integrated_memory"]):
            self.assertAlmostEqual(m.total, b["peak_bytes"])
        self.assertGreater(price(**cfg, performance_model="hardware_aware").ttft_ms, 0)

    def test_capacity_refreshed(self):
        base = price(integrated=dict(arena=dict(page=1024)))
        cap = int(base.peak.total) + 1024
        cfg = dict(integrated=dict(arena=dict(page=1024, capacity_bytes=cap)))
        self.assertTrue(price(**cfg).fits)
        r = price(
            **cfg, experiment={"multimodal": {"adapters": [dict(id="x", rank=64)]}}
        )
        self.assertFalse(r.fits)
        self.assertGreater(r.execution["integrated_memory"][0]["peak_bytes"], cap)
        self.assertEqual(r.peak.total % 1024, 0)


class ProposalPricing(unittest.TestCase):
    spec = dict(k=2, heads=2, tree=[2, 1], acceptance=0.25)

    def test_history(self):
        r = price(
            integrated=True,
            exact_decode=True,
            output=6,
            experiment={"speculation": self.spec},
        )
        trace = r.extensions["speculation"]["verify"]
        self.assertEqual([v["history"] for v in trace], list(range(16, 21)))
        for v in trace:
            n = v["nodes"] + 1
            ref = price(
                integrated=True,
                prompt=v["history"] + n,
                cached_tokens=v["history"],
                output=1,
                logits_to_keep=n,
            )
            self.assertAlmostEqual(v["verify_ms"], ref.ttft_ms)
        self.assertAlmostEqual(sum(r.decode_intervals), r.tpot_ms * 5)

    def test_grouped_head_and_inventory(self):
        r = price(
            integrated=dict(kernel_us=2),
            plan=s.Plan(batch=2, pp=2),
            requests=[s.Request(k, 16, 6) for k in ("a", "b")],
            experiment=dict(speculation=self.spec),
        )
        q = r.timeline[0]["draft"]["passes"][0]["projections"][0]
        self.assertEqual(q["rows"], (4, 2))
        self.assertEqual(
            q["hbm_bytes"], 2 * (2 * M.hidden * M.vocab + 6 * (M.hidden + M.vocab))
        )
        self.assertGreater(q["ms"], 0.002)
        cfg = dict(
            pipeline=dict(batches=[1, 1]),
            speculation=dict(
                k=2,
                heads=2,
                tree=[2, 1],
                request_paths=[dict(acceptance=0.7), dict(acceptance=0.8)],
            ),
        )
        x = price(plan=s.Plan(pp=2, batch=2), output=6, integrated=True, experiment=cfg)
        self.assertEqual(
            x.extensions["speculation"]["stage_proposal_weights"],
            [0, 2 * 2 * M.hidden * M.vocab],
        )
        self.assertAlmostEqual(sum(x.decode_intervals), x.tpot_ms * 5)

    def test_auxiliary_envelope(self):
        opts = dict(
            plan=s.Plan(pp=2),
            integrated=True,
            exact_decode=True,
            performance_model="hardware_aware",
        )
        a = price(**opts)
        b = price(
            **opts, experiment=dict(speculation=dict(draft=M, k=2, acceptance=0.6))
        )
        for x, y in zip(a.stages, b.stages):
            self.assertEqual(y.weights, 2 * x.weights)
            self.assertGreaterEqual(y.cache, 2 * x.cache)
        self.assertAlmostEqual(sum(b.decode_intervals), b.tpot_ms * 3)


class PoolLinks(unittest.TestCase):
    def test_node_budget(self):
        def run(fraction, per_node):
            top = s.Topology(per_node, 0.5, 2)
            pd = dict(
                prefill_topology=top,
                bandwidth_gbs=10,
                trace=True,
                request_count=2,
                prefill_instances=2,
                decode_instances=2,
            )
            return price(
                prompt=64,
                pd=pd,
                topology=top,
                integrated=dict(network=dict(nic_reserved=fraction)),
            )

        a, b, c = run(0, 2), run(0.5, 2), run(0, 1)
        self.assertAlmostEqual(
            a.metrics["network_ms"], a.metrics["payload_bytes"] / 0.5e6
        )
        self.assertAlmostEqual(a.metrics["network_ms"], 2 * c.metrics["network_ms"])
        self.assertAlmostEqual(b.metrics["network_ms"], 2 * a.metrics["network_ms"])
        self.assertGreater(b.tpot_ms, a.tpot_ms)
        self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
        self.assertLess(b.output_tps, a.output_tps)

    def test_competition(self):
        top = s.Topology(1, 1, 1)
        cfg = dict(
            prefill_topology=top,
            prefill_plan=s.Plan(tp=2),
            bandwidth_gbs=100,
            trace=True,
            request_count=2,
            layerwise=True,
            dma_share=0.5,
        )
        x = price(plan=s.Plan(tp=2), prompt=256, pd=cfg, topology=top, integrated=True)
        self.assertGreater(x.metrics["port_stall_ms"], 0)
        samples = [v for t in x.timeline for v in t.get("hbm", []) if "port_gbs" in v]
        self.assertTrue(samples)
        for v in samples:
            self.assertLessEqual(v["compute_gbs"] + v["dma_gbs"], v["port_gbs"] + 1e-8)
        moved = sum(
            (t["end_ms"] - t["start_ms"]) * sum(t["rates_gbs"]) * 1e6
            for t in x.timeline
            if t["kind"] == "network"
        )
        self.assertAlmostEqual(moved, x.metrics["payload_bytes"])


class ClientPools(unittest.TestCase):
    host = dict(host=dict(inbound_ms=0.3, outbound_ms=1, detokenize_us=1000))

    def test_credit(self):
        r = price(
            output=3,
            pd=dict(request_count=2, concurrency=1),
            integrated=self.host,
            target_tpot_ms=0.9,
        )
        a, b = r.requests
        self.assertAlmostEqual(a["ttft_ms"], a["device_first_ms"] + 2)
        self.assertAlmostEqual(a["end_ms"], b["arrival_ms"])
        self.assertAlmostEqual(r.tpot_ms, 1)
        self.assertAlmostEqual(r.output_tps, 6000 / b["end_ms"])
        self.assertFalse(r.joint_slo["met"])
        x = price(output=3, pd=dict(request_count=2), integrated=self.host)
        a, b = x.requests
        self.assertLess(b["device_first_ms"], a["end_ms"])
        self.assertEqual(len(set(a["token_ms"] + b["token_ms"])), 6)
        self.assertFalse(
            s.search(
                M,
                2,
                prompt=16,
                output=3,
                batches=[1],
                pd={},
                max_tpot_ms=0.9,
                integrated=self.host,
            )
        )

    def test_dependent(self):
        from test_agent import fork, C

        x = price(
            plan=s.Plan(batch=2), requests=fork(), prefix_cache=C, integrated=self.host
        )
        r = {j["id"]: j for j in x.requests}
        self.assertAlmostEqual(r["a"]["arrival_ms"], r["p"]["end_ms"])
        self.assertAlmostEqual(
            r["j"]["arrival_ms"], max(r["a"]["end_ms"] + 5, r["b"]["end_ms"] + 2) + 3
        )
        self.assertAlmostEqual(x.elapsed_ms, r["j"]["token_ms"][-1])

    def test_window(self):
        from test_open_pd import opts

        x = s.predict(M, **opts, integrated=dict(host=dict(outbound_ms=3)))
        self.assertEqual(x.metrics["completed_qps"], 850)
        self.assertAlmostEqual(
            x.metrics["output_tps"],
            sum(t < 20 for r in x.requests for t in r["token_ms"]) * 50,
        )
        self.assertIsNone(price(output=1, integrated=self.host, pd={}).tpot_ms)


class IntegratedChecks(unittest.TestCase):
    cfg = dict(trace=True, host=dict(outbound_ms=0.25))

    def test_strict(self):
        from test_open_pd import args

        for opts in [
            dict(plan=s.Plan(tp=2)),
            dict(requests=[s.Request("x", 16, 3)]),
            dict(pd=dict(trace=True)),
            args,
        ]:
            x = price(
                **opts, integrated=self.cfg, theory=dict(verification=dict(strict=True))
            )
            checks = (x.extensions if hasattr(x, "extensions") else x.metrics)[
                "theory"
            ]["verification"]["checks"]
            for k in ("clocks", "kernels", "residency"):
                self.assertEqual(checks["integrated." + k], "checked")
            if hasattr(x, "traffic"):
                self.assertEqual(checks["integrated.window"], "checked")
            else:
                self.assertEqual(checks["integrated.throughput"], "checked")

    def test_partial_cancel(self):
        x = price(
            traffic=Fleet.cfg,
            integrated=dict(kernel_us=10, elastic=dict(timeout_ms=0.001)),
            theory=dict(verification=dict(strict=True)),
        )
        self.assertEqual(
            x.metrics["theory"]["verification"]["checks"]["tokens"], "checked"
        )

    def test_detect_corruption(self):
        from ifsim.validation.verification import verification

        x = price(integrated=self.cfg, pd=dict(trace=True))
        x.timeline[0]["integrated_trace"]["kernels"][0]["ms"] += 0.01
        x.requests[0]["token_ms"][-1] += 1
        x.metrics["payload_bytes"] += 1
        x.timeline[0]["integrated_memory"][0]["peak_bytes"] += 1
        failed = verification(x, M, {}, {})["failed"]
        self.assertTrue(
            {
                "integrated." + k
                for k in ("kernels", "clocks", "residency", "pd_bytes", "throughput")
            }
            <= set(failed)
        )
        with self.assertRaises(ValueError):
            verification(x, M, {}, {}, strict=True)


class PoolCertificate(unittest.TestCase):
    def test_inventory_and_gap(self):
        log = []
        c = dict(
            plans=[{}],
            multiple=3,
            log=log,
            variants={"first": {}, "p2": {"pd": dict(prefill_instances=2)}},
        )
        x = s.search(
            M, 2, certify=c, pd={"bandwidth_gbs": 1}, prompt=16, output=4, batches=[2]
        )
        self.assertEqual(len(x), 1)
        self.assertEqual(len(x[0].requests), 6)
        self.assertEqual(log[-1]["reasons"], ["base/inventory"])
        self.assertEqual(log[0]["cards"], 2)
        self.assertFalse(
            s.search(
                M,
                2,
                certify=c,
                pd={},
                prompt=16,
                output=4,
                batches=[2],
                integrated=dict(host=dict(sample_us=2000)),
                max_tpot_ms=1,
            )
        )
        self.assertIn("base/pool_slo", log[-2]["reasons"])

    def test_task_seeds(self):
        from test_open_pd import trace, agent
        from test_agent import C

        opts = dict(
            requests=trace,
            agent=s.AgentConfig(steps=agent.steps, seeds=[4, 9]),
            prefix_cache=C,
        )
        c = dict(plans=[{}], hourly=3)
        x = s.search(M, 1, certify=c, **opts)[0]
        rows = x.metrics["certificate"]["cases"]["base"]
        self.assertEqual([r["seed"] for r in rows], [4, 9])
        self.assertTrue(
            all(2 < r["latency_p99_ms"] < 3 and r["cost_per_good"] > 0.01 for r in rows)
        )
        self.assertFalse(s.search(M, 1, certify=dict(c, max_latency_p99_ms=1), **opts))
        self.assertNotIn(
            "nodes",
            s.predict(M, integrated=True, **opts).metrics["monte_carlo"]["runs"][0],
        )

    def test_open_pd(self):
        from test_open_pd import opts

        c = dict(plans=[{}], min_hit_rate=0.4, uncertainty=dict(draws=10))
        x = s.search(M, 2, certify=c, holdout_seeds=[4], **opts)[0]
        rows = x.metrics["certificate"]["cases"]["base"]
        self.assertEqual([r["holdout"] for r in rows], [False, True])
        self.assertEqual(rows[0]["good_qps"], 1000)
        self.assertFalse(s.search(M, 2, certify=dict(c, min_hit_rate=0.9), **opts))


class Metadata(unittest.TestCase):
    def test_nested_shape(self):
        from test_context_composition import BOTH, OPTS, MLA, DSA

        for model in (MLA, DSA):
            for hardware in ("ideal", "hardware_aware"):
                a = s.predict(
                    model, BOTH, **OPTS, integrated=True, performance_model=hardware
                )
                b = s.predict(
                    model,
                    BOTH,
                    **OPTS,
                    performance_model=hardware,
                    integrated=dict(trace=True),
                    theory=dict(verification=dict(strict=True)),
                )
                self.assertAlmostEqual(a.output_tps, b.output_tps)
                ops = [
                    k
                    for k in b.execution["integrated_trace"][-1]["kernels"]
                    if len(k["shape"]) == 1
                ]
                self.assertTrue(ops)
                for k in ops:
                    self.assertFalse(k["matrix"])
                    self.assertNotIn("k_tiles", k)
                    self.assertEqual(k["sector_bytes"], k["hbm_bytes"])

    def test_checkpoint(self):
        from test_cuda import M, P, SERVE, TRACE
        from test_residency import SM, PROFILE

        x = s.predict(
            M,
            P,
            requests=TRACE,
            serving=SERVE,
            cuda=SM,
            execution_profile=PROFILE,
            integrated=True,
        )
        z = x.timeline[0]
        self.assertGreater(z["work"]["checkpoint_traffic"], 0)
        self.assertEqual(z["rank_traffic"][0][0], z["work"]["integrated_hbm_bytes"])


class PrecisionGrid(unittest.TestCase):
    def test_rejection_is_local(self):
        for method in ("refinement", "capacity", "certify"):
            log = []
            v = dict(a={}, b=dict(quant="nvfp4"))
            cfg = dict(log=log, variants=v if method == "certify" else list(v.values()))
            x = s.search(
                M, 1, **{method: cfg}, integrated=True, batches=[1], prompt=16, output=2
            )
            self.assertEqual(len(x), 1)
            self.assertIn("Unsupported compute precision", str(log[-1]))
        with self.assertRaises(ValueError):
            s.search(
                M,
                1,
                certify=dict(variants={"oops": dict(quant="invalid")}),
                batches=[1],
            )

    def test_cli_empty(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json, subprocess, sys

        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "grid.json"
            out = Path(tmp) / "results.json"
            cfg.write_text(
                json.dumps(
                    dict(plans=[{}], variants=dict(bf16={}, nvfp4=dict(quant="nvfp4")))
                )
            )
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ifsim",
                    "search",
                    "examples/models/qwen3.8-27b",
                    "--certify",
                    str(cfg),
                    "--certificate-log",
                    str(out),
                    "--cards",
                    "1",
                    "--prompt",
                    "16",
                    "--output",
                    "2",
                    "--batches",
                    "1",
                    "--max-ttft-ms",
                    "0.0001",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertEqual(json.loads(run.stdout), [])
            a, b = json.loads(out.read_text(encoding="utf8"))
            self.assertIn("base/max_ttft_ms", a["reasons"])
            self.assertIn("nvfp4", str(b["reasons"]))


class MicrobatchLimits(unittest.TestCase):
    exp = dict(pipeline=dict(batches=[1, 1, 1], prefill=[4, 1], decode=[1, 0.5]))

    def test_per_request(self):
        opts = dict(
            prompt=4,
            output=4,
            experiment=self.exp,
            certify=dict(plans=[dict(pp=2, batch=3)]),
            theory=dict(verification=dict(strict=True)),
        )
        for host in (None, dict(detokenize_us=125)):
            r = s.search(M, 2, **opts, integrated=dict(host=host))[0]
            w = r.extensions["certificate"]["worst"]
            self.assertAlmostEqual(r.tpot_ms, 8.5 / 3)
            self.assertAlmostEqual(w["tpot_ms"], 14.5 / 3)
            self.assertAlmostEqual(w["input_tps"], r.output_tps)
            self.assertFalse(
                s.search(M, 2, **opts, max_tpot_ms=4, integrated=dict(host=host))
            )

    def test_microbatch_weights(self):
        x = s.search(
            M,
            4,
            prompt=16,
            output=4,
            certify=dict(plans=[dict(pp=2, dp=2, batch=3)]),
            experiment=dict(pipeline=dict(batches=[1, 2])),
            integrated=dict(host=dict(output_workers=2, sample_us=2)),
        )[0]
        rows = x.extensions["client"]["requests"]
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(
            x.extensions["certificate"]["worst"]["tpot_ms"],
            max(r["tpot_ms"] for r in rows),
        )

    def test_seed_memory(self):
        x = price(
            traffic=dict(Fleet.cfg, seeds=[1, 4], arrivals="poisson"), integrated=True
        )
        self.assertEqual(
            x.metrics["peak_bytes"], max(r["peak_bytes"] for r in x.metrics["runs"])
        )


class Attribution(unittest.TestCase):
    def test_static(self):
        self.assertNotIn("pricing", s.analyze(M, prompt=16, output=3))
        x = s.analyze(
            M,
            s.Plan(tp=2),
            prompt=16,
            output=4,
            exact_decode=True,
            prefill_chunk_size=8,
            integrated=dict(
                kernel_us=0.1,
                network=dict(startup_us=0.2),
                transactions=dict(offset=7),
                host=dict(tokenize_us=0.5),
                events=dict(hbm_reserved=0.1),
            ),
            cuda=dict(launch_us=0.2),
            theory=dict(verification=dict(strict=True)),
        )
        for label, field in (("prefill", "ttft_ms"), ("decode", "tpot_ms")):
            p = x["pricing"]["phases"][label]
            self.assertAlmostEqual(
                p["base_ms"]
                + sum(p["effects_ms"].values())
                + sum(p["additional_ms"].values()),
                x["prediction"][field],
            )
            self.assertGreater(p["effects_ms"]["network"], 0)
            self.assertGreater(p["effects_ms"]["transactions"], 0)
            self.assertTrue(p["reconciled"])

    def test_service(self):
        x = s.analyze(M, requests=[s.Request("a", 16, 4)], integrated=True)
        p = x["pricing"]
        self.assertEqual(p["scope"], "recorded_rounds")
        self.assertEqual(p["phases"]["decode"]["rounds"], 3)
        self.assertAlmostEqual(
            sum(k["compiled_ms"] for k in p["phases"].values()), p["elapsed_ms"]
        )

    def test_effect_corruption(self):
        from ifsim.validation.verification import verification

        r = price(integrated=True)
        r.prefill_work["integrated_fusion_delta_ms"] -= 0.1
        self.assertIn(
            "integrated.attribution", verification(r, M, dict(output=4), {})["failed"]
        )


class Bounded(unittest.TestCase):
    def test_grid(self):
        logs = [[], []]

        def run(i, k):
            return s.search(
                M,
                1,
                certify=dict(keep=k, log=logs[i], plans=[{}], multiple=2),
                batches=[1, 2, 3, 4],
                prompt=16,
                output=4,
            )

        a = run(0, None)
        b = run(1, 2)
        self.assertEqual(logs[0], logs[1])
        self.assertEqual(
            [(v.plan, v.output_tps) for v in a[:2]], [(v.plan, v.output_tps) for v in b]
        )
        self.assertEqual(b[0].metrics["certificate"]["candidates"], 4)
        self.assertEqual(b[0].metrics["certificate"]["returned"], 2)
        with self.assertRaises(ValueError):
            run(1, 0)

    def test_replay(self):
        cfg = dict(
            traffic=dict(
                qps=1000,
                duration_ms=4,
                warmup_ms=0,
                arrivals="regular",
                seeds=[2, 3],
                min_samples=1,
            ),
            prompt=16,
            output=4,
            batches=[1],
            objective="latency",
        )
        log = []
        opt = dict(
            log=log,
            plans=[{}],
            keep=1,
            uncertainty=dict(draws=40, upper=dict(tpot_ms=0.01)),
            variants=dict(
                fast=dict(integrated=dict(host=dict(detokenize_us=50))),
                slow=dict(integrated=dict(host=dict(outbound_ms=0.25))),
            ),
        )
        x = s.search(M, 1, **cfg, certify=opt)[0]
        self.assertEqual(log[0]["status"], "rejected")
        self.assertTrue(x.metrics["certificate"]["replayed"])
        self.assertEqual(x.metrics["certificate"]["cases"], log[1]["cases"])


class RunnableExample(unittest.TestCase):
    def test_demo(self):
        import json, subprocess, sys

        result = subprocess.run(
            [sys.executable, "examples/planner/integrated.py"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(result.stdout)
        self.assertEqual(data["checks"]["integrated.attribution"], "checked")
        self.assertEqual(len(data["log"]), 4)
        self.assertEqual(
            [r["status"] for r in data["log"]],
            ["accepted", "accepted", "rejected", "rejected"],
        )
        self.assertTrue(data["pricing"]["phases"]["decode"]["reconciled"])


class CardTimes(unittest.TestCase):
    def test_overlapping_microbatches(self):
        from ifsim.serving.activity import busy

        self.assertEqual(busy([(0, 2), (1, 4), (6, 7), (1, 3)]), 5)
        for spec in (
            None,
            dict(k=2, heads=2, acceptance=1),
            dict(k=2, draft=M, draft_pool=dict(workers=2, tp=2), acceptance=1),
        ):
            log = []
            exp = dict(pipeline=dict(streaming=True, microbatch_size=1))
            if spec:
                exp.update(speculation=spec)
            n = 6 if spec and "draft_pool" in spec else 2
            w = dict(idle=10, busy=100, loading=30)
            x = s.search(
                M,
                n,
                integrated=True,
                prompt=16,
                output=4,
                batches=[3],
                experiment=exp,
                capacity=dict(
                    plans=[dict(pp=2)], multiple=2, watts=w, hourly=2, log=log
                ),
            )[0]
            a = log[0]["runs"][0]
            t = a["card_ms"]
            self.assertAlmostEqual(n * x.elapsed_ms, sum(t.values()))
            self.assertAlmostEqual(a["cost"], 2 * n * x.elapsed_ms / 3.6e6)
            self.assertAlmostEqual(a["joules"], sum(t[k] * w[k] for k in w) / 1000)
            self.assertAlmostEqual(t["busy"], sum(a["busy_by_role"].values()))
            if n == 6:
                amount = 2 * sum(
                    e["compute_ms"]
                    for r in x.timeline
                    for e in r.get("draft", {}).get("workers", [])
                )
                self.assertGreater(amount, 0)
                self.assertAlmostEqual(a["busy_by_role"]["draft_pool"], amount)
            elif spec:
                self.assertGreater(a["busy_by_role"]["colocated_draft"], 0)
            else:
                self.assertLess(
                    t["busy"], 2 * sum(r["end_ms"] - r["start_ms"] for r in x.timeline)
                )

    def test_open_card_ms(self):
        exp = dict(
            speculation=dict(k=2, acceptance=1, draft=M, draft_pool=dict(workers=2))
        )
        x = price(
            traffic=Fleet.cfg,
            experiment=exp,
            integrated=True,
            theory=dict(verification=dict(strict=True)),
        )
        self.assertEqual(
            x.metrics["theory"]["verification"]["checks"]["integrated.card_ms"],
            "checked",
        )
        self.assertGreater(x.metrics["runs"][0]["busy_by_role"]["draft_pool"], 0)


class PublishedGrid(unittest.TestCase):
    def test_grid_vs_model(self):
        import csv
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        with (root / "docs/data/b200-slo.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 64)
        model = s.Model.from_hf(root / "examples/models/qwen3.8-27b")
        for q, c in (("bf16", 9), ("nvfp4", 28)):
            points = [r for r in rows if r["quant"] == q]
            self.assertEqual(
                [int(r["concurrency"]) for r in points], list(range(1, 33))
            )
            for n, r in enumerate(points, 1):
                self.assertEqual(int(r["requests"]), 10 * n)
                self.assertEqual(
                    r["status"] == "accepted",
                    float(r["ttft_ms"]) <= 2000 and float(r["tpot_ms"]) <= 30,
                )
                self.assertAlmostEqual(
                    float(r["input_tps"]), 8 * float(r["output_tps"]), delta=1e-6
                )
            valid = [r for r in points if r["status"] == "accepted"]
            self.assertEqual(max(int(r["concurrency"]) for r in valid), c)
            self.assertEqual(points[c]["reasons"], "base/max_ttft_ms")
            self.assertEqual(
                int(max(valid, key=lambda r: float(r["output_tps"]))["concurrency"]), c
            )
            x = s.predict(
                model,
                device=s.DEVICES["b200"],
                prompt=8192,
                output=1024,
                prefill_chunk_size=8192,
                max_num_batched_tokens=16384,
                quant=q,
                integrated=True,
            )
            self.assertAlmostEqual(float(points[0]["ttft_ms"]), x.ttft_ms, places=6)

    def test_csv_export(self):
        import csv, runpy, tempfile
        from pathlib import Path

        module = runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "examples/planner/integrated.py")
        )
        data = module["demo"]()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "candidates.csv"
            module["export_csv"](dict(log=data["log"], multiple=2), dest)
            with dest.open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["requests"]) for r in rows], [2, 4, 2, 4])
            self.assertIn("max_ttft_ms", rows[-1]["reasons"])


class CertifiedPolicy(unittest.TestCase):
    def test_explicit_opt_out_and_fallback(self):
        base = dict(prompt=16, output=4, batches=[1])
        original = price(exact_decode=True)
        fine = price(exact_decode=True, integrated=True)
        self.assertLess(fine.ttft_ms, original.ttft_ms)
        threshold = (fine.ttft_ms + original.ttft_ms) / 2
        for opts, expected in (
            ({}, fine),
            ({"integrated": False}, original),
            ({"integrated": None}, original),
            ({"integrated": True}, fine),
            ({}, fine),
        ):
            log = []
            candidates = s.search(
                M,
                1,
                **base,
                **opts,
                max_ttft_ms=threshold,
                certify=dict(plans=[{}], log=log),
            )
            self.assertEqual(len(candidates), int(expected is fine))
            self.assertEqual(
                log[0]["reasons"], [] if expected is fine else ["base/max_ttft_ms"]
            )
            for key in ("ttft_ms", "tpot_ms", "output_tps"):
                self.assertAlmostEqual(
                    log[0]["cases"]["base"][0][key], getattr(expected, key)
                )
        self.assertEqual(price(exact_decode=True), original)

    def test_closed_loop_variant_and_case_overrides(self):
        variants = dict(
            inherited={}, old=dict(integrated=False), fine=dict(integrated=True)
        )
        for auto in (False, True):
            log = []
            rows = s.search(
                M,
                1,
                prompt=16,
                output=4,
                batches=[2],
                integrated=auto,
                certify=dict(
                    plans=[{}],
                    multiple=2,
                    variants=variants,
                    cases=dict(
                        force_auto={"integrated": True}, force_old={"integrated": False}
                    ),
                    log=log,
                ),
            )
            self.assertEqual(len(rows), 3)
            results = {r["variant"]: r["cases"] for r in log}
            ref = results["fine" if auto else "old"]["base"]
            self.assertEqual(results["inherited"]["base"], ref)
            self.assertNotEqual(
                results["fine"]["base"][0]["ttft_ms"],
                results["old"]["base"][0]["ttft_ms"],
            )
            for case in results.values():
                self.assertEqual(case["force_old"], results["old"]["base"])
                self.assertEqual(case["force_auto"], results["fine"]["base"])

    def test_cli_price_switch(self):
        import json, subprocess, sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "grid.json"
            out = Path(tmp) / "results.json"
            policy = Path(tmp) / "policy.json"
            cfg.write_text(
                json.dumps(
                    dict(
                        plans=[{}],
                        variants=dict(
                            inherit={},
                            old={"integrated": False},
                            fine={"integrated": True},
                        ),
                    )
                ),
                encoding="utf8",
            )
            policy.write_text("false", encoding="utf8")
            for extra, key in (
                ([], "fine"),
                (["--integrated-config", str(policy)], "old"),
            ):
                run = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "ifsim",
                        "search",
                        "examples/models/qwen3.8-27b",
                        "--certify",
                        str(cfg),
                        "--certificate-log",
                        str(out),
                        "--cards",
                        "1",
                        "--prompt",
                        "16",
                        "--output",
                        "2",
                        "--batches",
                        "1",
                        *extra,
                    ],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                cases = {
                    r["variant"]: r["cases"]["base"][0]
                    for r in json.loads(out.read_text(encoding="utf8"))
                }
                self.assertEqual(cases["inherit"], cases[key])
                self.assertNotEqual(cases["fine"]["ttft_ms"], cases["old"]["ttft_ms"])

    def test_boundary_snapshot(self):
        from pathlib import Path
        import csv

        root = Path(__file__).resolve().parents[1] / "docs" / "data"
        with (root / "b200-slo.csv").open(encoding="utf8", newline="") as f:
            reference = {
                int(r["concurrency"]): r
                for r in csv.DictReader(f)
                if r["quant"] == "nvfp4"
            }
        with (root / "nvfp4-boundary.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        for q, c in (("nvfp4", 28), ("nvfp4_legacy", 27)):
            points = [r for r in rows if r["quant"] == q]
            self.assertEqual([int(r["concurrency"]) for r in points], [26, 27, 28, 29])
            for row in points:
                n = int(row["concurrency"])
                self.assertEqual(int(row["requests"]), 10 * n)
                self.assertLess(float(row["tpot_ms"]), 30)
                self.assertEqual(
                    float(row["ttft_ms"]) <= 2000, row["status"] == "accepted"
                )
                self.assertEqual(row["reasons"], "" if n <= c else "base/max_ttft_ms")
                if q == "nvfp4":
                    self.assertEqual(row, reference[n])
            best = max(
                (r for r in points if r["status"] == "accepted"),
                key=lambda r: float(r["output_tps"]),
            )
            self.assertEqual(int(best["concurrency"]), c)
