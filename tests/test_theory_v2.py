import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)


def layers(d=512):
    return [
        dict(attention="gqa", ffn="dense", geometry=dict(intermediate=d))
        for _ in range(2)
    ]


class Theory(unittest.TestCase):
    """Independent examples for the v2 theory contracts."""

    def test_v2_0_1(self):
        from ifsim.validation.analysis import analyze
        from dataclasses import replace

        for tied in [True, False]:
            m = replace(M, tied=tied)
            for tp in (1, 2):
                r = analyze(
                    m, s.Plan(tp=tp), experiment={"architecture": {"layers": layers()}}
                )
                self.assertEqual(r["parameters"]["total"], 606848 - 65536 * tied)
                self.assertEqual(r["kv_bytes_per_position"], 256 / tp)
                self.assertEqual(len(r["layers"]), 2)
        spec = layers()
        spec[0] = dict(
            attention="gdn",
            geometry=dict(
                key_heads=2, value_heads=2, key_dim=16, value_dim=16, conv_kernel=4
            ),
            ffn="moe",
            experts=dict(experts=4, top=2, expert_dim=128),
        )
        a = analyze(M, experiment={"architecture": {"layers": spec}})
        self.assertEqual(
            a["parameters"]["total"], sum(a["resident_parameters_by_stage"])
        )
        self.assertEqual(a["kv_bytes_per_position"], 128)

    def test_v2_0_2(self):
        from ifsim.validation import review
        from ifsim.validation.metrics import token_metrics

        self.assertEqual(token_metrics([], {})["status"]["mean_ttft_ms"], "skipped")
        r = s.predict(M, requests=[s.Request("q", 3, 1)], token_slo={})
        self.assertEqual(review(r)["checks"]["segments"], "skipped")
        self.assertEqual(
            r.metrics["tokens"]["denominators"], dict(ttft=1, tpot=0, itl=0)
        )
        r.requests[0]["token_ms"] = []
        self.assertEqual(review(r)["checks"]["trace"], "failed")
        t = s.TrafficConfig(
            seeds=(1, 2), arrivals="regular", duration_ms=40, warmup_ms=20, qps=100
        )
        r = s.predict(M, traffic=t, prompt=8, output=2, token_slo={})
        self.assertEqual(r.metrics["tokens"]["window"]["elapsed_ms"], 80)
        self.assertEqual(
            r.metrics["tokens"]["window"]["good_request_qps"], r.metrics["good_qps"]
        )

    def test_v2_0_3(self):
        cfg = dict(
            capabilities=dict(
                cases=dict(
                    base={},
                    bad=dict(unknown_option=True),
                    cb=dict(requests=[s.Request("x", 5, 3)]),
                )
            )
        )
        for x in (s.predict(M, theory=cfg), s.search(M, 1, batches=[1], theory=cfg)[0]):
            rows = x.extensions["theory"]["capabilities"]
            self.assertEqual(
                [r["status"] for r in rows], ["supported", "rejected", "supported"]
            )
            self.assertIn("unknown_option", rows[1]["reason"])
        with self.assertRaises(ValueError):
            s.predict(M, theory={"wrong": {}})

    def test_v2_1_0(self):
        specs = dict(
            a=dict(shape=(3, 4), stride=(8, 1), alignment=32),
            b=dict(shape=(4,), alias="a"),
            c=dict(shape=(3,), dtype="i32"),
        )
        r = s.predict(
            M,
            device=s.DEVICES["b200"],
            quant="nvfp4",
            theory=dict(
                tensors=dict(
                    specs=specs, kernels=[dict(inputs=["a"], outputs=["b", "c"])]
                )
            ),
        ).extensions["theory"]["tensors"]
        self.assertEqual(r["allocation"], 76)
        self.assertEqual(r["kernels"][0]["write_bytes"], 20)
        q = next(x for x in r["operators"] if x["name"] == "qkv")
        self.assertEqual(q["scales"], 8 * 192 + 4)
        self.assertEqual(q["payload"], 128 * 192 // 2)
        for name in ("qwen3.8-27b", "deepseek-v32"):
            r = s.predict(
                s.Model.from_hf("examples/models/" + name),
                prompt=32,
                output=2,
                theory={"tensors": {}},
            )
            self.assertTrue(r.extensions["theory"]["tensors"]["operators"])

    def test_v2_1_1(self):
        for pair in [("add", "rmsnorm"), ("dequant", "gemm"), ("gate_up", "silu_mul")]:
            t = dict(
                specs={k: dict(shape=(32,)) for k in "abc"},
                kernels=[
                    dict(name=name, inputs=[a], outputs=[b], registers=32)
                    for name, a, b in zip(pair, "ab", "bc")
                ],
            )
            for cap, expected in [(32, 0), (64, 128)]:
                r = s.predict(
                    M, theory=dict(tensors=t, fusion=dict(registers=cap, launch_us=1))
                ).extensions["theory"]["fusion"]
                self.assertEqual(r["saved_bytes"], expected)
                self.assertLessEqual(r["ms"], r["serial_ms"])

    def test_v2_2_0(self):
        def solve(x, **kw):
            return s.predict(
                M, theory=dict(transactions=dict(accesses=x, **kw))
            ).extensions["theory"]["transactions"]

        a = dict(tensor="x", width=2, indices=[0, 1, 2])
        b = dict(a, indices=[0, 64, 128])
        self.assertEqual(solve([a, a], l2_bytes=128)["hbm_bytes"], 128)
        self.assertEqual(solve([b, b], l2_bytes=128)["hbm_bytes"], 768)
        self.assertEqual(solve([dict(a, offset=127)])["hbm_bytes"], 256)
        self.assertEqual(
            solve([dict(a, write=True), a], l2_bytes=128, flush=True)["hbm_bytes"], 128
        )
        with self.assertRaises(ValueError):
            solve([a], hit_rate=0.5, l2_bytes=128)

    def test_v2_2_1(self):
        def run(b, **opts):
            cfg = dict(
                tiles=4,
                buffers=b,
                load_bytes=0,
                latency_us=2,
                flops=0,
                issue_ops=3000,
                issue_gops=1,
                **opts,
            )
            return s.predict(M, theory={"buffering": cfg}).extensions["theory"][
                "buffering"
            ]

        self.assertAlmostEqual(run(1)["ms"], 0.020)
        self.assertAlmostEqual(run(2)["ms"], 0.014)
        self.assertAlmostEqual(
            run(3, smem_io=1000, bank_conflict=4, smem_gbs=1)["ms"], 0.018
        )
        with self.assertRaises(ValueError):
            run(2, registers=256, register_limit=255)

    def test_v2_3_0(self):
        from dataclasses import replace

        model = replace(M, layers=4)
        nodes = [
            dict(id=k, inputs=["x"], outputs=[k], ms=i, weight="w", bytes=8)
            for i, k in enumerate("ab", 1)
        ]
        nodes.append(
            dict(id="join", inputs=["a", "b", "x"], outputs=["out"], ms=1, stage=1)
        )
        p = s.Plan(pp=2)
        x = s.predict(
            model,
            p,
            pp_depths=[1, 3],
            theory=dict(branches=dict(inputs=["x"], nodes=nodes)),
        )
        y = s.predict(model, p)
        self.assertEqual(sum(x.stage_parameters), sum(y.stage_parameters))
        self.assertLess(x.stage_parameters[0], y.stage_parameters[0])
        r = x.extensions["theory"]["branches"]
        self.assertEqual((r["ms"], r["weight_bytes"]), (3, [8, 0]))
        with self.assertRaises(ValueError):
            s.predict(model, p, pp_depths=[1, 1])

    def test_v2_3_1(self):
        p = s.Plan(pp=2)
        cfg = dict(
            vision=dict(
                height=32, width=32, patch=8, merge=2, images=2, hidden=32, layers=2
            ),
            draft=dict(model=M, stage=1),
            adapters=[dict(id="q", rank=2)],
        )
        r = s.predict(M, p, prompt=8, output=3, experiment={"multimodal": cfg})
        b = s.predict(M, p, prompt=16, output=3)
        a = r.extensions["multimodal"]
        self.assertEqual(a["inserted_tokens"], 8)
        self.assertEqual(a["added_weights"], sum(a["stage_weights"]))
        for i in range(2):
            self.assertEqual(
                r.stages[i].weights - b.stages[i].weights, a["stage_weights"][i]
            )
        self.assertGreater(r.stages[1].cache, b.stages[1].cache)
        self.assertEqual(r.stages[0].cache, b.stages[0].cache)

    def test_v2_4_0(self):
        for cuda in [None, dict(kernel_trace=True, arbitration="kernel")]:
            r = s.predict(M, prompt=8, output=2, cuda=cuda, theory=dict(events={}))
            self.assertAlmostEqual(r.extensions["theory"]["events"]["ms"], r.ttft_ms)
        for pipe in [None, {"pipeline": dict(streaming=True, microbatch_size=1)}]:
            r = s.predict(
                M,
                s.Plan(pp=2),
                requests=[s.Request("x", 4, 3)],
                experiment=pipe,
                theory={"events": {}},
            )
            self.assertAlmostEqual(r.metrics["theory"]["events"]["ms"], r.elapsed_ms)
        nodes = [
            dict(id=k, ms=2, load=dict(hbm=1), release=i) for i, k in enumerate("ab")
        ]
        r = s.predict(M, theory=dict(events=dict(nodes=nodes))).extensions["theory"][
            "events"
        ]
        self.assertEqual(r["critical_ms"], 4)
        self.assertEqual(r["resource_bound_ms"], 4)

    def test_v2_4_1(self):
        def alloc(k, t, u, n=4):
            return dict(storage=k, start=t, end=u, bytes=n)

        a = [alloc("a", 0, 1), alloc("b", 0, 3), alloc("c", 0, 1), alloc("d", 1, 3, 6)]

        def solve(rows):
            return s.predict(
                M,
                theory=dict(
                    arena=dict(
                        allocations=rows, page=2, capacity=12, include_base=False
                    )
                ),
            ).extensions["theory"]["arena"]["gpus"][0]

        self.assertTrue(solve(a)["oom"]["fragmentation"])
        x = solve([alloc("a", 0, 2, 3), alloc("a", 1, 3, 3)])
        self.assertEqual(x["peak"], 4)
        self.assertEqual(x["trace"][1]["waste"], 1)
        self.assertEqual(
            solve([dict(alloc("a", 0, 1, 12), delay_ms=1), alloc("b", 1, 2)])["oom"][
                "time"
            ],
            1,
        )
        self.assertIsNone(solve([alloc("a", 0, 1, 12), alloc("b", 1, 2)])["oom"])

    def test_v2_5_0(self):
        for n in (1, 2, 4, 8):
            for alg in ["ring", "tree", "hierarchical"]:
                c = dict(
                    size=1024,
                    ranks=n,
                    per_node=min(2, n),
                    algorithm=alg,
                    gbs=1,
                    startup_us=1,
                )
                x = s.predict(M, theory={"collective": c}).extensions["theory"][
                    "collective"
                ]
                self.assertEqual(x["wire_bytes"], 2 * (n - 1) * 1024)
                if alg == "ring":
                    self.assertAlmostEqual(
                        x["ms"], 2 * (n - 1) * (0.001 + 0.001024 / n)
                    )
                if n == 1:
                    self.assertEqual(x["ms"], 0)
        for kind in ("reduce_scatter", "all_gather", "all_to_all"):
            x = s.predict(
                M, theory={"collective": dict(kind=kind, ranks=4, size=512)}
            ).extensions["theory"]["collective"]
            self.assertEqual(x["wire_bytes"], 1536)

    def test_v2_5_1(self):
        def run(path, **kw):
            flows = [
                dict(id=str(i), src=i, dst=i + 2, bytes=1000000, path=x)
                for i, x in enumerate(path)
            ]
            return s.predict(
                M, theory=dict(mesh=dict(flows=flows, links=dict(a=1, b=1), **kw))
            ).extensions["theory"]["mesh"]

        self.assertEqual(run([["a"], ["a"]])["ms"], 2)
        self.assertEqual(run([["a"], ["b"]])["ms"], 1)
        self.assertEqual(run([["a", "b"]], store_forward=True)["ms"], 2)
        self.assertEqual(run([["a", "b"]])["ms"], 1)
        x = s.predict(
            M, theory=dict(collective=dict(size=1024, ranks=4), mesh={})
        ).extensions["theory"]
        self.assertAlmostEqual(x["mesh"]["ms"], x["collective"]["ms"])

    def test_v2_6_0(self):
        from test_open_pd import opts, args, cfg, cache, pd

        for o in [
            dict(traffic=cfg),
            opts,
            args,
            dict(pd=pd, prefix_cache=cache),
            dict(prefix_cache=cache),
        ]:
            x = s.predict(M, experiment={"architecture": {"layers": layers()}}, **o)
            y = s.predict(M, **o)
            self.assertGreater(x.requests[0]["ttft_ms"], y.requests[0]["ttft_ms"])
        spec = layers()
        spec[0]["geometry"]["window"] = 8
        z = s.predict(M, experiment={"architecture": {"layers": spec}}, **opts)
        self.assertEqual(z.metrics["runs"][0]["pd_bytes"], 20 * 40 * 128)

    def test_v2_6_1(self):
        cfg = s.TrafficConfig(
            qps=1000, arrivals="regular", duration_ms=3, warmup_ms=0, seeds=(1, 2)
        )

        def run(limit):
            a = dict(
                traffic=cfg,
                speculation=dict(k=2, acceptance=0.6),
                cached_tokens=2,
                timeout_ms=limit,
            )
            return s.predict(
                M, s.Plan(pp=2), prompt=8, output=8, theory={"stream": a}
            ).extensions["theory"]["stream"]

        x = run(1e-9)
        self.assertEqual(x["runs"][0]["cancelled"], 3)
        self.assertEqual(x["runs"][0]["requests"][0]["output"], 1)
        a = run(10)
        self.assertEqual(a, run(10))
        self.assertEqual(a["runs"][0]["completed"], 3)

    def test_v2_6_2(self):
        for opts in [dict(prompt=8, output=2), dict(requests=[s.Request("a", 8, 2)])]:
            a = s.predict(M, theory={"host": {}}, **opts)
            b = s.predict(
                M,
                theory={
                    "host": dict(
                        tokenize_us=10, inbound_ms=1, outbound_ms=2, sample_us=5
                    )
                },
                **opts,
            )

            def host(r):
                return (r.extensions if hasattr(r, "extensions") else r.metrics)[
                    "theory"
                ]["host"]

            self.assertAlmostEqual(host(a)["ttft_ms"]["mean"], a.ttft_ms)
            self.assertAlmostEqual(host(b)["ttft_ms"]["mean"], a.ttft_ms + 3.085)
        r = s.predict(
            M,
            s.Plan(batch=2),
            prompt=8,
            output=1,
            theory={"host": dict(schedule_us=100)},
        )
        self.assertAlmostEqual(
            r.extensions["theory"]["host"]["requests"][1]["queue_ms"], 0.1
        )

    def test_v2_7_0(self):
        log = []
        opts = dict(batches=[1, 2], prompt=16, output=4)
        a = s.search(M, 2, refinement=dict(log=log), **opts)
        b = s.search(M, 2, exact_decode=True, **opts)
        self.assertEqual({x.plan for x in a}, {x.plan for x in b})
        self.assertAlmostEqual(a[0].output_tps, b[0].output_tps)
        self.assertTrue(a[0].extensions["refinement"]["exhaustive"])
        z = s.search(M, 2, refinement={"top": 1}, **opts)
        self.assertGreater(z[0].extensions["refinement"]["pending"], 0)
        self.assertFalse(s.search(M, 2, max_ttft_ms=1e-12, refinement={}, **opts))

    def test_v2_7_1(self):
        from ifsim.planner.capacity import integrate

        w = dict(idle=10, busy=100, loading=50)
        self.assertEqual(
            integrate(dict(idle=100, busy=20, loading=10), w, 1)["joules"], 3.5
        )
        kw = dict(batches=[1, 2], prompt=8, output=3, max_ttft_ms=1, max_tpot_ms=1)
        x = s.search(M, 1, capacity=dict(watts=w, hourly=2), **kw)[0]
        self.assertEqual(len(x.requests), 20)
        self.assertGreater(x.metrics["capacity"]["cost_per_good"], 0)
        t = s.TrafficConfig(
            qps=1000, arrivals="regular", duration_ms=20, warmup_ms=0, seeds=(1,)
        )
        y = s.search(
            M, 1, traffic=t, capacity=dict(watts=w, qps=[1000, 1500], holdout=[2]), **kw
        )[0]
        self.assertEqual(y.metrics["capacity"]["qps"], 1500)
        self.assertTrue(y.metrics["capacity"]["runs"][-1]["holdout"])

    def test_v2_8_0(self):
        from ifsim.validation.verification import verify, verification
        from dataclasses import replace

        nodes = [dict(id="a", ms=2, load={"sm": 1}), dict(id="b", ms=1, deps=["a"])]
        config = dict(
            events=dict(nodes=nodes),
            arena=dict(allocations=[dict(start="a", end="b", bytes=17)]),
            collective=dict(size=1024, ranks=2),
            mesh={},
            interactions=dict(axes=dict(batch=[1, 2], output=[2, 3])),
            verification=dict(strict=True, baseline={"output_tps": 1}),
        )
        x = s.predict(M, theory=config)
        t = x.extensions["theory"]
        self.assertFalse(t["verification"]["failed"])
        self.assertAlmostEqual(
            t["verification"]["delta"]["output_tps"], x.output_tps - 1
        )
        v = [
            s.predict(M, s.Plan(batch=b), output=n).output_tps
            for b in (1, 2)
            for n in (2, 3)
        ]
        self.assertAlmostEqual(
            t["interactions"]["pairs"][0]["interaction"], v[3] - v[1] - v[2] + v[0]
        )
        t["mesh"]["transfers"].append(t["mesh"]["transfers"][0])
        t["events"]["events"]["b"]["start_ms"] = 0
        t["events"]["segments"][0]["load"]["sm"] = 1.5
        t["arena"]["gpus"][0]["trace"][-1]["used"] += 17
        checks = verify(t)
        for k in [
            "events.dependencies",
            "events.capacity",
            "unique_transfers",
            "link_bytes",
            "release/0",
        ]:
            self.assertEqual(checks[k], "failed")
        self.assertIn(
            "denominator", verification(replace(x, output_tps=42), M, {}, {})["failed"]
        )
        for attr in ("capacity", "refinement"):
            y = s.search(
                M,
                1,
                batches=[1],
                prompt=8,
                output=3,
                theory=dict(verification={"strict": True}),
                **{attr: {}},
            )[0]
            self.assertFalse(
                (y.extensions if hasattr(y, "extensions") else y.metrics)["theory"][
                    "verification"
                ]["failed"]
            )

    def test_uneven_pp_placement(self):
        from dataclasses import replace

        model = replace(M, layers=4)
        p = s.Plan(pp=2)
        r = s.predict(
            model,
            p,
            pp_depths=[1, 3],
            prompt=16,
            output=2,
            cuda=dict(kernel_trace=True, arbitration="kernel"),
        )
        program = r.execution["submissions"][0]["program"]
        self.assertEqual(
            [k["stage"] for k in program if k["op"] == "qkv"], [0, 1, 1, 1]
        )
        y = s.predict(
            model,
            p,
            pp_depths=[1, 3],
            prompt=16,
            output=2,
            cached_tokens=8,
            kv_source=s.Plan(),
        )
        self.assertEqual(y.execution["reshard"]["max_receive_bytes"], 3072)
        self.assertEqual(y.execution["reshard"]["bytes"], 4096)
