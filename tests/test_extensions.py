import itertools
import unittest
from dataclasses import replace

from ifsim import (
    DEVICES,
    Model,
    PDConfig,
    Plan,
    Request,
    TrafficConfig,
    predict,
    search,
)
from ifsim.extensions import token_metrics

M = Model(128, 2, 8, 2, 16, 256, 512, 4096)


class ExtensionTests(unittest.TestCase):
    def test_metrics(self):
        rows = [{"ttft_ms": 1, "token_ms": [1, 2, 3, 13]}]
        self.assertTrue(token_metrics(rows, {"mean_tpot_ms": 5})["met"])
        self.assertFalse(token_metrics(rows, {"max_itl_ms": 5})["met"])
        self.assertIsNone(
            predict(M, output=1, token_slo={}).extensions["tokens"]["mean_tpot_ms"]
        )
        self.assertFalse(
            search(M, 1, batches=[1], output=4, token_slo={"max_itl_ms": 1e-9})
        )
        for opts in [
            {"requests": [Request("x", 8, 4)]},
            {"pd": PDConfig(prefill_device="h100")},
            {
                "traffic": TrafficConfig(
                    qps=1000, duration_ms=10, warmup_ms=0, arrivals="regular"
                )
            },
        ]:
            r = predict(M, prompt=8, output=4, token_slo={}, **opts)
            self.assertEqual(r.metrics["tokens"]["intervals"], 3 * len(r.requests))

    def test_review(self):
        m = replace(Model.from_hf("examples/models/qwen3-8b"), window=640)
        log = []
        rows = search(
            m,
            1,
            batches=[128],
            candidate_log=log,
            max_tpot_ms=3.5,
            device=DEVICES["b200"],
            prompt=128,
            output=1024,
        )
        self.assertEqual(len(rows), 1)
        self.assertGreater(log[0]["midpoint_ms"], 3.5)
        self.assertEqual(sum(s["steps"] for s in log[0]["segments"]), 1023)
        self.assertEqual(len(log[0]["segments"]), 2)
        self.assertEqual(
            search(M, 1, batches=[1, 2], candidate_log=log, max_ttft_ms=1e-8, output=2),
            [],
        )
        self.assertEqual(log[-1]["reason"], "max_ttft_ms")

    def test_crosscheck(self):
        from ifsim import crosscheck

        for n in [1, 4]:
            x = crosscheck(M, prompt=32, output=n)
            self.assertTrue(x["aligned"], x["deltas_ms"])
            self.assertEqual(x["rows"]["hybrid"]["intervals"], n - 1)

    def test_graph(self):
        from ifsim.extensions.graph import schedule

        nodes = [
            {"id": "gemm", "ms": 2, "load": {"hbm": 1}},
            {"id": "dma", "ms": 2, "load": {"hbm": 1}},
        ]
        self.assertEqual(schedule(nodes)["ms"], 4)
        nodes[1]["load"] = {"nic": 1}
        self.assertEqual(schedule(nodes)["ms"], 2)
        x = predict(M, experiment={"graph": {"prefill": nodes}})
        self.assertAlmostEqual(x.ttft_ms, predict(M).ttft_ms + 2)
        with self.assertRaises(ValueError):
            schedule([{"id": 1, "ms": 2, "deps": [1]}])
        self.assertAlmostEqual(
            predict(M, experiment={"graph": {}}).ttft_ms, predict(M).ttft_ms
        )

    def test_lifetime(self):
        a = {"bytes": 101, "start": 0, "end": 2, "storage": "kv"}
        alloc = [
            a,
            dict(a, start=1, end=3),
            dict(a, start=2, end=4, storage="copy"),
            dict(a, start=4, end=5, storage="tmp"),
        ]
        r = predict(M, experiment={"lifetime": {"allocations": alloc}})
        report = r.extensions["lifetime"][0]
        self.assertEqual(report["peak_extra"], 512)
        self.assertEqual(report["timeline"][-1]["used_bytes"], 0)
        self.assertFalse(
            predict(
                M, experiment={"lifetime": {"allocations": [dict(a, bytes=2**40)]}}
            ).fits
        )
        r = predict(
            M,
            experiment={
                "graph": {"prefill": [{"id": "a", "ms": 1}]},
                "lifetime": {"allocations": [dict(a, start="a", end="a")]},
            },
        )
        self.assertEqual(r.extensions["lifetime"][0]["peak_extra"], 256)

    def test_locality(self):
        ks = [
            {
                "reads": {"x": 64},
                "writes": {"y": 32},
                "compute_ms": 0.1,
                "tiles": 8,
                "tile_bytes": 32,
            },
            {"reads": {"y": 32, "x": 64}, "spill_bytes": 10},
        ]

        def replay(**kw):
            return predict(
                M, experiment={"locality": dict(kernels=ks, smem_bytes=64, **kw)}
            ).extensions["locality"]

        self.assertEqual(replay()["kernels"][1]["hbm_bytes"], 116)
        self.assertEqual(replay(l2_bytes=96)["kernels"][1]["hit_bytes"], 96)
        x = replay(l2_bytes=64, buffers=2, fuse=["y"])
        self.assertEqual(sum(k["fused_bytes"] for k in x["kernels"]), 64)
        self.assertEqual(x["kernels"][1]["hbm_bytes"], 20)
        with self.assertRaises(ValueError):
            replay(buffers=3)

    def test_formats(self):
        spec = {
            "name": "K",
            "shape": [17, 2],
            "source": "bf16",
            "wire": {"weight": "int4", "group_size": 16},
            "target": "fp8",
            "resident": True,
        }
        result = predict(M, experiment={"formats": {"tensors": [spec]}})
        x = result.extensions["formats"]["tensors"][0]
        self.assertEqual(
            [x[k]["bytes"] for k in ["source", "wire", "target"]], [68, 26, 38]
        )
        self.assertEqual(x["wire"]["scale"], 8)
        self.assertGreater(min(x["conversion_ms"]), 0)
        self.assertEqual(result.peak.activation - predict(M).peak.activation, 38)

    def test_pipeline(self):
        from ifsim.extensions.pipeline import balance

        self.assertEqual(balance([1, 2, 3, 4], 2)[0], 6)

        def run(n, output):
            return predict(
                replace(M, layers=3),
                Plan(batch=n, pp=3),
                output=output,
                experiment={"pipeline": {"batches": [1] * n, "prefill": [2, 3, 5]}},
            )

        self.assertEqual(run(1, 1).ttft_ms, 10)
        self.assertEqual(run(4, 1).ttft_ms, 25)
        self.assertEqual(run(1, 3).extensions["pipeline"]["token_ms"], [[10, 20, 30]])
        x = predict(
            M,
            Plan(batch=3, pp=2),
            output=4,
            experiment={"pipeline": {"batches": [1, 2]}},
        )
        self.assertEqual(len(x.extensions["pipeline"]["events"]), 16)
        self.assertAlmostEqual(x.output_tps, 12000 / x.extensions["pipeline"]["ms"])

    def test_network(self):
        def run(paths):
            spec = {
                "links": {"nic0": 10, "nic1": 10, "leaf": 20},
                "flows": [
                    {"id": "tp", "bytes": 10000000, "paths": [["nic0", "leaf"]]},
                    {"id": "kv", "bytes": 10000000, "paths": paths},
                ],
            }
            return predict(M, experiment={"network": spec}).extensions["network"]

        self.assertEqual(run([["nic0", "leaf"]])["ms"], 2)
        x = run([["nic0", "leaf"], ["nic1", "leaf"]])
        self.assertEqual(x["ms"], 1)
        self.assertEqual(x["link_bytes"]["leaf"], 20000000)
        self.assertEqual(x["paths"]["kv"][0], "nic1")

    def test_experts(self):
        m = replace(M, experts=4, top=1, expert_dim=64)

        def run(**kw):
            return predict(
                m,
                Plan(ep=2),
                prompt=2,
                output=2,
                experiment={
                    "experts": dict(routes=[[[0, 1], [0, 2]], [[0, 3], [0, 2]]], **kw)
                },
            ).extensions["experts"]

        self.assertEqual(run()["dropped"], 3)
        x = run(replicas=[[0, 1]], overflow="reroute")
        self.assertEqual(x["accepted"] + x["dropped"], 4)
        self.assertGreater(x["replica_bytes"], 0)
        self.assertGreater(x["rerouted"], 0)

    def test_output_path(self):
        def run(**options):
            return predict(
                M,
                prompt=32,
                output=4,
                token_slo={},
                experiment={"output_path": options},
            )

        baseline = predict(M, prompt=32, output=4)
        self.assertAlmostEqual(run(sample=False).ttft_ms, baseline.ttft_ms)
        x = run(
            rtt_ms=2, tokenize_tps=32000, detokenize_tps=1000, top_k=16, stream_tokens=2
        )
        self.assertGreater(x.ttft_ms, 5)
        self.assertEqual(x.decode_intervals[0], 0)
        self.assertAlmostEqual(
            x.output_tps, 4000 / x.extensions["output_path"]["visible_ms"][-1]
        )

    def test_speculation(self):
        def run(a, **kw):
            return predict(
                M,
                prompt=32,
                output=9,
                experiment={"speculation": dict(k=3, acceptance=a, **kw)},
            )

        self.assertEqual(run(0).extensions["speculation"]["rounds"], 8)
        self.assertEqual(run(1).extensions["speculation"]["rounds"], 2)
        x = run(0.5, heads=2, tree=[2, 3, 4], accepted=[3, 0, 3]).extensions[
            "speculation"
        ]
        self.assertEqual(x["committed"], 8)
        self.assertEqual(x["remaining_temporary_rows"], 0)
        self.assertEqual(
            sum(v["submitted"] - v["accepted"] for v in x["trace"]), x["discarded"]
        )
        r = run([0.8, 0.6, 0.2])
        self.assertAlmostEqual(sum(r.decode_intervals), r.tpot_ms * 8)

    def test_architecture(self):
        for name in ["deepseek-v32", "qwen3.8-27b"]:
            m = Model.from_hf("examples/models/" + name)
            r = predict(m, prompt=32, output=2, experiment={"architecture": {}})
            self.assertEqual(len(r.extensions["architecture"]["layers"]), m.layers)
        spec = [{"attention": "gqa", "ffn": "dense"}] * 2
        r = predict(M, output=2, experiment={"architecture": {"layers": spec}})
        self.assertEqual(r.stage_parameters, predict(M).stage_parameters)
        spec[0] = {
            "attention": "gdn",
            "ffn": "moe",
            "geometry": {
                "key_heads": 2,
                "value_heads": 2,
                "key_dim": 16,
                "value_dim": 16,
                "conv_kernel": 4,
            },
            "experts": {"experts": 4, "top": 2, "expert_dim": 128},
        }
        x = predict(M, output=2, experiment={"architecture": {"layers": spec}})
        self.assertIn("router", x.extensions["architecture"]["layers"][0]["weights"])
        self.assertNotEqual(r.peak.weights, x.peak.weights)
        with self.assertRaises(ValueError):
            predict(
                M,
                experiment={
                    "architecture": {
                        "layers": [{"attention": "other", "ffn": "dense"}] * 2
                    }
                },
            )

    def test_multimodal(self):
        def run(**kw):
            return predict(
                M, Plan(batch=2), prompt=8, output=3, experiment={"multimodal": kw}
            )

        self.assertEqual(
            run().ttft_ms, predict(M, Plan(batch=2), prompt=8, output=3).ttft_ms
        )
        img = {
            "height": 32,
            "width": 32,
            "patch": 8,
            "hidden": 32,
            "layers": 2,
            "merge": 2,
        }
        t = {"id": "shared", "bytes": 1024}
        x = run(
            vision=img,
            adapters=[{"id": "a", "rank": 8}],
            models=[{"tensors": [t], "cold": True}] * 2,
        )
        info = x.extensions["multimodal"]
        self.assertEqual(info["loaded_bytes"], 1024)
        self.assertEqual(info["inserted_tokens"], 4)
        self.assertGreater(x.peak.cache, run().peak.cache)
        self.assertGreater(x.tpot_ms, run().tpot_ms)

    def test_class_mpc(self):
        from ifsim import Tenant

        def run(prompt, output):
            cfg = TrafficConfig(
                qps=1000,
                arrivals="regular",
                duration_ms=20,
                warmup_ms=0,
                scale_interval_ms=5,
                tenants=[
                    Tenant("A", prompt=prompt, output=output),
                    Tenant("B", prompt=4, output=2),
                ],
                role_pool={
                    "initial": "H",
                    "mpc": {
                        "windows": 3,
                        "season": 1,
                        "prior_qps": 1000,
                        "risk": 0,
                        "class_aware": True,
                        "decode_lag_windows": 1,
                    },
                },
            )
            opts = {
                "traffic": cfg,
                "pd": PDConfig(prefill_device="h100"),
                "prompt": 16,
                "output": 4,
            }
            rows = search(M, 1, batches=[4], holdout_seeds=[2], **opts)
            self.assertEqual(rows[0].metrics["holdout"]["seeds"], [2])
            with self.assertRaises(ValueError):
                search(M, 1, batches=[4], holdout_seeds=[0], **opts)
            return rows[0].metrics["runs"][0]["mpc_decisions"][0]["path"]

        a = run(256, 2)
        b = run(4, 32)
        self.assertEqual(a[0]["incoming_d_ms"], 0)
        self.assertGreater(a[0]["incoming_p_ms"], b[0]["incoming_p_ms"])
        self.assertGreater(b[1]["incoming_d_ms"], a[1]["incoming_d_ms"])

    def test_frontier(self):
        opts = {"prompt": 32, "output": 4, "batches": [1, 2, 4]}
        rows = search(
            M,
            1,
            **opts,
            frontier={
                "watts": 500,
                "hourly": 3,
                "only": False,
                "cases": {"long": {"prompt": 128}},
            },
        )
        self.assertEqual(len(rows), 3)
        for r in rows:
            info = r.extensions["frontier"]
            self.assertGreater(info["delta"]["long"]["latency_ms"], 0)
            self.assertAlmostEqual(
                info["samples"]["base"]["joules"],
                info["samples"]["base"]["card_ms"] * 0.5,
            )
        r = search(M, 1, **opts, frontier={})[0]
        self.assertNotIn("joules", r.extensions["frontier"]["ranges"])
        self.assertTrue(r.extensions["frontier"]["pareto"])
        self.assertEqual(
            search(
                M,
                1,
                **opts,
                max_ttft_ms=0.05,
                frontier={
                    "cases": {"slow": {"experiment": {"output_path": {"queue_ms": 10}}}}
                },
            ),
            [],
        )

    def test_composition(self):
        from ifsim import analyze

        full = analyze(
            M, output=4, token_slo={}, experiment={"output_path": {"stream_tokens": 8}}
        )
        self.assertEqual(full["prediction"]["tpot_ms"], 0)
        self.assertEqual(full["prediction"]["extensions"]["tokens"]["max_itl_ms"], 0)
        with self.assertRaisesRegex(ValueError, "replaced twice"):
            predict(
                M,
                experiment={
                    "graph": {"prefill": [{"id": "qkv", "operator": "qkv"}]},
                    "network": {"links": {}, "flows": [], "replace_ops": ["qkv"]},
                },
            )
        rows = search(
            M,
            2,
            batches=[1, 4],
            output=4,
            pp_sizes=[2],
            experiment={"pipeline": {"batches": [1, 3]}},
        )
        self.assertEqual([r.plan.batch for r in rows], [4])
        log = []
        self.assertEqual(
            search(
                M,
                1,
                batches=[1],
                candidate_log=log,
                output=3,
                token_slo={"max_itl_ms": 1e-8},
            ),
            [],
        )
        self.assertEqual(log[0]["reason"], "token_slo")

    def test_paired_seeds(self):
        cfg = TrafficConfig(
            qps=1000,
            seeds=(3, 5),
            arrivals="regular",
            duration_ms=20,
            warmup_ms=0,
            slo_scope="per_seed",
        )
        opts = {
            "prompt": 32,
            "output": 3,
            "traffic": cfg,
            "token_slo": {"max_itl_ms": 1.0},
            "batches": [4],
        }
        r = search(M, 1, frontier={"watts": 400}, holdout_seeds=[7], **opts)[0]
        self.assertEqual(set(r.metrics["tokens"]["by_seed"]), {"3", "5"})
        self.assertEqual(r.metrics["holdout"]["seeds"], [7])

    def test_continuous_pipeline(self):
        p = Plan(batch=3, pp=2, tp=2)
        requests = [Request(str(i), 8, 3, 0.0001 if i == 2 else 0) for i in range(3)]

        def run(size):
            return predict(
                M,
                p,
                requests=requests,
                experiment={"pipeline": {"microbatch_size": size}},
                token_slo={},
            )

        result = run(1)
        first, second = result.timeline[:2]
        self.assertLess(first["ms"], first["pipeline"]["serial_ms"])
        self.assertEqual(len(second["pipeline"]["groups"]), 3)
        self.assertEqual(result.metrics["tokens"]["intervals"], 6)
        self.assertAlmostEqual(
            run(3).elapsed_ms, predict(M, p, requests=requests).elapsed_ms
        )
        with self.assertRaises(ValueError):
            run(0)

    def test_dynamic_graph(self):
        dag = {
            "graph": {
                "prefill": [{"id": "a", "ms": 1}, {"id": "b", "ms": 2}],
                "decode": [{"id": "a", "ms": 1}],
            }
        }
        for opt in [
            {"requests": [Request("a", 8, 3)]},
            {"pd": PDConfig(prefill_device="h100", trace=True)},
            {
                "traffic": TrafficConfig(
                    qps=100, duration_ms=10, warmup_ms=0, arrivals="regular"
                )
            },
        ]:

            def run(exp, opt=opt):
                return predict(M, prompt=8, output=3, experiment=exp, **opt)

            x, y = run(None), run(dag)
            self.assertAlmostEqual(
                y.requests[0]["token_ms"][-1] - x.requests[0]["token_ms"][-1], 4
            )
        self.assertTrue(
            search(M, 1, batches=[1], requests=[Request("a", 8, 3)], experiment=dag)
        )

    def test_ep_micro_release(self):
        m = replace(M, experts=4, top=1, expert_dim=64)
        req = [Request(str(i), 8, 2) for i in range(5)]
        r = predict(
            m,
            Plan(batch=3, ep=2, pp=2),
            requests=req,
            experiment={"pipeline": {"microbatch_size": 1}},
            cuda={"cuda_graph": True},
        )
        a = r.timeline[0]
        self.assertGreater(len(a["pipeline"]["expert_groups"]), 1)
        self.assertLess(min(x["token_ms"][0] for x in r.requests), a["end_ms"])
        self.assertAlmostEqual(max(x["token_ms"][0] for x in r.requests), a["end_ms"])
        self.assertEqual(r.metrics["ep"]["assignments"], 5 * 9 * 2)
        self.assertTrue(all(x["token_ms"][1] > x["token_ms"][0] for x in r.requests))

    def test_spec_pipeline(self):
        p = Plan(batch=3, pp=2)

        def run(batches, a, n=8):
            exp = {"speculation": {"k": 2, "acceptance": a, "rollback_us": 3}}
            if batches:
                exp["pipeline"] = {"batches": batches}
            return predict(M, p, prompt=8, output=n, experiment=exp, token_slo={})

        for a in (0, 0.6, 1):
            self.assertAlmostEqual(run(None, a).tpot_ms, run([3], a).tpot_ms)
            x = run([1, 2], a)
            flow = x.extensions["pipeline"]
            self.assertEqual(x.extensions["tokens"]["intervals"], 21)
            self.assertAlmostEqual(flow["ms"], x.ttft_ms + 7 * x.tpot_ms)
            self.assertEqual(
                len(x.extensions["speculation"]["verify_flows"][2]["events"]), 4
            )
            self.assertLess(flow["token_ms"][0][0], flow["token_ms"][1][0])
        self.assertIsNone(run([1, 2], 1, 1).tpot_ms)

    def test_architecture_stages(self):
        layers = [{"attention": "gqa", "ffn": "dense"}] * 2
        opts = {
            "prompt": 32,
            "output": 4,
            "prefill_chunk_size": 8,
            "quant": "nvfp4",
            "device": DEVICES["b200"],
            "kv_dtype": "fp8",
            "exact_decode": True,
        }
        p = Plan(pp=2, tp=2)
        base = predict(M, p, **opts)
        exp = {"architecture": {"layers": layers}}
        other = predict(M, p, experiment=exp, **opts)
        self.assertEqual(base.stages, other.stages)
        self.assertAlmostEqual(base.ttft_ms, other.ttft_ms)
        self.assertAlmostEqual(base.tpot_ms, other.tpot_ms)
        layers[1] = {
            "attention": "gqa",
            "ffn": "moe",
            "experts": {"top": 1, "experts": 4, "expert_dim": 128},
        }
        r = predict(M, replace(p, ep=2), experiment=exp, **opts)
        info = r.extensions["architecture"]["layers"]
        self.assertEqual([x["stage"] for x in info], [0, 1])
        self.assertTrue(info[1]["storage"]["scales"])
        self.assertGreater(r.prefill_ms["dispatch"], 0)
        self.assertEqual(len(r.chunk_report), 4)
        self.assertTrue(
            search(
                M,
                8,
                batches=[1],
                experiment=exp,
                pp_sizes=[2],
                ep_sizes=[2],
                tp_sizes=[2],
                **opts,
            )
        )

    def test_assumption_inputs(self):
        trace = {
            "history": [[1, 2, 3, 4], [1, 2, 5, 6]],
            "current": [1, 2, 3, 4, 5, 6],
            "capacity": 2,
        }
        pair = {"target": [0.25, 0.75], "draft": [0.75, 0.25]}
        exp = {
            "assumptions": {"cache": trace, "distributions": [pair, pair]},
            "speculation": {"k": 2},
            "pipeline": {"batches": [1, 1]},
        }
        opts = {"prompt": 6, "output": 7, "block": 2, "experiment": exp}
        p = Plan(batch=2, pp=2)
        r = predict(M, p, **opts)
        a = r.extensions["assumptions"]
        self.assertEqual(a["cache"]["cached_tokens"], 2)
        self.assertEqual(a["acceptance"], [0.5, 0.5])
        self.assertNotIn("acceptance", exp["speculation"])
        self.assertAlmostEqual(
            r.ttft_ms,
            predict(
                M,
                p,
                prompt=6,
                output=7,
                block=2,
                cached_tokens=2,
                experiment={
                    "speculation": {"k": 2, "acceptance": 0.5},
                    "pipeline": {"batches": [1, 1]},
                },
            ).ttft_ms,
        )
        for capacity, expected in [(0, 0), (3, 4)]:
            trace["capacity"] = capacity
            self.assertEqual(
                predict(M, p, **opts).extensions["assumptions"]["cache"][
                    "cached_tokens"
                ],
                expected,
            )
        pair["target"] = [0.2, 0.1]
        with self.assertRaises(ValueError):
            predict(M, p, **opts)

    def test_energy_envelope(self):
        rows = search(
            M,
            1,
            batches=[1, 2],
            frontier={
                "watts": [100, 400],
                "cases": {"long": {"prompt": 256}},
                "only": False,
            },
            prompt=64,
        )
        for r in rows:
            x = r.extensions["frontier"]
            self.assertAlmostEqual(
                x["ranges"]["joules"][0], 100 * x["joules_per_watt"][0]
            )
            self.assertAlmostEqual(
                x["ranges"]["joules"][1], 400 * x["joules_per_watt"][1]
            )
        with self.assertRaises(ValueError):
            search(M, 1, frontier={"watts": [400, 100]})

    def test_streaming_feedback(self):
        cfg = {"pipeline": {"streaming": True, "microbatch_size": 1}}
        req = [Request("a", 12, 3), Request("b", 12, 2, 1e-6), Request("c", 6, 1, 2e-6)]
        opts = {
            "requests": req,
            "experiment": cfg,
            "prefill_chunk_size": 6,
            "target_ttft_ms": 1,
            "target_tpot_ms": 1,
        }
        r = predict(M, Plan(pp=2, batch=2), **opts)
        self.assertLess(r.timeline[1]["start_ms"], r.timeline[0]["end_ms"])
        self.assertGreaterEqual(r.timeline[1]["start_ms"], 1e-6)
        self.assertEqual(r.timeline[1]["lanes"][0]["id"], "b")
        last = {}
        stages = [0, 0]
        for x in r.timeline:
            for e in x["pipeline"]["events"]:
                self.assertGreaterEqual(e["start_ms"], stages[e["stage"]])
                stages[e["stage"]] = e["end_ms"]
            for lane in x["lanes"]:
                self.assertGreaterEqual(x["start_ms"], last.get(lane["id"], 0))
                last[lane["id"]] = x["end_ms"]
        self.assertEqual([len(x["token_ms"]) for x in r.requests], [3, 2, 1])
        self.assertTrue(search(M, 2, batches=[2], pp_sizes=[2], **opts))
        self.assertFalse(
            search(M, 2, batches=[2], pp_sizes=[2], max_cache_pages=1, **opts)
        )
        single = {"requests": req[:1]}
        self.assertAlmostEqual(
            predict(M, Plan(pp=2), **single).elapsed_ms,
            predict(M, Plan(pp=2), experiment=cfg, **single).elapsed_ms,
        )
        x = predict(
            replace(M, experts=4, top=1, expert_dim=64),
            Plan(pp=2, ep=2, batch=2),
            cuda={"cuda_graph": True, "graph_pool": "private"},
            **opts,
        )
        self.assertTrue(x.metrics["cuda"]["captures"])

    def test_independent_paths(self):
        def run(paths, n=8, **kw):
            return predict(
                M,
                Plan(pp=2, batch=3),
                prompt=8,
                output=n,
                token_slo={},
                experiment={
                    "pipeline": {"batches": [1, 2]},
                    "speculation": {"k": 2, "paths": paths, **kw},
                },
            )

        x = run([{"acceptance": 0}, {"acceptance": 1}])
        spec = x.extensions["speculation"]
        self.assertEqual(spec["rounds"], [7, 3])
        self.assertEqual(spec["committed"], [7, 7])
        self.assertEqual(x.extensions["tokens"]["intervals"], 21)
        flow = x.extensions["pipeline"]
        self.assertLess(flow["token_ms"][1][-1], flow["token_ms"][0][-1])
        self.assertAlmostEqual(x.ttft_ms + 7 * x.tpot_ms, flow["ms"])
        self.assertAlmostEqual(24000 / flow["ms"], x.output_tps)
        for i, rows in enumerate(spec["paths"]):
            self.assertEqual(sum(v["committed"] for v in rows), 7)
            self.assertTrue(
                all(v["submitted"] == v["released"] + v["accepted"] for v in rows)
            )
        paths = [{"accepted": [1, 2, 1]}, {"acceptance": [0.7, 0.4]}]
        self.assertEqual(run(paths, heads=2).extensions, run(paths, heads=2).extensions)
        self.assertIsNone(run(paths, 1).tpot_ms)
        with self.assertRaises(ValueError):
            run([{"accepted": []}, {"acceptance": 1}])

    def test_layers_context(self):
        exp = {"architecture": {"layers": [{"attention": "gqa", "ffn": "dense"}] * 2}}
        opts = {
            "prompt": 128,
            "output": 5,
            "prefill_chunk_size": 64,
            "exact_decode": True,
        }
        for p in [Plan(cp=2), Plan(pp=2, tp=4, dcp=2, pcp=2)]:
            a = predict(M, p, **opts)
            b = predict(M, p, experiment=exp, **opts)
            self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
            self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)
            self.assertEqual(a.stages, b.stages)
            self.assertEqual(
                b.extensions["architecture"]["layers"][0]["kv_ranks"], p.kv_ranks
            )
        layers = [
            {
                "attention": "gdn",
                "ffn": "dense",
                "geometry": {
                    "key_heads": 2,
                    "value_heads": 2,
                    "key_dim": 16,
                    "value_dim": 16,
                    "conv_kernel": 4,
                },
            },
            {"attention": "gqa", "ffn": "dense"},
        ]
        x = predict(
            M,
            Plan(cp=2),
            experiment={"architecture": {"layers": layers}},
            cp_algorithm="handoff",
            **opts,
        )
        self.assertGreater(x.prefill_ms["gdn_handoff"], 0)
        self.assertTrue(search(M, 2, batches=[1], cp_sizes=[2], experiment=exp, **opts))

    def test_dsa_layer_pagetable(self):
        m = replace(Model.from_hf("examples/models/deepseek-v32"), layers=4)
        p = Plan(cp=2, pp=2)
        opts = {
            "prompt": 32,
            "output": 4,
            "attention_backend": "split_kv",
            "kv_splits": 2,
        }
        a = predict(m, p, experiment={"architecture": {}}, **opts)
        layers = a.extensions["architecture"]["layers"]
        b = predict(m, p, experiment={"architecture": {"layers": layers}}, **opts)
        self.assertEqual(a.stages, b.stages)
        self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)

    def test_layer_grouped(self):
        p = Plan(pp=2, ep=2, cp=2)
        opts = {
            "prompt": 32,
            "output": 4,
            "prefill_chunk_size": 16,
            "moe": {},
            "device": DEVICES["b200"],
            "quant": "nvfp4",
        }
        m = replace(M, experts=4, top=1, expert_dim=64)
        a = predict(m, p, experiment={"architecture": {}}, **opts)
        layers = a.extensions["architecture"]["layers"]
        exp = {"architecture": {"layers": layers}}
        b = predict(m, p, experiment=exp, **opts)
        self.assertEqual(a.stages, b.stages)
        self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
        self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)
        layers[0]["experts"] = {"experts": 4, "top": 1, "expert_dim": 64}
        layers[1]["experts"] = {"experts": 8, "top": 2, "expert_dim": 128}
        c = predict(M, p, experiment=exp, **opts)
        info = c.extensions["architecture"]["layers"]
        self.assertGreater(
            info[1]["expert_workspace_bytes"], info[0]["expert_workspace_bytes"]
        )
        self.assertEqual(c.prefill_work["moe_assignments"], 192)
        for i, layer in enumerate(info, 1):
            self.assertEqual(len(layer["expert_chunks"]), 2)
            for chunk in layer["expert_chunks"]:
                self.assertEqual(sum(chunk["rank_rows"]), 32 * i)
        self.assertTrue(
            search(
                M,
                8,
                pp_sizes=[2],
                ep_sizes=[2],
                cp_sizes=[2],
                batches=[1],
                experiment=exp,
                **opts,
            )
        )

    def test_custom_graph_joint(self):
        p = Plan(cp=2, pp=2, ep=2)
        layers = [
            {"attention": "gqa", "ffn": "dense"},
            {
                "attention": "gqa",
                "ffn": "moe",
                "experts": {"experts": 4, "top": 2, "expert_dim": 256},
            },
        ]
        opts = {
            "experiment": {"architecture": {"layers": layers}},
            "prompt": 48,
            "output": 6,
            "exact_decode": True,
            "moe": {},
            "prefill_chunk_size": 16,
            "quant": "nvfp4",
            "device": DEVICES["b200"],
            "attention_backend": "split_kv",
            "kv_splits": 2,
        }

        def run(pool):
            return predict(
                M,
                p,
                **opts,
                cuda={"cuda_graph": True, "graph_pool": pool, "graph_extra_bytes": 37},
            )

        a, b, c = run("private"), run("shared"), run("off")
        self.assertEqual(a.stage_parameters, b.stage_parameters)
        self.assertAlmostEqual(a.tpot_ms, c.tpot_ms)
        for idx, s in enumerate(a.stages):
            self.assertEqual(s.cache, c.stages[idx].cache)
            self.assertEqual(s.activation, 0)
            self.assertGreater(s.graph_pool, b.stages[idx].graph_pool)
            self.assertEqual(
                s.graph_pool, a.execution["cuda_totals"]["pool_bytes_by_stage"][idx]
            )
        subs = a.execution["submissions"]
        self.assertEqual(subs[-1]["pool_by_stage"], subs[-2]["pool_by_stage"])
        self.assertNotEqual(*subs[0]["workspace_by_stage"])
        self.assertTrue(
            search(
                M,
                8,
                batches=[1],
                pp_sizes=[2],
                cp_sizes=[2],
                ep_sizes=[2],
                cuda={"cuda_graph": True, "graph_pool": "private"},
                **opts,
            )
        )

        for deficit in (0, 1):
            opts["device"] = replace(
                DEVICES["b200"], gib=(a.peak.total - deficit) / 2**30
            )
            result = search(
                M,
                8,
                batches=[1],
                pp_sizes=[2],
                ep_sizes=[2],
                cp_sizes=[2],
                cuda={
                    "cuda_graph": True,
                    "graph_pool": "private",
                    "graph_extra_bytes": 37,
                },
                **opts,
            )
            self.assertEqual(bool(result), deficit == 0)

    def test_streaming_closed_loop(self):
        req = [Request(str(i), 16, 3) for i in range(6)]
        cfg = {"pipeline": {"streaming": True, "microbatch_size": 1}}
        r = predict(
            M, Plan(pp=2, batch=2), requests=req, closed_loop=True, experiment=cfg
        )
        self.assertAlmostEqual(
            r.requests[2]["arrival_ms"], r.requests[0]["completion_ms"]
        )
        self.assertGreater(r.metrics["pipeline"]["max_inflight"], 1)
        self.assertTrue(
            all(
                v <= r.elapsed_ms + 1e-9 for v in r.metrics["pipeline"]["stage_busy_ms"]
            )
        )
        self.assertTrue(all(x["completion_ms"] > x["arrival_ms"] for x in r.requests))

    def test_qwen_layer_pool(self):
        m = Model.from_hf("examples/models/qwen3.8-27b")
        p = Plan(pp=2, cp=2)
        opts = {
            "device": DEVICES["b200"],
            "prompt": 128,
            "output": 4,
            "prefill_chunk_size": 64,
            "cuda": {"cuda_graph": True, "graph_pool": "private"},
            "cp_algorithm": "handoff",
            "quant": "nvfp4",
            "exact_decode": True,
        }
        a = predict(m, p, experiment={"architecture": {}}, **opts)
        x = predict(
            m,
            p,
            experiment={
                "architecture": {"layers": a.extensions["architecture"]["layers"]}
            },
            **opts,
        )
        self.assertAlmostEqual(x.ttft_ms, a.ttft_ms)
        self.assertAlmostEqual(x.tpot_ms, a.tpot_ms)
        for old, new in zip(a.stages, x.stages):
            self.assertEqual((old.weights, old.cache), (new.weights, new.cache))
            self.assertLessEqual(new.graph_pool, old.graph_pool)
        for i, stage in enumerate(x.stages):
            self.assertEqual(
                stage.graph_pool,
                sum(
                    256 * ((item["workspace_by_stage"][i] + 255) // 256)
                    for item in x.execution["submissions"]
                    if item["captured"]
                ),
            )

    def test_streaming_forecast_layout(self):
        opts = {
            "experiment": {"pipeline": {"microbatch_size": 1, "streaming": True}},
            "cp_algorithm": "auto",
            "cp_chunk_sizes": [4, 8],
            "serving": {"estimator": "online", "initial_output": 2},
            "cuda": {"cuda_graph": True, "graph_pool": "private"},
        }

        def run(n):
            return predict(
                M,
                Plan(cp=2, pp=2, batch=2),
                requests=[Request("a", 12, n), Request("b", 8, 1)],
                **opts,
            )

        x, y = run(5), run(7)
        self.assertEqual(x.timeline[0], y.timeline[0])
        self.assertEqual(x.timeline[0]["predicted_outputs"]["a"], 2)
        self.assertTrue(any(r["history_count"] for r in x.timeline))
        self.assertGreater(x.metrics["forecast"]["underpredicted"], 0)
        for r in x.timeline:
            trials = r["chunk_decision"]["trials"]
            self.assertEqual(
                r["cp_layout"], min(trials, key=lambda a: a["ms_per_token"])["layout"]
            )
        self.assertEqual(sum(x.metrics["cp_layout_rounds"].values()), len(x.timeline))

    def test_streaming_preemption(self):
        req = [Request("a", 8, 4), Request("b", 8, 4)]
        opts = {
            "requests": req,
            "experiment": {"pipeline": {"streaming": True, "microbatch_size": 2}},
            "serving": {"estimator": "fixed", "initial_output": 1},
            "max_cache_pages": 16,
            "cp_algorithm": "auto",
            "prefill_chunk_size": 4,
        }
        x = predict(M, Plan(pp=2, cp=2, batch=2), **dict(opts, max_cache_pages=8))
        self.assertGreater(x.preemptions, 0)
        self.assertGreater(x.recomputed_tokens, 0)
        self.assertTrue(all(r["reserved"][0] <= 8 for r in x.timeline))
        self.assertEqual([len(r["token_ms"]) for r in x.requests], [4, 4])
        req[1] = Request("b", 8, 1, 1e-6, priority=2)
        y = predict(M, Plan(pp=2, cp=2), scheduling_policy="priority", **opts)
        self.assertEqual(y.requests[0]["preemptions"], 1)
        self.assertLess(y.requests[1]["completion_ms"], y.requests[0]["completion_ms"])
        self.assertGreaterEqual(y.timeline[1]["start_ms"], y.timeline[0]["end_ms"])

    def test_streaming_migration(self):
        opts = {
            "requests": [Request("a", 8, 5), Request("b", 8, 1), Request("c", 8, 6)],
            "cp_algorithm": "auto",
            "cp_chunk_sizes": [4, 8],
            "experiment": {"pipeline": {"microbatch_size": 1, "streaming": True}},
            "ep_policy": "round_robin",
        }
        for axis in ("dp", "ep"):
            m = replace(M, experts=4, top=1, expert_dim=64) if axis == "ep" else M
            p = Plan(pp=2, batch=2, cp=2, **{axis: 2})
            key = "dp_migration" if axis == "dp" else "migration"
            cfg = {
                "estimator": "fixed",
                "initial_output": 5,
                key: "balance",
                "startup_us": 1,
            }
            r = predict(m, p, **opts, serving=cfg)
            copies = r.metrics["pipeline"]["copies"]
            self.assertTrue(copies)
            self.assertEqual(len(copies), sum(j["migrations"] for j in r.requests))
            for e in copies:
                self.assertGreater(e["bytes"], 0)
                self.assertEqual(sum(e["stage_total_bytes"]), e["bytes"])
                for step in r.timeline:
                    if e["id"] in [x["id"] for x in step["lanes"]]:
                        self.assertTrue(
                            step["end_ms"] <= e["start_ms"]
                            or step["start_ms"] >= e["end_ms"]
                        )
            y = predict(
                m, p, **opts, serving={**cfg, key: "cost_aware", "min_gain_ms": 100}
            )
            self.assertFalse(y.metrics["pipeline"]["copies"])

    def test_request_paths(self):
        def run(paths, batches):
            return predict(
                M,
                Plan(pp=2, batch=3),
                prompt=8,
                output=8,
                token_slo={},
                experiment={
                    "pipeline": {"batches": batches},
                    "speculation": {"k": 2, "request_paths": paths},
                },
            )

        paths = [{"acceptance": 0}, {"acceptance": 1}, {"accepted": [1, 2, 1]}]
        r = run(paths, [2, 1])
        s = r.extensions["speculation"]
        flow = r.extensions["pipeline"]
        self.assertEqual(s["rounds"], [7, 3, 3])
        self.assertEqual(r.extensions["tokens"]["intervals"], 21)
        self.assertEqual(flow["token_ms"][0][1], flow["token_ms"][1][1])
        self.assertLess(flow["token_ms"][1][-1], flow["token_ms"][0][-1])
        self.assertEqual(
            len(
                [
                    e
                    for e in flow["events"]
                    if e["phase"] == "verify" and not e["micro"] and not e["stage"]
                ]
            ),
            7,
        )
        self.assertAlmostEqual(r.output_tps * flow["ms"], 24000)
        self.assertEqual(run(paths, [3]).extensions["speculation"]["rounds"], [7, 3, 3])
        self.assertTrue(
            search(
                M,
                1,
                batches=[3],
                prompt=8,
                output=8,
                experiment={"speculation": {"k": 2, "request_paths": paths}},
            )
        )

    def test_dynamic_layers(self):
        opts = {
            "requests": [Request("a", 16, 3), Request("b", 8, 4)],
            "prefill_chunk_size": 8,
        }
        exp = {"architecture": {"layers": [{"attention": "gqa", "ffn": "dense"}] * 2}}
        p = Plan(pp=2, cp=2, batch=2)
        a, b = predict(M, p, **opts), predict(M, p, experiment=exp, **opts)
        self.assertAlmostEqual(a.elapsed_ms, b.elapsed_ms)
        self.assertEqual(a.peak_bytes, b.peak_bytes)
        exp["architecture"]["layers"][1] = {
            "attention": "gqa",
            "ffn": "moe",
            "experts": {"experts": 4, "top": 2, "expert_dim": 128},
        }
        exp["pipeline"] = {"microbatch_size": 1, "streaming": True}
        opts.update(
            experiment=exp,
            cp_algorithm="auto",
            cuda={"cuda_graph": True, "graph_pool": "private"},
        )
        x = predict(M, replace(p, ep=2), **opts)
        self.assertEqual(x.metrics["ep"]["assignments"], (16 + 2 + 8 + 3) * 2)
        self.assertEqual(len(x.metrics["architecture"]["layers"]), 2)
        self.assertTrue(
            search(M, 8, batches=[2], cp_sizes=[2], pp_sizes=[2], ep_sizes=[2], **opts)
        )

    def test_background_layers(self):
        ex = {"architecture": {"layers": [{"attention": "gqa", "ffn": "dense"}] * 2}}
        opts = {
            "prompt": 32,
            "output": 5,
            "prefill_chunk_size": 8,
            "decode_batch": 3,
            "decode_history": 64,
            "exact_decode": True,
            "attention_backend": "paged",
            "block": 4,
        }
        for steps in (2, 6):
            p = Plan(batch=2, pp=2)
            x = predict(M, p, **opts, decode_steps=steps)
            y = predict(M, p, experiment=ex, **opts, decode_steps=steps)
            self.assertEqual(x.stages, y.stages)
            self.assertAlmostEqual(x.combined_output_tps, y.combined_output_tps)
            self.assertEqual(y.background_tokens, 3 * steps)
            rows = y.extensions["architecture"]["layers"][0]["mixed_chunks"]
            self.assertEqual(
                [a["background_rows"] for a in rows],
                [3 if i < steps else 0 for i in range(4)],
            )
        m = Model.from_hf("examples/models/qwen3.8-27b")
        a = predict(m, experiment={"architecture": {}}, **opts, decode_steps=2)
        b = predict(
            m,
            experiment={
                "architecture": {"layers": a.extensions["architecture"]["layers"]}
            },
            **opts,
            decode_steps=2,
        )
        self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
        self.assertEqual(a.peak.cache, b.peak.cache)

    def test_layer_import(self):
        layers = [
            {"attention": "gqa", "ffn": "dense"},
            {
                "attention": "gdn",
                "ffn": "dense",
                "geometry": {
                    "key_heads": 2,
                    "value_heads": 2,
                    "key_dim": 16,
                    "value_dim": 16,
                    "conv_kernel": 4,
                },
            },
        ]
        exp = {"architecture": {"layers": layers}}
        opts = {
            "experiment": exp,
            "kv_source": Plan(tp=2),
            "cached_tokens": 8,
            "block": 4,
            "attention_backend": "paged",
        }
        p = Plan(pp=2, cp=2, batch=2)
        x = predict(
            M, p, prompt=16, output=4, decode_batch=2, decode_history=12, **opts
        )
        bill = x.execution["reshard"]
        self.assertEqual(bill["kv_bytes"], 2 * 8 * 2 * 2 * 16 * 2)
        self.assertEqual(bill["state_bytes"], 2 * 2 * (4 * 2 * 16 * 16 + 2 * 4 * 96))
        self.assertEqual(bill["bytes"], sum(f["bytes"] for f in bill["flows"]))
        req = [Request("a", 16, 4), Request("b", 12, 3)]
        a = predict(M, p, requests=req, **opts)
        self.assertEqual(a.metrics["reshard"]["bytes"], bill["bytes"])
        exp["pipeline"] = {"microbatch_size": 1, "streaming": True}
        b = predict(M, p, requests=req, **opts)
        self.assertEqual(b.metrics["reshard"]["bytes"], bill["bytes"])
        self.assertEqual(b.metrics["reshard"]["requests"], 2)
        self.assertTrue(
            search(M, 4, pp_sizes=[2], cp_sizes=[2], batches=[2], requests=req, **opts)
        )

    def test_background_trace_import(self):
        layers = [{"attention": "gqa", "ffn": "dense"}] * 2
        exp = {"architecture": {"layers": layers}}
        opts = {
            "experiment": exp,
            "kv_source": Plan(tp=2),
            "cached_tokens": 4,
            "block": 2,
            "decode_batch": 2,
            "decode_history": 8,
            "decode_steps": 2,
            "max_num_batched_tokens": 6,
            "requests": [Request("a", 12, 5), Request("b", 10, 3)],
        }
        p = Plan(pp=2, cp=2, batch=2)
        for streaming in (False, True):
            if streaming:
                exp["pipeline"] = {"microbatch_size": 1, "streaming": True}
            r = predict(M, p, **opts)
            self.assertEqual(r.metrics["background"]["tokens"], 4)
            self.assertIsNotNone(r.mixed_max_ms)
            self.assertEqual(r.metrics["reshard"]["requests"], 2)
            self.assertTrue(all(x["tokens"] <= 6 for x in r.timeline))
            active = [x for x in r.timeline if x.get("background", {}).get("rows")]
            self.assertEqual([x["background"]["history"] for x in active], [8, 9])
            self.assertGreaterEqual(active[1]["start_ms"], active[0]["end_ms"])
            self.assertAlmostEqual(
                r.metrics["background"]["combined_output_tps"], 12000 / r.elapsed_ms
            )
            self.assertTrue(
                search(M, 4, batches=[2], pp_sizes=[2], cp_sizes=[2], **opts)
            )

    def test_joint_trace(self):
        import contextlib
        import io
        import runpy
        from pathlib import Path

        with contextlib.redirect_stdout(io.StringIO()):
            x = runpy.run_path(
                str(
                    Path(__file__).resolve().parents[1]
                    / "examples"
                    / "serving"
                    / "streaming_joint.py"
                )
            )["r"]
        self.assertEqual(x.metrics["background"]["tokens"], 6)
        self.assertEqual(x.preemptions, 2)
        self.assertEqual(x.recomputed_tokens, 10)
        self.assertEqual(x.metrics["reshard"]["requests"], 7)
        self.assertEqual(x.metrics["migration"]["count"], 2)
        self.assertEqual(sum(len(a["token_ms"]) for a in x.requests), 19)
        events = [r["reshard"] for r in x.timeline if "reshard" in r] + x.metrics[
            "pipeline"
        ]["copies"]
        events.sort(key=lambda v: v["start_ms"])
        self.assertTrue(
            all(a["end_ms"] <= b["start_ms"] for a, b in itertools.pairwise(events))
        )
        self.assertTrue(all(max(row["reserved"]) <= 14 for row in x.timeline))

    def test_parallel_dma(self):
        opts = {
            "requests": [Request(str(i), 12, 2) for i in range(3)],
            "cached_tokens": 4,
            "kv_source": Plan(),
            "experiment": {"pipeline": {"streaming": True, "microbatch_size": 1}},
        }
        for n, s, peak in [(2, 2, 2), (1, 2, 1), (2, 1, 1)]:
            x = predict(
                M, Plan(dp=3, pp=2), cuda={"dma_engines": n, "copy_streams": s}, **opts
            )
            report = x.metrics["pipeline"]["dma"]
            self.assertEqual(report["peak_dma"], peak)
            self.assertEqual(report["operations"], 3)
            self.assertGreater(report["engine_wait_ms"] + report["stream_wait_ms"], 0)
            self.assertEqual(x.metrics["reshard"]["bytes"], 3 * 4 * 2 * 2 * 16 * 2 * 2)

    def test_multi_migration(self):
        req = [Request(str(i), 8, 10 if i % 2 == 0 else 1) for i in range(8)]
        cfg = {
            "max_inflight": 2,
            "dp_migration": "balance",
            "copy_overlap": 1,
            "startup_us": 1,
        }
        r = predict(
            M,
            Plan(dp=2, pp=2, batch=4),
            requests=req,
            experiment={"pipeline": {"streaming": True, "microbatch_size": 4}},
            serving=cfg,
            cuda={"copy_streams": 2, "dma_engines": 2},
        )
        self.assertEqual(r.metrics["dp"]["peak_dma"], 2)
        self.assertLess(r.metrics["dp"]["copy_wall_ms"], r.metrics["dp"]["copy_ms"])
        self.assertEqual(
            sum(j["migrations"] for j in r.requests), r.metrics["migration"]["count"]
        )

    def test_streaming_resource_limits(self):
        req = [Request(str(i), 8, 10 if i % 2 == 0 else 1) for i in range(8)]
        opts = {
            "requests": req,
            "experiment": {"pipeline": {"streaming": True, "microbatch_size": 4}},
            "serving": {
                "max_inflight": 2,
                "dp_migration": "balance",
                "copy_overlap": 1,
                "contention": "full",
            },
            "cuda": {"copy_streams": 2, "dma_engines": 2},
            "kv_source": Plan(),
            "cached_tokens": 4,
        }
        x = predict(M, Plan(dp=2, pp=2, batch=4), **opts)
        p = x.metrics["pipeline"]
        self.assertGreater(p["dma"]["resource_wait_ms"], 0)
        self.assertGreater(p["compute_stall_ms"], 0)
        records = (
            p["copies"]
            + [r["reshard"] for r in x.timeline if "reshard" in r]
            + [e for r in x.timeline for e in r["pipeline"]["events"]]
        )
        spans = [s for e in records for s in e["segments"]]
        for t in {s["start"] for s in spans}:
            loads = {}
            for s in spans:
                if s["start"] <= t < s["end"]:
                    for k, v in s["load"].items():
                        loads[k] = loads.get(k, 0) + v
            self.assertLessEqual(max(loads.values(), default=0), 1 + 1e-9)
        self.assertTrue(
            search(
                M,
                4,
                batches=[4],
                pp_sizes=[2],
                dp_sizes=[2],
                dma_engine_counts=[1, 2],
                contention_modes=["none", "full"],
                **opts,
            )
        )

    def test_on_demand(self):
        opts = {
            "requests": [Request("a", 8, 5)],
            "max_cache_pages": 6,
            "block": 2,
            "prefill_chunk_size": 4,
            "experiment": {"pipeline": {"microbatch_size": 1, "streaming": True}},
        }
        cfg = {"estimator": "online", "initial_output": 128}
        self.assertFalse(search(M, 2, pp_sizes=[2], batches=[1], serving=cfg, **opts))
        x = predict(M, Plan(pp=2), serving=dict(cfg, kv_lookahead=0), **opts)
        self.assertEqual([r["reserved"][0] for r in x.timeline], [2, 4, 5, 5, 6, 6])
        y = predict(M, Plan(pp=2), serving=dict(cfg, kv_lookahead=8), **opts)
        self.assertEqual(y.timeline[0]["reserved"], [6])
        self.assertAlmostEqual(x.elapsed_ms, y.elapsed_ms)
        self.assertTrue(
            search(
                M,
                2,
                pp_sizes=[2],
                batches=[1],
                serving=dict(cfg, kv_lookahead=1),
                **opts,
            )
        )
        opts["requests"] = [Request("a", 8, 6)]
        self.assertFalse(
            search(
                M,
                2,
                pp_sizes=[2],
                batches=[1],
                serving=dict(cfg, kv_lookahead=0),
                **opts,
            )
        )

    def test_speculation_seeds(self):
        cfg = {"k": 3, "acceptance": 0.6, "seeds": [2, 5, 7, 11, 19]}
        opts = {"experiment": {"speculation": cfg}, "prompt": 8, "output": 12}
        x = predict(M, Plan(batch=2), **opts)
        mc = x.extensions["monte_carlo"]
        self.assertEqual(
            mc, predict(M, Plan(batch=2), **opts).extensions["monte_carlo"]
        )
        self.assertAlmostEqual(x.output_tps, 24000 / mc["stats"]["elapsed_ms"]["mean"])
        self.assertGreater(mc["ci95"]["output_tps"][1], mc["ci95"]["output_tps"][0])
        self.assertFalse(
            search(M, 1, batches=[2], token_slo={"max_itl_ms": 1e-12}, **opts)
        )
        cfg["seeds"] = [2, 2]
        with self.assertRaises(ValueError):
            predict(M, **opts)

    def test_dynamic_speculation(self):
        cfg = {
            "k": 3,
            "heads": 2,
            "request_paths": {"a": {"acceptance": 1}, "b": {"acceptance": 0}},
            "rollback_us": 1,
        }
        opts = {
            "requests": [Request("a", 8, 9), Request("b", 8, 9)],
            "experiment": {"speculation": cfg},
        }
        for pp in (1, 2):
            x = predict(M, Plan(batch=2, pp=pp), **opts)
            paths = x.metrics["speculation"]["paths"]
            self.assertEqual([r["history"] for r in paths["a"]], [8, 12])
            self.assertEqual([r["history"] for r in paths["b"]], list(range(8, 15)))
            self.assertEqual(x.metrics["speculation"]["discarded"], 18)
            self.assertAlmostEqual(sum(r["rollback_ms"] for r in x.timeline), 0.018)
            self.assertEqual(len(x.timeline[0]["draft"]["passes"]), 2)
            self.assertEqual(len(set(x.requests[0]["token_ms"])), 3)
            self.assertEqual(len(set(x.requests[1]["token_ms"])), 9)
            self.assertGreaterEqual(
                x.timeline[1]["start_ms"], x.timeline[0]["draft"]["end_ms"]
            )
            self.assertEqual([l["query"] for l in x.timeline[1]["lanes"]], [4, 4])
        cfg["request_paths"]["a"] = {"accepted": []}
        with self.assertRaisesRegex(ValueError, "exhausted"):
            predict(M, Plan(batch=2), **opts)

    def test_dynamic_speculation_unknown_length(self):
        opts = {
            "requests": [Request("a", 8, 5)],
            "block": 2,
            "max_cache_pages": 6,
            "serving": {"estimator": "online", "initial_output": 128},
            "experiment": {"speculation": {"k": 8, "acceptance": 1}},
        }
        x = predict(M, Plan(pp=2), **opts)
        self.assertEqual(x.metrics["speculation"]["paths"]["a"][0]["rows"], 4)
        self.assertEqual(len(x.requests[0]["token_ms"]), 5)
        self.assertEqual(x.timeline[-1]["reserved"], [6])
        self.assertTrue(search(M, 2, pp_sizes=[2], batches=[1], **opts))

    def test_dynamic_speculative_ensemble(self):
        opts = {
            "requests": [
                Request("a", 8, 10),
                Request("b", 8, 8),
                Request("c", 8, 5, 0.0005),
            ],
            "experiment": {
                "pipeline": {"microbatch_size": 1},
                "speculation": {"k": 3, "seeds": [2, 5, 7], "acceptance": 0.6},
            },
            "serving": {
                "kv_lookahead": 2,
                "contention": "full",
                "estimator": "online",
                "initial_output": 4,
            },
            "cuda": {"dma_engines": 2, "copy_streams": 2},
            "cached_tokens": 4,
            "kv_source": Plan(),
        }
        plan = Plan(batch=2, pp=2)
        x = predict(M, plan, target_ttft_ms=0.001, target_tpot_ms=0.0004, **opts)
        mc = x.metrics["monte_carlo"]
        self.assertEqual(x.ttft_slo["requests"], 9)
        self.assertEqual(x.tpot_slo["intervals"], 60)
        self.assertEqual(
            x.tpot_slo["missed"],
            sum(s["missed"] for s in x.tpot_slo["by_seed"].values()),
        )
        self.assertAlmostEqual(
            x.joint_slo["attainment"], 1 - len(x.joint_slo["failed_requests"]) / 9
        )
        self.assertAlmostEqual(
            x.output_tps, 69000 / sum(v["elapsed_ms"] for v in mc["runs"])
        )
        self.assertGreater(len({v["elapsed_ms"] for v in mc["runs"]}), 1)
        self.assertEqual(x.metrics["reshard"]["requests"], 3)
        self.assertGreater(x.metrics["pipeline"]["max_inflight"], 1)
        self.assertEqual(sum(len(j["token_ms"]) for j in x.requests), 23)
        self.assertEqual(
            mc,
            predict(
                M, plan, target_ttft_ms=0.001, target_tpot_ms=0.0004, **opts
            ).metrics["monte_carlo"],
        )
        self.assertFalse(
            search(
                M, 2, pp_sizes=[2], batches=[2], token_slo={"max_itl_ms": 1e-10}, **opts
            )
        )
        self.assertTrue(
            search(M, 2, pp_sizes=[2], batches=[2], token_slo={"max_itl_ms": 1}, **opts)
        )

    def test_speculative_terminal_prefill(self):
        x = predict(
            M,
            Plan(),
            requests=[Request("only", 8, 1)],
            experiment={"speculation": {"k": 2, "seeds": [1, 2], "acceptance": 0.5}},
        )
        self.assertIsNone(x.tpot_ms)
        self.assertEqual(x.metrics["speculation"]["draft_ms"], 0)
        self.assertNotIn("tpot_ms", x.metrics["monte_carlo"]["ci95"])

    def test_dynamic_independent_draft(self):
        draft = Model(64, 1, 4, 2, 16, 128, 512, 4096)
        spec = {
            "draft": draft,
            "k": 3,
            "request_paths": [{"acceptance": 1}, {"acceptance": 0}],
        }
        opts = {
            "requests": [Request("a", 8, 9), Request("b", 8, 9)],
            "experiment": {"speculation": spec},
        }
        x = predict(M, Plan(batch=2, pp=2), **opts)
        first, second = x.timeline[:2]
        self.assertEqual(first["draft"]["passes"][0]["rows"], {"a": 9, "b": 9})
        self.assertEqual(second["draft"]["passes"][0]["rows"], {"a": 2, "b": 1})
        self.assertGreaterEqual(second["start_ms"], first["draft"]["end_ms"])
        self.assertGreater(x.metrics["speculation"]["draft_reserved_bytes"], 0)
        self.assertTrue(search(M, 2, pp_sizes=[2], batches=[2], **opts))
        spec["draft"] = dict(vars(draft), vocab=128)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            predict(M, Plan(), **opts)

    def test_dynamic_tree(self):
        spec = {
            "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
            "k": 3,
            "tree": [2, 4, 4],
            "acceptance": 1,
        }
        opts = {"requests": [Request("a", 8, 9)], "experiment": {"speculation": spec}}
        x = predict(M, Plan(pp=2), **opts)
        self.assertEqual(
            [v["rows"]["a"] for v in x.timeline[0]["draft"]["passes"]], [9, 2, 4]
        )
        path = x.metrics["speculation"]["paths"]["a"]
        self.assertEqual([v["history"] for v in path], [8, 12])
        self.assertEqual(path[0]["visible_pairs"], 121)
        self.assertEqual(path[0]["discarded"], 7)
        self.assertEqual(x.timeline[1]["logits_rows"], 11)
        y = predict(M, Plan(pp=2), max_num_batched_tokens=6, **opts)
        self.assertEqual(y.metrics["speculation"]["paths"]["a"][0]["widths"], [2])
        spec["tree"] = [1, 0, 2]
        with self.assertRaisesRegex(ValueError, "tree"):
            predict(M, Plan(), **opts)

    def test_fair_progress(self):
        from types import SimpleNamespace

        from ifsim.extensions.fair import Fair, rates

        self.assertEqual(
            rates([{"a": 1}, {"a": 1, "b": 1}, {"b": 1}], {"a": 0.5}),
            [0.25, 0.25, 0.75],
        )
        dma = Fair(None, SimpleNamespace(contention="full", max_inflight=2), None)
        dma.phases = lambda e: [(e["ms"], {"port": 1})]
        a = dma.preview(0, {"ms": 4}, 0)
        dma.commit(a)
        self.assertEqual(dma.advance(0, 1), 1)
        b = dma.preview(1, {"ms": 1}, 1)
        dma.commit(b)
        self.assertEqual(dma.advance(1, 10), 3)
        self.assertEqual(b["end_ms"], 3)
        self.assertEqual(dma.advance(3, 10), 5)
        self.assertEqual([v["speed"] for v in a["segments"]], [1, 0.5, 1])
        self.assertEqual(a["end_ms"], 5)

    def test_fair_dynamic_pipeline(self):
        opts = {
            "requests": [Request(str(i), 8, 10 if i % 2 == 0 else 1) for i in range(8)],
            "experiment": {"pipeline": {"streaming": True, "microbatch_size": 4}},
            "serving": {
                "max_inflight": 2,
                "dma_policy": "fair",
                "dp_migration": "balance",
                "copy_overlap": 1,
                "contention": "full",
            },
            "cuda": {"dma_engines": 2, "copy_streams": 2},
            "kv_source": Plan(),
            "cached_tokens": 4,
        }
        x = predict(M, Plan(dp=2, pp=2, batch=4), **opts)
        p = x.metrics["pipeline"]
        self.assertEqual(x.metrics["reshard"]["requests"], 8)
        self.assertEqual(p["dma"]["peak_dma"], 2)
        self.assertTrue(p["copies"])
        spans = [
            s
            for e in p["copies"]
            + p["imports"]
            + [v for r in x.timeline for v in r["pipeline"]["events"]]
            for s in e["segments"]
        ]
        for t in {s["start"] for s in spans}:
            loads = {}
            for s in spans:
                if s["start"] <= t < s["end"]:
                    for k, v in s["load"].items():
                        loads[k] = loads.get(k, 0) + v
            self.assertLessEqual(max(loads.values(), default=0), 1 + 1e-9)
        for e in p["imports"]:
            for key in e["ids"]:
                self.assertGreaterEqual(
                    next(r["start_ms"] for r in x.requests if r["id"] == key),
                    e["end_ms"],
                )

    def test_joint_arrival_paths(self):
        trace = [Request(str(i), 8, 8, i * 0.001) for i in range(6)]
        experiment = {
            "arrivals": {"process": "burst", "burst_size": 2, "qps": 1000000},
            "speculation": {
                "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
                "k": 2,
                "tree": [2, 3],
                "acceptance": 0.55,
                "seeds": [2, 5, 7],
            },
        }
        opts = {
            "requests": trace,
            "experiment": experiment,
            "kv_source": Plan(),
            "cached_tokens": 4,
            "serving": {"dma_policy": "fair", "contention": "full", "max_inflight": 2},
        }
        plan = Plan(pp=2, batch=2)
        x = predict(M, plan, **opts)
        runs = x.metrics["monte_carlo"]["runs"]
        self.assertEqual(len({v["arrival_ms"]["2"] for v in runs}), 3)
        self.assertTrue(
            all(v["arrival_ms"]["0"] == v["arrival_ms"]["1"] == 0 for v in runs)
        )
        self.assertEqual(trace[1].arrival_ms, 0.001)
        self.assertEqual(x.metrics["queue_ms"]["count"], 18)
        self.assertEqual(runs, predict(M, plan, **opts).metrics["monte_carlo"]["runs"])
        rows = search(M, 2, pp_sizes=[2], batches=[2], **opts)
        self.assertTrue(rows)
        self.assertAlmostEqual(x.output_tps, rows[0].output_tps)
        experiment["speculation"]["acceptance"] = 0
        y = predict(M, plan, **opts).metrics["monte_carlo"]["runs"]
        self.assertEqual([v["arrival_ms"] for v in runs], [v["arrival_ms"] for v in y])
        self.assertNotEqual([v["rounds"] for v in runs], [v["rounds"] for v in y])
        with self.assertRaisesRegex(ValueError, "open requests"):
            predict(M, plan, closed_loop=True, **opts)

    def test_arrival_sampling(self):
        from ifsim.extensions.ensemble import resample

        trace = [Request(str(i), 4, 2, i * 2) for i in range(5)]
        self.assertEqual(trace, resample(trace, {"process": "bootstrap"}, 4))
        self.assertEqual(trace, resample(trace, {"process": "regular", "qps": 500}, 4))
        x = resample(trace, {"qps": 500}, 4)
        self.assertGreater(x[-1].arrival_ms, 0)
        self.assertNotEqual(trace, x)
        with self.assertRaises(ValueError):
            resample(trace, {"qps": 0}, 4)

    def test_remote_draft_pool(self):
        spec = {
            "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
            "k": 2,
            "acceptance": 1,
            "draft_pool": {"workers": 2, "device": "h100", "latency_us": 5},
        }
        opts = {
            "requests": [Request("a", 8, 7), Request("b", 8, 7)],
            "experiment": {"speculation": spec},
        }
        x = predict(M, Plan(pp=2, batch=2), **opts)
        w = x.timeline[0]["draft"]["workers"]
        self.assertEqual(len(w), 2)
        self.assertEqual(w[0]["input_bytes"], 36)
        self.assertEqual(w[1]["output_bytes"], 8)
        self.assertGreaterEqual(x.timeline[1]["start_ms"], w[0]["end_ms"])
        self.assertEqual(x.metrics["speculation"]["total_cards"], 4)
        self.assertFalse(search(M, 2, batches=[2], **opts))
        self.assertTrue(search(M, 4, batches=[2], pp_sizes=[2], **opts))
        self.assertAlmostEqual(
            x.metrics["pipeline"]["stage_busy_ms"][-1],
            sum(
                e["end_ms"] - e["start_ms"]
                for r in x.timeline
                for e in r["pipeline"]["events"][-1:]
            ),
        )

    def test_sparse_verify_kernel(self):
        spec = {"tree": [2, 4, 4], "k": 3, "acceptance": 1}
        opts = {"requests": [Request("a", 8, 5)], "experiment": {"speculation": spec}}
        dense = predict(M, Plan(pp=2), **opts)
        spec["verify_kernel"] = "sparse"
        sparse = predict(M, Plan(pp=2), **opts)
        r = sparse.timeline[1]
        self.assertEqual(r["work"]["tree_attention_flops"], 4 * 8 * 16 * 121 * 2)
        self.assertEqual(
            dense.timeline[1]["work"]["flops"] - r["work"]["flops"],
            4 * 8 * 16 * (154 - 121) * 2,
        )
        self.assertEqual(
            r["work"]["tree_attention_bytes"],
            2 * (16 * (4 * 8 * 11 + 2 * 2 * 19 * 2) + 4 * (12 + 33)),
        )
        self.assertGreater(r["ops_ms"]["tree_attention"], 0)
        self.assertEqual(r["reserved"], dense.timeline[1]["reserved"])
        self.assertTrue(search(M, 2, pp_sizes=[2], batches=[1], **opts))

    def test_compute_dma_joint(self):
        from types import SimpleNamespace

        from ifsim.extensions.fair import Joint

        dma = Joint(None, SimpleNamespace(contention="full", max_inflight=2), None)
        dma.phases = lambda e: [(e["ms"], {"hbm": 1})]
        stage = {
            "stage": 0,
            "start_ms": 0,
            "end_ms": 4,
            "segments": [{"load": {"hbm": 1}}],
        }
        end = []
        dma.enqueue(0, [stage], 0, end.append)
        self.assertEqual(dma.advance(0, 1), 1)
        copy = dma.preview(1, {"ms": 1}, 0)
        dma.commit(copy)
        self.assertEqual(dma.advance(1, 10), 3)
        self.assertEqual(dma.advance(3, 10), 5)
        self.assertEqual(end, [5])
        self.assertEqual(stage["resource_wait_ms"], 1)
        self.assertEqual(copy["resource_wait_ms"], 1)
        self.assertEqual([s["speed"] for s in stage["segments"]], [1, 0.5, 1])

    def test_joint_stage_dependencies(self):
        opts = {
            "requests": [
                Request(str(i), 12, 12 if i % 2 == 0 else 2) for i in range(12)
            ],
            "kv_source": Plan(),
            "cached_tokens": 4,
            "block": 2,
            "cuda": {"copy_streams": 2, "dma_engines": 2},
            "serving": {
                "estimator": "online",
                "initial_output": 8,
                "kv_lookahead": 2,
                "max_inflight": 2,
                "dp_migration": "balance",
                "copy_overlap": 1,
                "contention": "full",
                "dma_policy": "joint",
            },
            "experiment": {
                "pipeline": {"microbatch_size": 2},
                "speculation": {
                    "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
                    "tree": [2, 4, 4],
                    "k": 3,
                    "acceptance": 0.7,
                },
            },
        }
        x = predict(M, Plan(dp=2, pp=2, batch=4), **opts)
        self.assertGreater(x.metrics["pipeline"]["compute_stall_ms"], 0)
        self.assertGreater(x.metrics["pipeline"]["dma"]["resource_wait_ms"], 0)
        self.assertEqual(sum(len(r["token_ms"]) for r in x.requests), 84)
        for r in x.timeline:
            a, b = r["pipeline"]["events"]
            self.assertLessEqual(a["end_ms"], b["start_ms"])
            self.assertEqual(b["end_ms"], r["end_ms"])
            self.assertGreaterEqual(
                r.get("draft", {}).get("start_ms", r["end_ms"]), r["end_ms"]
            )

    def test_mc_random_volume(self):
        opts = {
            "requests": [Request("t", 8, 2)],
            "experiment": {
                "arrivals": {"qps": 500},
                "workload": {
                    "count": {"uniform": [2, 6]},
                    "prompt": {"minimum": 4, "maximum": 16},
                    "output": [1, 4, 7],
                },
                "speculation": {"k": 2, "acceptance": 0.6, "seeds": [2, 5, 7, 11]},
            },
        }
        x = predict(M, Plan(batch=2), **opts)
        mc = x.metrics["monte_carlo"]
        runs = mc["runs"]
        self.assertGreater(len({v["request_count"] for v in runs}), 1)
        self.assertGreater(len({v["output_tokens"] for v in runs}), 1)
        ms = sum(v["elapsed_ms"] for v in runs)
        self.assertAlmostEqual(
            x.output_tps, 1000 * sum(v["output_tokens"] for v in runs) / ms
        )
        self.assertAlmostEqual(
            mc["qps"], 1000 * sum(v["request_count"] for v in runs) / ms
        )
        self.assertEqual(
            mc, search(M, 1, batches=[2], **opts)[0].metrics["monte_carlo"]
        )
        opts["experiment"]["workload"]["output"] = 1
        y = predict(M, Plan(batch=2), **opts)
        self.assertIsNone(y.tpot_ms)
        self.assertNotIn("tpot_ms", y.metrics["monte_carlo"]["ci95"])

    def test_width_coverage(self):
        from ifsim.extensions.proposals import coverage

        self.assertEqual(coverage([2, 4, 4], [0.5] * 3, 0), [0.75, 0.75, 0.5])
        self.assertEqual(coverage([2, 4, 4], [0.5] * 3, 1), [0.5] * 3)
        self.assertEqual(coverage([2, 1], [1, 1], 0), [1, 0.5])
        spec = {
            "k": 3,
            "tree": [2, 4, 4],
            "acceptance": 0.5,
            "width_model": {"correlation": 0.5},
            "verify_kernel": "sparse",
            "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
            "draft_pool": {"workers": 1},
        }
        opts = {
            "requests": [Request("a", 8, 5)],
            "experiment": {"speculation": spec},
            "cached_tokens": 4,
            "kv_source": Plan(),
            "serving": {"dma_policy": "joint", "contention": "full"},
        }
        r = search(M, 3, pp_sizes=[2], batches=[1], **opts)[0]
        path = r.metrics["speculation"]["paths"]["a"][0]
        self.assertEqual(path["conditional"], [0.625, 0.625, 0.5])
        self.assertAlmostEqual(path["expected_commit"], 1 + 0.625 + 0.625**2 * 1.5)
        spec["width_model"]["correlation"] = 1.1
        with self.assertRaisesRegex(ValueError, "correlation"):
            predict(M, Plan(), **opts)

    def test_elastic_pool(self):
        pool = {
            "workers": 2,
            "min_workers": 1,
            "idle_ms": 0.01,
            "shared_gbps": 1,
            "dynamic_kv": True,
            "startup_ms": 0.00001,
        }
        spec = {
            "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
            "draft_pool": pool,
            "k": 2,
            "acceptance": 1,
        }
        opts = {
            "requests": [Request("a", 8, 4), Request("b", 8, 4), Request("c", 8, 4, 1)],
            "experiment": {"speculation": spec},
        }
        x = predict(M, Plan(batch=2), **opts)
        self.assertEqual(
            [e["action"] for e in x.metrics["speculation"]["scaling"]],
            ["start", "stop"],
        )
        workers = x.timeline[0]["draft"]["workers"]
        self.assertEqual([w["pages"] for w in workers], [10, 10])
        tx = sorted(
            (v["start_ms"], v["end_ms"]) for w in workers for v in w["transfers"]
        )
        self.assertTrue(all(a[1] <= b[0] for a, b in itertools.pairwise(tx)))
        self.assertTrue(any(v["wait_ms"] > 0 for w in workers for v in w["transfers"]))
        self.assertEqual(x.timeline[-2]["draft"]["workers"][0]["pages"], 10)
        pool["max_pages"] = 9
        self.assertFalse(search(M, 3, batches=[2], **opts))

    def test_sparse_tree_distributed_tiles(self):
        opts = {
            "requests": [Request("a", 8, 5)],
            "experiment": {
                "speculation": {
                    "k": 3,
                    "tree": [2, 4, 4],
                    "acceptance": 1,
                    "verify_kernel": "sparse",
                    "tree_tile": [2, 4],
                }
            },
        }
        for top, pairs, issued in [(0, 126, 192), (3, 44, 96)]:
            m = Model(
                128,
                2,
                8,
                2,
                16,
                256,
                512,
                4096,
                latent=32,
                rope=8,
                nope=16,
                value=16,
                index_heads=4 if top else 0,
                index_dim=8 if top else 0,
                index_top=top,
            )
            x = predict(m, Plan(cp=2), **opts)
            w = x.timeline[1]["work"]
            self.assertEqual(w["tree_pairs"], pairs)
            self.assertEqual(w["tree_padded_pairs"], issued)
            self.assertEqual(w["tree_attention_flops"], 2 * 8 * 40 * issued)
            self.assertAlmostEqual(w["tree_tile_utilization"], pairs / issued)
        self.assertEqual(
            predict(M, Plan(pcp=2), **opts).timeline[1]["work"]["tree_pairs"], 130
        )

    def test_kernel_arbitration(self):
        opts = {
            "requests": [Request("a", 8, 5), Request("b", 8, 5)],
            "experiment": {
                "pipeline": {"microbatch_size": 1},
                "speculation": {
                    "k": 2,
                    "acceptance": 1,
                    "draft": Model(64, 1, 4, 2, 16, 128, 512, 4096),
                },
            },
        }
        x = predict(
            M,
            Plan(pp=2, batch=2),
            serving={"dma_policy": "kernel", "contention": "full"},
            **opts,
        )
        for r in x.timeline:
            for e in r["pipeline"]["events"] + r.get("draft", {}).get("passes", []):
                self.assertAlmostEqual(
                    sum((s["end"] - s["start"]) * s["speed"] for s in e["segments"]),
                    e["ms"],
                )
                self.assertTrue(all(s["kernels"] for s in e["segments"]))
                self.assertGreater(len(e["segments"]), 1)
        self.assertTrue(
            any(
                "lm_head" in name
                for s in x.timeline[0]["pipeline"]["events"][-1]["segments"]
                for name in s["kernels"]
            )
        )

    def test_correlated_nonstationary(self):
        from ifsim.extensions.ensemble import workload_rows
        from ifsim.serving.workloads import piecewise

        advance = piecewise([[0, 1000], [1, 0], [3, 2000]])
        self.assertEqual(advance(0, 2), 3.5)
        cfg = {
            "prompt": {"uniform": [4, 16]},
            "output": {"uniform": [4, 16]},
            "count": 8,
            "length_correlation": 1,
        }
        trace = [Request("a", 8, 4)]
        self.assertTrue(all(r.prompt == r.output for r in workload_rows(trace, cfg, 8)))
        cfg["lag_correlation"] = 1
        opts = {
            "requests": trace,
            "experiment": {
                "workload": cfg,
                "arrivals": {"schedule": [[0, 0], [1, 1000]]},
                "speculation": {"k": 2, "acceptance": 0.5, "seeds": [1, 2]},
            },
        }
        for run in predict(M, Plan(batch=2), **opts).metrics["monte_carlo"]["runs"]:
            self.assertEqual(len({tuple(v) for v in run["lengths"].values()}), 1)
            self.assertGreater(run["arrival_ms"]["a/1"], 1)
        cfg["lag_correlation"] = 1.1
        with self.assertRaises(ValueError):
            predict(M, Plan(), **opts)

    def test_nonuniform_tree_selection(self):
        spec = {
            "nodes": [[0, 0.6], [0, 0.4], [1, 1], [2, 1], [3, 1]],
            "k": 3,
            "verify_kernel": "sparse",
        }
        opts = {"requests": [Request("a", 8, 5)], "experiment": {"speculation": spec}}
        x = predict(M, Plan(), **opts)
        row = x.metrics["speculation"]["paths"]["a"][0]
        self.assertIn(row["node_path"], [[1, 3, 5], [2, 4]])
        self.assertAlmostEqual(row["expected_commit"], 3.6)
        self.assertEqual(row["widths"], [2, 2, 1])
        spec["tree_policy"] = {"fixed_rows": 30}
        y = predict(M, Plan(), max_num_batched_tokens=3, **opts)
        self.assertLessEqual(y.metrics["speculation"]["paths"]["a"][0]["rows"], 3)
        spec["nodes"][1] = [0, 0.6]
        with self.assertRaisesRegex(ValueError, "sibling"):
            predict(M, Plan(), **opts)

    def test_validation_interface(self):
        from ifsim.extensions.proposals import Proposals as Legacy
        from ifsim.model.proposals import Proposals
        from ifsim.validation import audit, sensitivity

        self.assertIs(Legacy, Proposals)
        opts = {
            "requests": [Request("a", 8, 6)],
            "serving": {"dma_policy": "kernel", "contention": "full"},
            "experiment": {"speculation": {"k": 2, "acceptance": 0, "rollback_us": 1}},
        }
        x = predict(M, Plan(pp=2), **opts)
        self.assertGreater(audit(x)["segments"], 0)
        self.assertEqual(
            len(sensitivity(predict, M, Plan(pp=2), opts, "block", [1, 2])), 2
        )
        x.requests[0]["token_ms"].pop()
        with self.assertRaisesRegex(ValueError, "token conservation"):
            audit(x)
