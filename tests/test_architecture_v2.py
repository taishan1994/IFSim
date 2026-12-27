import inspect, json, ifsim as sim
from pathlib import Path
import unittest

model = sim.Model(128, 2, 8, 2, 16, 256, 512, 4096)


def signature(obj):
    return str(inspect.signature(obj))


def snapshot():
    data = {
        name: signature(getattr(sim, name)) if callable(getattr(sim, name)) else None
        for name in sorted(sim.__all__)
    }
    rows = []
    for p, opts in [
        (sim.Plan(), dict(prompt=128, output=16)),
        (sim.Plan(pp=2), dict(prompt=64, output=4, prefill_chunk_size=16)),
        (sim.Plan(tp=2), dict(prompt=64, output=5, dtype="fp8")),
        (sim.Plan(cp=2), dict(prompt=32, output=4)),
        (
            sim.Plan(batch=2),
            dict(requests=[sim.Request("a", 16, 6), sim.Request("b", 8, 3)]),
        ),
        (
            sim.Plan(pp=2, batch=2),
            dict(
                requests=[sim.Request("a", 16, 6), sim.Request("b", 8, 3)],
                experiment={"speculation": {"k": 2, "acceptance": 0.5, "seed": 7}},
            ),
        ),
    ]:
        x = sim.predict(model, p, **opts)
        rows.append(
            [
                x.ttft_ms,
                x.tpot_ms,
                x.output_tps,
                getattr(x, "peak_bytes", None) or max(v.total for v in x.stages),
            ]
        )
    return {"api": data, "cases": rows}


class Architecture(unittest.TestCase):
    def test_legacy_contract(self):
        golden = json.loads(
            Path(__file__).with_name("api_v12040.json").read_text(encoding="utf8")
        )
        now = snapshot()
        self.assertEqual(golden["api"], now["api"])
        for a, b in zip(golden["cases"], now["cases"], strict=True):
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=abs(u) * 1e-11)

    def test_hardware(self):
        from ifsim.hardware import Resources
        from ifsim.execution import ExecutionProfile
        from ifsim.hardware.execution import ExecutionProfile as Profile

        self.assertIs(Profile, ExecutionProfile)
        hw = Resources.resolve(sim.DEVICES["h100"])
        self.assertEqual(hw.capacity, hw.device.gib * 2**30)
        w = sim.Work(hbm_bytes=hw.compute().hbm)
        self.assertAlmostEqual(hw.estimate(w)["us"], 1e6)

    def test_operator_shapes(self):
        from ifsim.operators.registry import REGISTRY
        from ifsim.hardware import Resources

        output, w = REGISTRY["gemm"].infer(3, 5, 7)
        self.assertEqual(output, (3, 5))
        self.assertEqual(w, sim.gemm(3, 5, 7))
        self.assertEqual(REGISTRY["grouped_gemm"].infer(iter([1, 2]), 5, 7)[0], (3, 5))
        self.assertEqual(
            REGISTRY["attention"].infer(1, 64, 8, 2, 16, "decode")[0], (1, 1, 8, 16)
        )
        output, estimate = REGISTRY["projection"].estimate(
            Resources.resolve(sim.DEVICES["h100"]), 3, 7, 5, 2
        )
        self.assertEqual(output, (3, 5))
        self.assertGreater(estimate["us"], 0)

    def test_kernel_dag(self):
        from ifsim.execution_engine.graph import schedule
        from ifsim.execution_engine.arbitration import rates

        self.assertEqual(rates([{"link": 1}, {"link": 1}]), [0.5, 0.5])
        report = schedule(
            [
                dict(id="a", ms=2),
                dict(id="b", ms=1),
                dict(id="join", ms=3, deps=["a", "b"]),
            ]
        )
        self.assertEqual(report["critical_path"], ["a", "join"])
        x = sim.predict(
            model,
            prompt=8,
            output=2,
            cuda={"kernel_trace": True, "arbitration": "kernel"},
        )
        for row in x.execution["submissions"]:
            self.assertAlmostEqual(
                row["dag"]["ms"], sum(k["isolated_ms"] for k in row["program"])
            )

    def test_model_graph(self):
        from ifsim.model.graph import compile_model
        from dataclasses import replace

        g = compile_model(replace(model, layers=5), sim.Plan(pp=2), overrides=["1.qkv"])
        self.assertEqual(g.depths, (3, 2))
        self.assertEqual(g.edges[-1], (3, 4))
        self.assertEqual(g.layers[3].stage, 1)
        self.assertEqual(g.keys[1][1], "1")
        self.assertEqual(len(g.groups), 2)

    def test_physical_layout(self):
        from ifsim.distributed.plan import Plan
        from ifsim.distributed.topology import Topology
        from ifsim.distributed.fabric import Fabric
        import ifsim.fabric as legacy

        self.assertIs(Plan, sim.Plan)
        self.assertIs(legacy.Fabric, Fabric)
        p = Plan(tp=2, cp=2, pp=2)
        topology = Topology(4, 200, 50)
        self.assertEqual(topology.placement(p)["cp_stride"], 2)
        self.assertEqual(topology.traffic(p, "pipeline", 32, 1), (0, 32))
        with self.assertRaises(ValueError):
            Topology(3, 200, 50).placement(p)

    def test_serving_routes(self):
        from ifsim.serving.router import route
        from ifsim.serving.continuous import Request
        from ifsim.traffic import TrafficConfig

        self.assertIs(sim.Request, Request)
        self.assertIs(sim.TrafficConfig, TrafficConfig)
        self.assertEqual(route(dict(requests=[], agent={}, traffic={})), "traffic")
        self.assertEqual(route(dict(requests=[], agent={})), "agent")
        self.assertEqual(route(dict(prefix_cache={})), "pd")
        self.assertEqual(route(dict(requests=[])), "continuous")
        self.assertEqual(route({}), "static")

    def test_submodule_does_not_shadow_kernel(self):
        from ifsim.attention import AttentionConfig

        self.assertIs(AttentionConfig, sim.AttentionConfig)
        self.assertTrue(callable(sim.attention))

    def test_continuous_frontier_cost(self):
        rows = sim.search(
            model,
            2,
            batches=[1],
            pp_sizes=[1],
            tp_sizes=[1],
            experiment={
                "speculation": {
                    "k": 2,
                    "draft": model,
                    "draft_pool": {"workers": 1},
                    "seeds": [1, 2],
                    "acceptance": 0.5,
                }
            },
            requests=[sim.Request("q", 8, 5)],
            frontier={"hourly": 3.6},
        )
        result = rows[0]
        report = result.metrics["frontier"]
        self.assertTrue(report["pareto"])
        self.assertAlmostEqual(
            report["samples"]["base"]["cost"], 2 * result.elapsed_ms * 1e-6
        )
        self.assertFalse(sim.search(model, 1, batches=[1], max_ttft_ms=1e-12))

    def test_validation_all_seeds(self):
        from ifsim.validation import audit

        x = sim.predict(model, prompt=16, output=3)
        self.assertEqual(audit(x)["peak_bytes"], x.peak.total)
        y = sim.predict(
            model,
            requests=[sim.Request("a", 8, 5)],
            experiment={
                "audit": True,
                "speculation": {"k": 2, "acceptance": 0.5, "seeds": [7, 13]},
            },
        )
        self.assertEqual(set(y.metrics["monte_carlo"]["audits"]), {"7", "13"})
        self.assertTrue(sim.crosscheck(model, prompt=8, output=2)["aligned"])

    def test_legacy_modules(self):
        from importlib import import_module
        from ifsim import planner

        for name in sim._LEGACY_MODULES:
            import_module("ifsim." + name)
        for name in planner._LEGACY:
            self.assertIsNotNone(getattr(planner, name))
        self.assertIs(sim.kernels.gemm, sim.gemm)
        self.assertTrue(callable(sim.attention))
        from ifsim.planner.engine import OWNERS

        for path in OWNERS.values():
            self.assertTrue(callable(import_module(path).apply))

    def test_package_ownership(self):
        import ast

        base = Path(sim.__file__).parent
        domains = {
            "hardware",
            "operators",
            "execution_engine",
            "model",
            "distributed",
            "serving",
            "planner",
            "validation",
        }
        for domain in domains:
            self.assertTrue((base / domain / "__init__.py").is_file())
        for p in [*base.glob("*.py"), *(base / "extensions").glob("*.py")]:
            for node in ast.parse(p.read_text(encoding="utf8")).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.assertEqual(node.name, "__getattr__", str(p))
