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
