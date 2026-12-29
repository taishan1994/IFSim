import csv
import unittest
from pathlib import Path

from ifsim import DEVICES, SYSTEMS, Model, predict


class SystemsTest(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(len(SYSTEMS), 15)
        for name, s in SYSTEMS.items():
            self.assertEqual(DEVICES[name].hardware().hbm, 1e9*s.bandwidth)
            self.assertEqual(s.topology().gpu_gbs, s.inter_node)
        self.assertIs(DEVICES["b200"], DEVICES["b200_sxm"])
        self.assertEqual(SYSTEMS["gb200"].topology(rack=True).per_node, 72)
        with self.assertRaises(ValueError):
            SYSTEMS["b200_sxm"].topology(rack=True)

    def test_b200(self):
        d = Path(__file__).resolve().parents[1] / "examples/models/qwen3.8-27b"
        r = predict(Model.from_hf(d), device=DEVICES["b200"], prompt=8192, output=1)
        self.assertIsNone(r.tpot_ms)
        self.assertAlmostEqual(r.ttft_ms, 204.80535515534)
        with (d / "b200-8192-1.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 22)
        for row in rows:
            self.assertAlmostEqual(float(row[8]), r.prefill_ms[row[1]])
        self.assertAlmostEqual(sum(float(row[8]) for row in rows), r.ttft_ms)
