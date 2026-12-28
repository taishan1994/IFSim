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
