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
