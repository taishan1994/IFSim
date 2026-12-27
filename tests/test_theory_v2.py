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
