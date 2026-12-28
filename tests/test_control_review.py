"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(
        m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options)
    )


traffic = dict(
    qps=1000,
    duration_ms=4,
    scale_interval_ms=2,
    warmup_ms=0,
    arrivals="regular",
    min_samples=1,
    trace=True,
    startup_ms=0.3,
    idle_ms=0,
)
policy = dict(control=dict(chunks=[4, 16], prior_qps=1000), kernel_us=10)
split = dict(
    pd=s.PDConfig(prefill_device="h100", prefill_instances=2, decode_instances=2),
    traffic=dict(traffic, pd_scaling={}),
)
role = dict(
    pd=s.PDConfig(prefill_device="b200"),
    traffic=dict(
        traffic, role_pool=dict(initial="H-", mpc=dict(windows=1, prior_qps=1000))
    ),
)


class ControlReplay(unittest.TestCase):
    def test_held_out_actions(self):
        def simulate(**opts):
            return run(
                **role, integrated=dict(policy, control=dict(policy["control"], **opts))
            ).metrics["runs"][0]

        oracle = simulate()
        small = simulate(shortlist=1)
        audited = simulate(shortlist=1, check_all=True)
        a, b, c = (r["control"][0] for r in (oracle, small, audited))
        self.assertEqual(a["selected"], "H")
        self.assertEqual(a["regret"], [0, 0, 0])
        self.assertEqual(b["selected"], "HH")
        self.assertEqual(b["selected"], c["selected"])
        self.assertIsNone(b["regret"])
        self.assertGreater(c["regret"][-1], 0)
        self.assertEqual(small["card_ms"], audited["card_ms"])
        self.assertLess(oracle["card_ms"], small["card_ms"])
        self.assertEqual(oracle["loaded_bytes"], 0)
        self.assertEqual(small["loaded_bytes"], 820480)
        winner = min(a["candidates"], key=lambda t: t["score"])
        self.assertEqual(
            (winner["action"], winner["chunk"]), (a["selected"], a["chunk"])
        )

    def test_burst_not_visible_in_advance(self):
        def play(qps):
            cfg = dict(role["traffic"], qps=qps)
            return run(
                pd=role["pd"], traffic=cfg, integrated=dict(control=True)
            ).metrics["runs"][0]

        a, b = play(1000), play(3000)
        self.assertEqual(a["control"][0], b["control"][0])
        self.assertGreater(b["control"][1]["observed"], a["control"][1]["observed"])
        self.assertGreater(b["control"][1]["forecast"], a["control"][1]["forecast"])

    def test_split_review_respects_queues(self):
        cfg = dict(
            split["traffic"],
            duration_ms=2,
            qps=8000,
            policy="priority",
            timeout_ms=0.2,
            tenants=[
                dict(name="gold", priority=1, min_success=0.95),
                dict(name="small", min_success=0.8),
            ],
        )
        x = run(
            pd=split["pd"],
            traffic=cfg,
            integrated=dict(control=dict(prior_qps=8000), kernel_us=30),
        )
        self.assertIn("control", x.pricing["applied"])
        r = x.metrics["runs"][0]
        (d,) = r["control"]
        self.assertEqual(d["selected"], (1, 2))
        self.assertEqual(
            min(d["candidates"], key=lambda t: t["score"])["action"], d["selected"]
        )
        self.assertGreater(r["counts"]["timeout"], 0)
        self.assertGreater(r["loaded_bytes"], 0)
        self.assertEqual(len(d["candidates"]), 4)
        for t in d["candidates"]:
            self.assertGreater(t["tenant_debt"]["small"], 0)
            self.assertGreater(t["queue_ms"], 0)
        other = run(
            pd=split["pd"],
            traffic=cfg,
            integrated=dict(control=dict(prior_qps=8000), kernel_us=30),
            target_ttft_ms=0.01,
        )
        self.assertGreaterEqual(
            other.metrics["runs"][0]["control"][0]["candidates"][0]["failed"],
            d["candidates"][0]["failed"],
        )

    def test_applied_chunks_and_cold(self):
        x = run(**role, integrated=dict(control=dict(chunks=[4])))
        self.assertEqual(
            [r["queries"] for r in x.timeline if r["kind"] == "prefill"], [[4]] * 16
        )
        with self.assertRaisesRegex(ValueError, "future"):
            run(
                **role,
                integrated=policy,
                prefix_cache=s.PrefixCacheConfig(topology={}, policy="future"),
            )
        with self.assertRaises(ValueError):
            run(**role, integrated=dict(control=dict(chunks=[0])))
        z = run(
            pd=role["pd"],
            traffic=dict(role["traffic"], arrivals="poisson", qps=0.01),
            integrated=dict(control=True),
        )
        self.assertEqual(z.metrics["runs"][0]["control"][0]["observed"], 0)

    def test_declared_tool_distribution(self):
        nodes = [
            s.Request("u", 16, 2, token_ids=[1] * 16, generated_ids=[2] * 2),
            s.Request("v", 2, 2, parent_id="u", token_ids=[3] * 2),
        ]
        agent = dict(
            steps=dict(
                v=dict(
                    tools=dict(x=dict(delays=[[1, 1]], failure=1, retries=2, cost=0.01))
                )
            )
        )
        x = run(
            agent=agent,
            requests=nodes,
            pd=s.PDConfig(prefill_device="h100"),
            traffic=dict(traffic, duration_ms=1),
            integrated=dict(control=True),
        )
        r = x.metrics["runs"][0]
        (c,) = r["control"][0]["candidates"]
        self.assertEqual(c["tool_stats"]["retries"], 2)
        self.assertEqual(c["failed"], 1)
        self.assertGreater(c["p99_ms"], 3)
        self.assertEqual(c["cost"], r["cost"])
        self.assertEqual(r["cost"], 0.03)
