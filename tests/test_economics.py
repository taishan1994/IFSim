"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(
        m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options)
    )


assume = dict(
    watts={
        "b200": dict(idle=20, busy=200, loading=95, transfer=50),
        "h100": dict(idle=10, busy=100, loading=40, transfer=30),
        "Draft": dict(idle=5, busy=70, loading=35),
    },
    hourly={"h100": 2, "b200": 4, "Draft": 1},
)
pd3 = dict(
    pd=s.PDConfig(prefill_device="h100", request_count=1, trace=True),
    experiment=dict(
        speculation=dict(
            k=2, acceptance=1, draft=M, draft_pool=dict(device="h100", workers=1)
        )
    ),
)
opts = dict(plans=[s.Plan()], billing=assume)


class BillingTests(unittest.TestCase):
    def test_three_devices(self):
        x = run(**pd3, integrated=True, billing=assume)
        (bill,) = x.metrics["billing"]
        p, d, f = bill["devices"]
        t = x.elapsed_ms
        self.assertEqual(
            [(r["device"], r["role"]) for r in (p, d, f)],
            [("h100", "P"), ("b200", "D"), ("h100", "Draft")],
        )
        for r in (p, d, f):
            self.assertAlmostEqual(sum(r["ms"].values()), t)
        # One sequential P, D and Draft group. Count both control messages.
        (tx,) = x.metrics["speculation"]["transfers"]
        dma = sum(
            tx[k + "_end_ms"] - tx[k + "_start_ms"] for k in ("draft_tx", "draft_rx")
        )
        self.assertAlmostEqual(f["ms"]["busy"], tx["compute_ms"])
        self.assertAlmostEqual(f["ms"]["transfer"], dma)
        self.assertAlmostEqual(d["ms"]["transfer"], p["ms"]["transfer"] + dma)
        expected = (
            (10 + 20 + 5) * t
            + 90 * p["ms"]["busy"]
            + 180 * d["ms"]["busy"]
            + 65 * f["ms"]["busy"]
        )
        expected += 20 * p["ms"]["transfer"] + 30 * d["ms"]["transfer"] + 65 * dma
        self.assertAlmostEqual(expected / 1000, bill["joules_per_good"], places=12)
        self.assertAlmostEqual(7 * t / 3600000, bill["cost_per_good"], places=16)
        self.assertEqual(bill["good_tokens"], 4)
        self.assertEqual(bill["joules_per_good"] / 4, bill["joules_per_token"])

    def test_shared_grid(self):
        outputs = []
        for k in ("certify", "capacity", "frontier", "refinement"):
            log = []
            cfg = dict(
                opts,
                log=log,
                variants=dict(nominal={}, slow=dict(integrated=dict(kernel_us=5))),
            )
            if k == "frontier":
                cfg["only"] = False
            x = s.search(
                M,
                3,
                device=B,
                prompt=16,
                output=4,
                objective="energy",
                batches=[1, 2],
                **pd3,
                **{k: cfg},
            )
            self.assertEqual(len(x), 4)
            data = [row.metrics["certificate"] for row in x]
            self.assertEqual(data[0]["variant"], "nominal")
            self.assertEqual(len(log), 4)
            outputs.append(
                [
                    (a["variant"], a["plan"], a["worst"], a["pareto"], a["binding"])
                    for a in data
                ]
            )
        for result in outputs[1:]:
            self.assertEqual(result, outputs[0])

    def test_unknown_and_budget(self):
        no = run(**pd3, billing=dict(watts={"h100": 5})).metrics["billing"][0]
        self.assertIsNone(no["joules_per_good"])
        log = []
        self.assertFalse(
            s.search(
                M,
                3,
                device=B,
                prompt=16,
                output=4,
                batches=[1],
                objective="energy",
                **pd3,
                certify=dict(opts, billing={}, log=log),
            )
        )
        self.assertIn("base/unknown_joules_per_good", log[0]["reasons"])
        for field in (
            "max_joules_per_token",
            "max_cost_per_token",
            "max_cost_per_good",
        ):
            self.assertFalse(
                s.search(
                    M,
                    3,
                    device=B,
                    prompt=16,
                    output=4,
                    batches=[1],
                    **pd3,
                    certify=dict(opts, **{field: 1e-15}),
                )
            )
        with self.assertRaises(ValueError):
            run(billing=dict(watts=-1))

    def test_inventory(self):
        cfg = dict(assume, inventory={"h100": 1, "b200": 1}, basis="rented")
        bill = run(billing=cfg, integrated=dict(host=dict(inbound_ms=2))).extensions[
            "billing"
        ][0]
        self.assertAlmostEqual(bill["card_ms"]["rented"]["idle"], 2)
        self.assertAlmostEqual(bill["cost"]["inventory"] / bill["cost"]["rented"], 1.5)
        self.assertAlmostEqual(bill["cost_per_good"], bill["cost"]["rented"])
        with self.assertRaisesRegex(ValueError, "inventory by device"):
            run(billing=cfg, **pd3)
        x = run(
            billing=assume,
            traffic=dict(
                qps=1000,
                duration_ms=5,
                scale_interval_ms=1,
                max_replicas=2,
                warmup_ms=0,
                arrivals="regular",
                min_samples=1,
            ),
            integrated=True,
        )
        r = x.metrics["billing"][0]
        self.assertEqual(r["good_tokens"], 20)
        self.assertGreater(r["cost"]["inventory"], r["cost"]["rented"])
        self.assertAlmostEqual(
            sum(r["card_ms"]["rented"].values()), x.metrics["runs"][0]["card_ms"]
        )

    def test_tools_once(self):
        nodes = [
            s.Request("u", 16, 2, token_ids=[1] * 16, generated_ids=[2] * 2),
            s.Request("v", 2, 2, parent_id="u", token_ids=[3] * 2),
        ]
        agent = dict(
            steps=dict(
                v=dict(
                    tools=dict(x=dict(delays=[[1, 1]], failure=0, retries=2, cost=0.01))
                )
            )
        )
        x = run(
            agent=dict(agent, seeds=(0, 1)),
            requests=nodes,
            billing=dict(watts=10, hourly=0),
            prefix_cache=s.PrefixCacheConfig(topology={}),
            integrated=True,
        )
        for b in x.metrics["billing"]:
            self.assertEqual(b["good_tokens"], 2)
            self.assertEqual(b["good"], 1)
            self.assertEqual(b["cost_per_good"], 0.01)

    def test_seed_and_inventory_rejection(self):
        from dataclasses import replace

        p = replace(pd3["pd"], decode_instances=2, prefill_instances=2, request_count=1)
        cfg = dict(
            qps=1000,
            duration_ms=4,
            seeds=(0, 1),
            scale_interval_ms=2,
            warmup_ms=0,
            arrivals="regular",
            min_samples=1,
            pd_scaling={},
        )
        x = run(pd=p, billing=assume, traffic=cfg, integrated=True)
        for r, bill in zip(x.metrics["runs"], x.metrics["billing"], strict=True):
            self.assertEqual(r["seed"], bill["seed"])
            self.assertAlmostEqual(
                sum(bill["card_ms"]["rented"].values()), r["card_ms"]
            )
            self.assertAlmostEqual(
                sum(bill["card_ms"]["inventory"].values()), 4 * r["end_ms"]
            )
            self.assertAlmostEqual(
                bill["cost"]["inventory"] / bill["cost"]["rented"], 2
            )

    def test_elastic_draft(self):
        for split in (False, True):
            args = dict(
                plan=s.Plan(batch=2),
                integrated=True,
                billing=assume,
                requests=[s.Request(str(i), 16, 5) for i in range(2)],
                experiment=dict(
                    speculation=dict(
                        k=2,
                        acceptance=1,
                        draft=M,
                        draft_pool=dict(
                            device="h100", workers=2, min_workers=1, startup_ms=0.001
                        ),
                    )
                ),
            )
            if split:
                args["pd"] = s.PDConfig(
                    prefill_device="h100", prefill_plan=s.Plan(batch=2)
                )
            x = run(**args)
            (b,) = x.metrics["billing"]
            d = b["devices"][-1]
            self.assertEqual(d["count"], 2)
            self.assertAlmostEqual(d["ms"]["loading"], 0.001)
            self.assertAlmostEqual(
                d["ms"]["off"], x.metrics["speculation"]["scaling"][0]["time_ms"]
            )
            self.assertAlmostEqual(sum(d["ms"].values()), 2 * x.elapsed_ms)
