"""Cross-path regression cases for the integrated Planner."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "planner"))
import path_matrix as pm
import ifsim as s


def predict(route, integrated=True, **kw):
    opts = dict(pm.cases[route], integrated=integrated)
    opts.update(kw)
    return s.predict(
        pm.M,
        s.Plan(
            batch=1 if route in ("prefix", "agent") else 2,
            pp=2 if route == "stream" else 1,
        ),
        block=8,
        prompt=16,
        output=4,
        device=pm.B,
        **opts,
    )


class Unified(unittest.TestCase):
    def test_evidence(self):
        from ifsim.planner.evidence import missing

        for mode in ("shadow", "charge"):
            x = predict(
                "continuous", dict(ledger=dict(mode=mode, launch_us=2), contract=True)
            )
            rule = dict(capability="launch", request="one", phase="prefill")
            self.assertFalse(list(missing(x.pricing, [dict(rule, level="observed")])))
            self.assertEqual(bool(list(missing(x.pricing, [rule]))), mode == "shadow")
            self.assertTrue(list(missing(x.pricing, [dict(rule, request="absent")])))

    def test_agent_binding(self):
        from dataclasses import asdict

        items = [
            dict(
                asdict(x),
                vision=pm.setups["vision"]["experiment"]["multimodal"]["vision"],
                image_id="shared",
                adapter="a",
            )
            for x in pm.agent_trace
        ]
        x = predict(
            "agent", dict(inputs=dict(adapters=[dict(id="a", rank=4)])), requests=items
        )
        events = x.metrics["inputs"]["events"]
        self.assertEqual(events[0]["templates"], ["p"])
        self.assertEqual(events[0]["ids"], ["0/0/p"])
        self.assertEqual(events[0]["adapter_rows"], {"a": 20})
        self.assertEqual(x.metrics["inputs"]["image_count"], 1)

    def test_adapter_counts(self):
        def quote(*counts):
            adapters = [
                dict(id=str(i), rank=4, requests=n) for i, n in enumerate(counts)
            ]
            return predict(
                "continuous", experiment=dict(multimodal=dict(adapters=adapters))
            ).metrics["inputs"]["events"][0]["adapter_rows"]

        self.assertEqual(quote(1), {"0": 16})
        self.assertEqual(quote(1, 1), {"0": 16, "1": 16})
        with self.assertRaisesRegex(ValueError, "requests"):
            quote(1, 2)

    def test_pricing_paths(self):
        for route, flag in (("continuous", "speculation"), ("open_pd", "paths")):
            x = pm.run(route, flag)
            self.assertIn(flag, x.pricing["applied"])
            self.assertTrue(any(e["capability"] == flag for e in x.pricing["evidence"]))
            self.assertNotIn(flag, pm.run(route, "priced").pricing["applied"])

    def test_lease(self):
        for route in ("stream", "continuous"):
            cfg = dict(
                arena=dict(
                    mode="simultaneous",
                    leases=[dict(storage="x", bytes=4194304, start=0, end=10)],
                ),
                contract=True,
            )
            x = predict(route, cfg)
            self.assertTrue(x.metrics["contract"]["memory"]["checked"])
            self.assertEqual(
                x.timeline[0]["integrated_memory"][0]["lease_extent_bytes"], 4194304
            )

    def test_guard(self):
        cfg = dict(
            timeline=dict(
                reservations=[dict(resource="sm/0", start_ms=0, end_ms=1, fraction=1)]
            )
        )
        for r in pm.cases:
            x = predict(r, cfg)
            self.assertEqual(bool(x.pricing["uncovered"]), r == "static")

    def covers(self, flag, routes=None, metric=None):
        for route in routes or list(pm.cases)[1:]:
            with self.subTest(route=route, flag=flag):
                row = pm.case(route, flag, pm.score(pm.run(route, "priced")))
                self.assertEqual(row["status"], "checked", row["reason"])
                if metric:
                    self.assertIn(metric, row["changed"])

    def test_output(self):
        self.covers("sampling", metric="ttft_ms")

    def test_lifetime(self):
        self.covers("lifetime", metric="peak_gib")
        x = predict(
            "continuous",
            experiment=dict(
                lifetime=dict(
                    axis="clock", allocations=[dict(bytes=4096, start=0, end=1)]
                )
            ),
        )
        self.assertEqual(
            x.timeline[0]["integrated_memory"][0]["lease_extent_bytes"], 4096
        )

    def test_formats(self):
        self.covers("formats", metric="ttft_ms")
        x = pm.run("continuous", "formats")
        t = x.metrics["dynamic_events"][0]["formats"][0]
        self.assertEqual(t["count"], 2)
        self.assertGreater(t["conversion_ms"][0], 0)

    def test_locality(self):
        self.covers("locality", metric="ttft_ms")
        cfg = dict(
            kernels=[dict(writes={"a": 8}), dict(reads={"b": 8}), dict(reads={"a": 8})],
            l2_bytes=8,
            writeback=True,
        )
        rows = predict("continuous", experiment=dict(locality=cfg)).metrics[
            "dynamic_events"
        ][0]["locality"]
        self.assertEqual(rows[1]["writeback_bytes"], 8)
        self.assertEqual(rows[2]["hit_bytes"], 0)

    def test_pipeline(self):
        self.covers("pipeline")
        x = predict("continuous", experiment=dict(pipeline=dict(batches=[1, 2])))
        self.assertEqual([len(t["lanes"]) for t in x.timeline[:2]], [1, 2])
        with self.assertRaisesRegex(ValueError, "batches"):
            predict(
                "continuous",
                experiment=dict(pipeline=dict(batches=[1], streaming=True)),
            )

    def test_graph(self):
        self.covers("graph", ["open", "stream"], "ttft_ms")

        def graph(ms):
            return predict(
                "stream",
                experiment=dict(
                    pipeline=dict(microbatch_size=1, streaming=True),
                    graph=dict(prefill=[dict(id="a", ms=ms), dict(id="b", ms=0.5)]),
                ),
            ).requests[0]["ttft_ms"]

        self.assertAlmostEqual(graph(5) - graph(1), 4)
        with self.assertRaisesRegex(ValueError, "cycle"):
            predict(
                "continuous",
                experiment=dict(graph=dict(prefill=[dict(id="c", ms=1, deps=["c"])])),
            )

    def test_network(self):
        self.covers("network", metric="ttft_ms")

        def run(link):
            cfg = dict(
                links={"tx": 1, "rx": 1},
                flows=[
                    dict(id=str(i), bytes=1000000, paths=[[k]])
                    for i, k in enumerate(("tx", link))
                ],
            )
            return predict("continuous", experiment=dict(network=cfg)).metrics[
                "dynamic_events"
            ][0]["network"]

        self.assertEqual(run("tx")["ms"], 2)
        self.assertEqual(run("rx")["ms"], 1)

    def test_pool_windows(self):
        for route in ("pd", "open_pd", "prefix", "agent"):

            def run(card):
                cfg = dict(
                    timeline=dict(
                        reservations=[
                            dict(resource="sm/" + str(card), start_ms=0, end_ms=1)
                        ]
                    ),
                    contract=True,
                )
                return predict(route, cfg).requests[0]["ttft_ms"]

            self.assertAlmostEqual(run(0) - run(100), 1)
            x = predict(
                route,
                dict(
                    arena=dict(
                        mode="simultaneous",
                        leases=[dict(start=0, end=10, bytes=4194304)],
                    ),
                    contract=True,
                ),
            )
            self.assertTrue(x.metrics["contract"]["memory"]["checked"])

    def test_vision(self):
        self.covers("vision", ["open", "open_pd"], "ttft_ms")
        for route in ("open", "open_pd"):
            x = pm.run(route, "vision")
            self.assertEqual(x.metrics["inputs"]["image_count"], 5)
            self.assertEqual(x.metrics["inputs"]["inserted_tokens"], 20)

    def test_open_adapters(self):
        self.covers("lora", ["open", "open_pd"], "ttft_ms")
        for route in ("open", "open_pd"):
            cfg = dict(
                adapters=[dict(id="a", cold=True, rank=4)], adapter_capacity_bytes=4096
            )
            x = predict(route, experiment=dict(multimodal=cfg))
            self.assertEqual(
                x.metrics["inputs"]["loaded_bytes"], 4096 if route == "open" else 8192
            )
            self.assertEqual(
                sum(
                    sum(e["adapter_rows"].values())
                    for e in x.metrics["inputs"]["events"]
                ),
                95,
            )

    def test_dag_images(self):
        from dataclasses import asdict

        self.covers("vision", ["prefix", "agent"], "ttft_ms")
        for route in ("prefix", "agent"):
            self.assertEqual(
                pm.run(route, "vision").metrics["inputs"]["image_count"], 1
            )
            rows = [asdict(x) for x in pm.agent_trace]
            rows[1]["vision"] = pm.setups["vision"]["experiment"]["multimodal"][
                "vision"
            ]
            x = predict(route, requests=rows, **pm.setups["vision"])
            self.assertEqual(x.metrics["inputs"]["image_count"], 2)
            rows[1]["cache_namespace"] = "other"
            with self.assertRaises(ValueError):
                predict(route, requests=rows, **pm.setups["vision"])

    def test_combo(self):
        exp = {}
        for key in (
            "formats",
            "lifetime",
            "locality",
            "sampling",
            "network",
            "pipeline",
            "graph",
        ):
            exp.update(pm.setups[key]["experiment"])
        for r in ("continuous", "pd", "open", "open_pd"):
            x = predict(r, dict(contract=True), experiment=exp)
            self.assertTrue(x.metrics["dynamic_events"])
            self.assertEqual(x.metrics["contract"]["status"], "checked")

    def test_limits_negative(self):
        import csv

        with (Path(__file__).resolve().parents[1] / "docs/data/paths-v215.csv").open(
            encoding="utf8"
        ) as f:
            limits = [r for r in csv.DictReader(f) if r["status"] == "unsupported"]
        self.assertEqual(len(limits), 50)
        for r in limits:
            flag = r["setting"]
            with self.subTest(case=(r["route"], flag)):
                with self.assertRaises(ValueError):
                    pm.run(r["route"], flag, invalid=True)

    def test_request_cache(self):
        from ifsim.hardware.cache_state import partition, Sets
        from ifsim.planner.integration import Transactions

        self.assertEqual(
            dict(partition(2064, {"b": 2048, "a": 16})), {"a": 16, "b": 2048}
        )
        cfg = dict(state="cold", l2_bytes=4096, ways=1, history_page_bytes=64)
        cache = Sets(Transactions(**cfg))
        cache.access("a", 32, True, True)
        self.assertEqual(cache.access("b", 32, False, True)[2], 32)
        x = predict("continuous", dict(transactions=cfg, contract=True))
        self.assertTrue(x.metrics["contract"]["status"] == "checked")

    def test_rank_pages(self):
        from ifsim.operators.access import rank_runs

        self.assertEqual(rank_runs([(0, 4), (8, 12)], 2, 4, ()), [[(0, 8)], []])
        self.assertEqual(rank_runs([(0, 8)], 2, 4, ()), [[(0, 4)], [(0, 4)]])
        x = s.predict(
            pm.M,
            s.Plan(cp=2),
            prompt=64,
            output=3,
            device=pm.B,
            block=8,
            attention_backend="paged",
            integrated=dict(access=dict(rank_pages=True), trace=True),
        )
        self.assertIn("critical_kv_rank", str(x.execution["integrated_trace"]))

    def test_joint_replay(self):
        x = predict(
            "continuous",
            dict(
                fusion=dict(replay_top=3),
                transactions=dict(state="cold", l2_bytes=65536),
                operators=True,
                access=True,
                contract=True,
            ),
            performance_model="hardware_aware",
        )
        t = x.timeline[0]["integrated"]
        self.assertEqual(t["replay_candidates"], 3)
        self.assertGreaterEqual(t["replay_gain_ms"], 0)
        self.assertEqual(t["replay_exhaustive"], 0)

    def test_hybrid(self):
        a = predict("continuous", dict(operators=dict(hybrid=True), trace=True))
        b = predict(
            "continuous",
            dict(operators=dict(hybrid=True, dependency_ns=100), contract=True),
        )
        self.assertGreater(b.requests[0]["ttft_ms"], a.requests[0]["ttft_ms"])
        self.assertGreater(b.timeline[0]["integrated"]["dependency_ms"], 0)
        self.assertIn("deps", str(b.timeline[0]["integrated_trace"]["kernels"]))

    def test_expert_nodes(self):
        from dataclasses import replace

        model = replace(pm.M, experts=8, top=2, expert_dim=256)
        cfg = dict(
            routing=dict(
                request_routes={"one": [[0, 1]], "two": [[2, 3]]}, capacity_factor=8
            )
        )
        x = s.predict(
            model,
            s.Plan(batch=2),
            requests=pm.req,
            device=pm.B,
            integrated=cfg,
            experiment=dict(speculation=dict(k=2, acceptance=0)),
        )
        report = x.metrics["routing"]
        self.assertEqual(report["assignments"], report["accepted"] + report["dropped"])
        self.assertGreater(report["assignments"], 2 * 19 * 2 * 2)
        self.assertEqual(report["blocks"][0]["request_nodes"][0][0][0], "one")

    def test_release_fence(self):
        cfg = dict(
            contract=True,
            arena=dict(
                mode="simultaneous",
                retire_us=1000,
                allocations=[dict(bytes=8192, start=0, end=1)],
            ),
        )
        for r in ("continuous", "pd", "prefix"):
            x = predict(r, cfg)
            held = [
                e.get("lease_extent_bytes", 0)
                for t in x.timeline
                for e in t.get("integrated_memory", ())
            ]
            self.assertGreaterEqual(max(held), 8192)
            self.assertEqual(x.metrics["contract"]["status"], "checked")

    def test_sequence(self):
        from test_control_review import run, split

        cfg = dict(
            control=dict(windows=2, sequences=True, chunks=[4, 16], prior_qps=1000)
        )
        a = run(**split, integrated=cfg).metrics["runs"][0]["control"]
        self.assertEqual(len(a[0]["sequence"]), 2)
        self.assertEqual(len(a[0]["candidates"]), a[0]["total"])
        self.assertEqual(a[0]["regret"], [0, 0, 0])
        self.assertEqual(a[0]["selected"], a[0]["sequence"][0][0])
        self.assertEqual(len(a[-1]["sequence"]), 1)

    def test_candidate(self):
        winners = []
        for mode in ("certify",):
            rows = s.search(
                pm.M,
                1,
                batches=[1, 2],
                prompt=16,
                output=4,
                device=pm.B,
                objective="good_token_throughput",
                **{mode: dict(plans=[{}], keep=1)},
            )
            record = rows[0].extensions["certificate"]["cases"]["base"][0]["candidate"]
            self.assertIsNone(record["joules"])
            self.assertAlmostEqual(record["physical_tps"], record["good_token_tps"])
            winners.append(rows[0].plan.batch)
        self.assertEqual(len(set(winners)), 1)

    def test_stability(self):
        def scan(n):
            log = []
            rows = s.search(
                pm.M,
                1,
                batches=[2],
                device=pm.B,
                prompt=16,
                output=4,
                traffic=pm.traffic,
                objective="sustainable_qps",
                qps_values=[1000, 2000],
                certify=dict(
                    plans=[{}],
                    log=log,
                    stability=dict(windows_ms=[10], min_tail=n, max_slope_qps=0),
                ),
            )
            return rows, log

        rows, log = scan(3)
        self.assertTrue(rows)
        self.assertEqual(log[0]["qps_grid"]["feasible"], 2000)
        self.assertEqual(log[0]["cases"]["window/10"][0]["stability"]["samples"], 10)
        rows, log = scan(100)
        self.assertFalse(rows)
        self.assertEqual(log[0]["qps_grid"]["unresolved"], [1000, 2000])

    def test_pd_transfer_fences(self):
        for resource in ("dma/0", "nic/1", "hbm/1", "fabric"):
            cfg = dict(
                timeline=dict(
                    reservations=[dict(resource=resource, start_ms=0, end_ms=1)]
                ),
                contract=True,
            )
            x = predict("pd", cfg)
            self.assertGreater(x.requests[0]["end_ms"], 1.0)
            self.assertEqual(x.metrics["contract"]["status"], "checked")

    def test_shared_link(self):
        net = dict(links={"direct": 10}, paths=[dict(kind="pd", links=["direct"])])
        x = predict("pd", dict(network=net, contract=True), **pm.setups["network"])
        self.assertGreaterEqual(x.metrics["path_bytes"]["path/direct"], 1024)
        with self.assertRaisesRegex(ValueError, "bandwidth"):
            predict(
                "pd",
                dict(network=dict(net, links={"direct": 1})),
                **pm.setups["network"],
            )

    def test_tile_cache(self):
        from ifsim.hardware.stages import service
        from ifsim.planner.integration import Buffering

        for k in (32, 63, 256):
            for padded in (True, False):
                cfg = Buffering(staged=True, queue_depth=2, loader_fraction=0.2)
                args = (cfg, k, 32, 3, 0.008, 0.001, 0.01, 0.003, 0.004, 0.002)
                old, trace = service(*args, padded=padded, trace=True)
                self.assertTrue(trace)
                self.assertEqual(service(*args, padded=padded), (old, []))

    def test_different_history(self):
        req = [s.Request("short", 16, 3), s.Request("long", 2048, 3)]
        cfg = dict(transactions=dict(state="cold", l2_bytes=2**20), trace=True)
        for order in (req, req[::-1]):
            x = predict("continuous", cfg, requests=order)
            groups = [
                k["lane_history"]
                for k in x.timeline[1]["integrated_trace"]["kernels"]
                if "lane_history" in k
            ]
            self.assertTrue(groups)
            self.assertTrue(all(len(g) == 1 for g in groups))
            self.assertEqual(set().union(*groups), {"long", "short"})

    def test_certify_committed(self):
        for route, flag, cap in (
            ("agent", "lora", "lora"),
            ("open_pd", "paths", "paths"),
            ("continuous", "speculation", "speculation"),
            ("prefix", "snapshots", "snapshots"),
        ):
            opts = dict(pm.cases[route], **pm.setups[flag])
            cfg = opts.pop("integrated", {})
            log = []
            win = s.search(
                pm.M,
                2,
                batches=[1 if route in ("prefix", "agent") else 2],
                block=8,
                prompt=16,
                output=4,
                device=pm.B,
                **opts,
                integrated=dict(cfg, contract=True),
                certify=dict(
                    plans=[{}],
                    log=log,
                    evidence=[dict(capability=cap, level="checked")],
                ),
            )
            self.assertEqual(bool(win), cap != "snapshots")
            if not win:
                self.assertIn("snapshots@checked", str(log[0]["reasons"]))

    def test_dsa_hotspot(self):
        from test_context_composition import DSA

        def price(pos):
            x = s.predict(
                DSA,
                s.Plan(cp=2),
                device=pm.B,
                prompt=128,
                output=2,
                block=4,
                attention_backend="paged",
                integrated=dict(
                    access=dict(rank_pages=True, selected_positions=pos),
                    operators=dict(hybrid=True),
                    contract=True,
                ),
            )
            step = next(
                k
                for k in x.execution["integrated_trace"][-1]["kernels"]
                if k["name"] == "mla_decode"
            )
            return x.tpot_ms, step["rank_history_bytes"]

        base, a = price(list(range(14)))
        hot, b = price([8 * (n // 4) + n % 4 for n in range(14)])
        self.assertEqual(sum(a), sum(b))
        self.assertGreater(max(b), max(a))
        self.assertGreater(hot, base)

    def test_dispatch_caps(self):
        for route in list(pm.cases)[1:]:
            x = pm.run(route, "pipeline", True)
            limits = [e for e in x.pricing["evidence"] if e["capability"] == "pipeline"]
            self.assertTrue(limits)
            self.assertTrue(all(0 < e["work"] <= e["cap"] for e in limits))

    def test_aux_scope(self):
        from ifsim.planner.evidence import missing

        x = predict(
            "continuous",
            dict(contract=True),
            experiment=dict(
                multimodal=dict(adapters=[dict(id="A", rank=4, requests=1)])
            ),
        )
        for key in ("one", "two"):
            absent = list(
                missing(
                    x.pricing, [dict(capability="lora", request=key, level="checked")]
                )
            )
            self.assertEqual(bool(absent), key == "two")

    def test_published_controls(self):
        import csv
        from collections import Counter

        folder = Path(__file__).resolve().parents[1] / "docs/data"

        def data(name):
            with (folder / name).open(encoding="utf8") as f:
                return {(r["route"], r["setting"]): r for r in csv.DictReader(f)}

        prior = data("paths-v215.csv")
        latest = data("paths-v222.csv")
        changed = data("paths-v222-resolved.csv")
        self.assertEqual(set(latest), set(prior))
        self.assertEqual(
            set(changed), {k for k, r in prior.items() if r["status"] == "unsupported"}
        )
        self.assertEqual(
            Counter(r["status"] for r in latest.values()), {"checked": 376, "legacy": 8}
        )
        import json

        proofs = json.loads(
            (folder / "paths-v222-evidence.json").read_text(encoding="utf8")
        )
        self.assertEqual(set(proofs), {f"R{i:02d}" for i in range(1, 51)})
        for i, (key, r) in enumerate(changed.items(), 1):
            self.assertEqual(r["review_id"], f"R{i:02d}")
            proof = proofs[r["review_id"]]
            self.assertEqual(key, (proof["route"], proof["setting"]))
            self.assertEqual(r["negative_reason"], proof["rejection"])
            self.assertTrue(proof["rejection"])
            self.assertEqual(proof["original"], pm.overrides(r["setting"]))
            self.assertEqual(proof["invalid"], pm.ILLEGAL[r["setting"]])
            self.assertTrue(proof["committed"])
            self.assertEqual(r["previous_reason"], prior[key]["reason"])
            self.assertEqual(r["external"], "0")
            self.assertEqual(
                latest[key],
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("previous_reason", "review_id", "negative_reason")
                },
            )

    def test_copy_assets(self):
        from dataclasses import replace, asdict

        agent = replace(pm.agent, copies=2)
        anonymous = predict("agent", agent=agent, **pm.setups["vision"])
        self.assertEqual(anonymous.metrics["inputs"]["image_count"], 2)
        rows = [asdict(x) for x in pm.agent_trace]
        rows[0].update(
            vision=pm.setups["vision"]["experiment"]["multimodal"]["vision"],
            image_id="asset",
        )
        shared = predict("agent", agent=agent, requests=rows)
        self.assertEqual(shared.metrics["inputs"]["image_count"], 1)

    def test_service_evidence(self):
        from ifsim.planner.evidence import missing

        for route in pm.cases:
            with self.subTest(route=route):
                host = pm.run(route, "host", True)
                rule = dict(capability="host", phase="ingress", level="checked")
                self.assertFalse(list(missing(host.pricing, [rule])))
                self.assertTrue(
                    list(missing(host.pricing, [dict(rule, phase="delivery")]))
                )
                life = pm.run(route, "arena", True)
                self.assertFalse(
                    list(
                        missing(
                            life.pricing,
                            [dict(capability="arena", stage=0, unit="bytes")],
                        )
                    )
                )
                self.assertTrue(
                    list(missing(life.pricing, [dict(capability="arena", stage=9)]))
                )
                if route != "static":
                    delivery = pm.run(route, "sampling", True)
                    rid = delivery.requests[0]["id"]
                    rule.update(phase="delivery", request=rid)
                    self.assertFalse(list(missing(delivery.pricing, [rule])))
                    self.assertTrue(
                        list(missing(delivery.pricing, [dict(rule, request="absent")]))
                    )

    def test_client_changes_selection(self):
        def select(setting):
            records = []
            plans = s.search(
                pm.M,
                1,
                device=pm.B,
                prompt=16,
                output=4,
                batches=[1, 2, 4],
                objective="good_token_throughput",
                max_tpot_ms=0.15,
                integrated=dict(contract=True),
                experiment=pm.setups[setting].get("experiment"),
                certify=dict(plans=[{}], multiple=2, keep=1, log=records),
            )
            return plans[0].plan.batch, records

        self.assertEqual(select("priced")[0], 4)
        chosen, log = select("sampling")
        self.assertEqual(chosen, 1)
        self.assertEqual(
            [r["reasons"] for r in log],
            [[], ["base/max_tpot_ms"], ["base/max_tpot_ms"]],
        )

    def test_participation_registry(self):

        for route in pm.cases:
            x = pm.run(route, "operators", True)
            p = x.pricing["participation"]
            self.assertEqual(p["mode"], "integrated")
            self.assertGreaterEqual(p["summary"]["enabled"], 1)
            self.assertTrue(p["models"]["operators"]["scheduled"])
            self.assertIn("end_to_end", p["models"]["operators"])
            legacy = pm.run(route, "defaults")
            self.assertEqual(legacy.pricing["participation"]["mode"], "legacy")
        x = pm.run("continuous", "snapshots", True)
        self.assertIn("snapshots", x.pricing["participation"]["models"])
        self.assertIn(
            x.pricing["participation"]["models"]["snapshots"]["impact"],
            ("memory_or_structure", "timing_or_capacity", "none"),
        )

    def test_unified_clock(self):

        for route in pm.cases:
            x = pm.run(route, "operators", True)
            clock = x.pricing["clock_trace"]
            self.assertIn(clock["clock"], ("phase", "unified"))
            self.assertGreaterEqual(clock["critical_ms"], 0)
            self.assertEqual(clock["events"], len(clock["spans"]))
        a = pm.run("continuous", "priced", True)
        b = pm.run("continuous", "host", True)
        self.assertGreaterEqual(
            b.pricing["clock_trace"]["critical_ms"],
            a.pricing["clock_trace"]["critical_ms"],
        )

    def test_attribution(self):
        for route in pm.cases:
            x = pm.run(route, "operators", True)
            a = x.pricing["attribution"]
            self.assertIn("metrics", a)
            self.assertIn("evidence_work", a)
            self.assertIn("critical_spans", a)
            self.assertIn("causal_contract", a)
        x = pm.run("continuous", "host", True)
        self.assertGreater(x.pricing["attribution"]["evidence_work"].get("host", 0), 0)

    def test_runtime_factors(self):
        from ifsim.hardware.runtime import RuntimeFactor

        f = RuntimeFactor(occupancy=0.5, clock=0.9, hbm=0.8)
        self.assertAlmostEqual(f.rates()["tensor"], 0.45)
        x = pm.run("continuous", "operators", True)
        self.assertEqual(x.pricing["hardware_runtime"]["source"], "theoretical")
        self.assertIn("rates", x.pricing["hardware_runtime"])

    def test_resource_arbitration(self):
        from ifsim.execution_engine.arbitration import window_overlaps

        x = pm.run("continuous", "host", True)
        a = x.pricing["resource_arbitration"]
        self.assertEqual(a["source"], "committed_event_clock")
        self.assertIn("events", a)
        self.assertEqual(window_overlaps([], [])["events"], 0)

    def test_advanced_theory_modules(self):
        from ifsim.model.lowering import lower
        from ifsim.execution_engine.graph_runtime import evaluate
        from ifsim.planner.fusion_search import candidates
        from ifsim.distributed.parallel_search import select
        from ifsim.distributed.collective_model import collective
        from ifsim.serving.cache_pipeline import choose
        from ifsim.serving.agent_runtime import summarize
        from ifsim.planner.robust import bounds
        from ifsim.planner.global_search import pareto
        from ifsim.planner.conflicts import explain
        from ifsim.validation.calibration import interval
        from ifsim.validation.coverage import summarize as coverage

        self.assertGreater(lower(pm.M)["kernels"], 0)
        self.assertEqual(evaluate([(1,)], [(1,)])["hit_rate"], 1)
        self.assertTrue(candidates([[{"ms": 1}, {"ms": 2}]], 2)["candidates"])
        self.assertTrue(select(8)["candidates"])
        self.assertGreater(collective(1024, 2, 100)["ms"], 0)
        self.assertIn(choose(4, 8, 1, 1, 2)["choice"], ("read", "recompute"))
        self.assertGreater(summarize([{"level": 0, "ms": 1}])["tool_ms"], 0)
        self.assertGreater(bounds([1, 2, 3])["upper"], 0)
        self.assertEqual(
            len(
                pareto(
                    [
                        {"ttft_ms": 1, "tpot_ms": 1, "cost": 2},
                        {"ttft_ms": 2, "tpot_ms": 2, "cost": 3},
                    ]
                )
            ),
            1,
        )
        self.assertEqual(explain(["x"])["count"], 1)
        self.assertEqual(interval(10, 0.1)["upper"], 11)
        self.assertEqual(coverage({"models": {}})["enabled"], 0)

    def test_freeze_contract(self):

        for route in pm.cases:
            x = pm.run(route, "operators", True)
            p = x.pricing
            self.assertIn("coverage", p)
            self.assertIn("freeze", p)
            self.assertTrue(p["freeze"]["api_compatible"])
            self.assertTrue(p["freeze"]["pure_theory"])
            self.assertEqual(
                p["coverage"]["enabled"], p["participation"]["summary"]["enabled"]
            )

    def test_fine_model_registry(self):
        for route in pm.cases:
            x = pm.run(route, "operators", True)
            self.assertIn("fine_models", x.pricing)
            self.assertIn("parallel", x.pricing["fine_models"])
        x = pm.run("prefix", "priced", True)
        self.assertEqual(x.pricing["fine_models"]["cache"]["active"], True)
        self.assertIn("total_ms", x.pricing["fine_models"]["cache"])
        a = pm.run("agent", "priced", True)
        self.assertIn("tool_ms", a.pricing["fine_models"]["agent"])

    def test_sensitivity_and_evidence_api(self):
        from ifsim.planner.sensitivity import compare
        from ifsim.planner.evidence_api import normalize, require

        a = pm.run("continuous", "priced")
        b = pm.run("continuous", "sampling")
        s = compare(a, b)
        self.assertIn("ttft_ms", s["changed"])
        self.assertTrue(s["sensitive"])
        self.assertEqual(normalize(b.pricing)["applied"], tuple(b.pricing["applied"]))
        self.assertTrue(require(b.pricing)["ok"])

    def test_strict_uncovered(self):
        cfg = dict(
            timeline=dict(
                reservations=[dict(resource="unknown/0", start_ms=0, end_ms=1)]
            ),
            strict_uncovered=True,
            contract=True,
        )
        with self.assertRaises(Exception):
            predict("continuous", integrated=cfg)

    def test_unified_evidence_contract(self):
        from ifsim.planner.evidence_api import require

        for mode in ("certify",):
            log = []
            rows = s.search(
                pm.M,
                1,
                device=pm.B,
                batches=[1],
                prompt=16,
                output=4,
                objective="throughput",
                **{mode: dict(plans=[{}], log=log)},
            )
            self.assertTrue(rows)
            report = log[0]["pricing"]["base"]
            self.assertIn("evidence_contract", report)
            self.assertTrue(require(report)["ok"])

    def test_graph_stream_preemption_and_tiles(self):
        from ifsim.execution_engine.graph_runtime import evaluate
        from ifsim.execution_engine.stream_scheduler import schedule
        from ifsim.execution_engine.preemption import apply
        from ifsim.planner.tile_search import search

        self.assertEqual(evaluate([(1,)], [(1,)])["hit_rate"], 1)
        self.assertEqual(
            schedule([{"kind": "dma", "ms": 1}], 2, 2)["events"][0]["resource_index"], 0
        )
        self.assertTrue(apply([{"start_ms": 0, "end_ms": 2}], 0.5, 0.2)["preempted"])
        self.assertTrue(search([{"ms": 1}], top=1)["candidates"])
        x = s.predict(
            pm.M,
            s.Plan(batch=1),
            device=pm.B,
            prompt=16,
            output=4,
            integrated=True,
            requests=pm.req,
            cuda=s.CudaConfig(copy_streams=2, dma_engines=2),
        )
        self.assertIn("stream_schedule", x.pricing["resource_arbitration"])

    def test_stream_union(self):
        from ifsim.execution_engine.stream_scheduler import overlap

        x = overlap(
            [
                {"kind": "dma", "start_ms": 0, "end_ms": 2},
                {"kind": "dma", "start_ms": 1, "end_ms": 3},
            ]
        )
        self.assertEqual(x["union_ms"]["dma"], 3)

    def test_preemption_cancel(self):
        from ifsim.execution_engine.preemption import cancel

        x = cancel([{"id": "a", "start_ms": 1, "end_ms": 3}], "a")
        self.assertEqual(x["reclaimed_ms"], 2)

    def test_global_fusion_tiles(self):
        from ifsim.planner.fusion_search import global_search

        x = global_search([[{"ms": 1}, {"ms": 2}]], [{"factor": 0.5}], 1)
        self.assertEqual(x["candidates"][0]["score"], 0.5)
        y = pm.run("continuous", "operators", True)
        self.assertIn("fusion_global", y.pricing["fine_models"])

    def test_fine_effect_ledger(self):
        from ifsim.planner.fine_effects import build

        x = build(
            {"graph": {"events": [{"ms": 1}], "total_ms": 1}},
            {"clock_trace": {"spans": []}},
        )
        self.assertEqual(x["version"], 1)
        self.assertIn("graph", x["models"])
        self.assertEqual(x["selected"]["graph"]["ms"], 1)

    def test_kernel_attribution_conserves_clock(self):
        from ifsim.planner.kernel_attribution import assign

        x = assign(
            {"layers": [{"layer": 0, "operators": ["qkv", "attention"]}]},
            [{"start_ms": 0, "end_ms": 2}],
        )
        self.assertEqual(x["kernels"], 2)
        self.assertAlmostEqual(x["total_ms"], 2)
        self.assertAlmostEqual(x["conservation_error"], 0)

    def test_fine_resource_effects(self):
        from ifsim.planner.resource_effects import build

        x = build(
            {"models": {"graph": {"timing_ms": 2}}},
            {"resources": {"sm/0": 4}, "reserved_work_ms": {"sm/0": 1}},
        )
        self.assertEqual(x["resources"]["sm/0"], 4)
        self.assertEqual(x["models"]["graph"]["resource_ms"], 1)
        self.assertTrue(x["models"]["graph"]["capacity_evidence"])

    def test_fine_evidence_contract(self):
        from ifsim.planner.fine_contract import build

        x = build(
            {"lowering": {"unresolved": 0}},
            {"models": {"lowering": {"charged": True, "end_to_end": True}}},
        )
        self.assertTrue(x["strict_ready"])
        self.assertTrue(x["models"]["lowering"]["pure_theory"])

    def test_opt_in_fine_charge(self):
        from ifsim.planner.fine_charge import plan

        charge = plan(
            {"models": {"tiles": {"timing_ms": 2, "source": "theory"}}},
            {"apply": True, "models": ["tiles"], "phase": "prefill"},
        )
        self.assertEqual(charge["prefill_ms"], 2)
        self.assertEqual(charge["decode_ms"], 0)
        self.assertTrue(charge["enabled"])

    def test_opt_in_charge_reaches_prediction(self):
        x = s.predict(
            pm.M,
            s.Plan(batch=1),
            device=pm.B,
            prompt=16,
            output=4,
            integrated=dict(
                fusion=dict(replay_top=1),
                sensitivity=dict(
                    fine_charge=dict(
                        apply=True, models=["fusion_global"], phase="prefill"
                    )
                ),
            ),
        )
        self.assertTrue(x.pricing["fine_charge"]["enabled"])
        self.assertGreater(x.pricing["fine_charge"]["total_ms"], 0)
        self.assertGreater(x.ttft_ms, x.pricing["fine_charge"]["prefill_ms"])

    def test_fine_slo_projection(self):
        from ifsim.planner.fine_projection import project

        x = project(
            type("R", (), {"ttft_ms": 3.0, "tpot_ms": 2.0, "output_tps": 10.0})(),
            {"enabled": True},
            {"output": 4, "target_ttft_ms": 4, "target_tpot_ms": 3},
            {"ttft_ms": 2.0, "tpot_ms": 1.0},
        )
        self.assertEqual(x["delta"]["ttft_ms"], 1)
        self.assertTrue(x["slo"]["ttft"])
        self.assertTrue(x["slo"]["tpot"])

    def test_strict_fine_require(self):
        from ifsim.planner.fine_require import missing

        x = missing(
            {"enabled": True, "selected": ("graph",)},
            {"supported": True},
            {"models": {}},
        )
        self.assertEqual(x, ["fine_charge:graph"])

    def test_metrics_fine_charge_adapter(self):
        from dataclasses import dataclass
        from ifsim.planner.fine_charge import apply_metrics

        @dataclass
        class R:
            metrics: dict

        x = apply_metrics(
            R({"ttft_ms": {"mean": 2, "max": 3}, "elapsed_ms": 10, "goodput_tps": 100}),
            {"output": 4},
            {"enabled": True, "prefill_ms": 1, "decode_ms": 0},
        )
        self.assertEqual(x.metrics["ttft_ms"]["mean"], 3)
        self.assertLess(x.metrics["goodput_tps"], 100)

    def test_metrics_fine_charge_shifts_request_trace(self):
        from dataclasses import dataclass
        from ifsim.planner.fine_charge import apply_metrics

        @dataclass
        class R:
            metrics: dict
            requests: list

        x = apply_metrics(
            R(
                {"ttft_ms": {"mean": 1}, "tpot_ms": {"mean": 1}, "runs": []},
                [{
                    "seed": 0, "token_ms": [1.0, 2.0, 3.0],
                    "ttft_ms": 1.0, "tpot_ms": 1.0,
                    "latency_ms": 3.0, "met": True,
                }],
            ),
            {"output": 3, "target_ttft_ms": 1.5},
            {"enabled": True, "prefill_ms": 1, "decode_ms": 0.5},
        )
        self.assertEqual(x.requests[0]["token_ms"], [2.0, 3.5, 5.0])
        self.assertEqual(x.requests[0]["latency_ms"], 5.0)
        self.assertFalse(x.requests[0]["met"])

    def test_scalar_elapsed_fine_charge(self):
        from dataclasses import dataclass
        from ifsim.planner.fine_charge import apply

        @dataclass
        class R:
            plan: object
            ttft_ms: float
            tpot_ms: float
            output_tps: float
            combined_output_tps: float
            elapsed_ms: float
            extensions: dict

        x = apply(
            R(type("P", (), {"requests": 1})(), 2, 1, 10, 10, 6, {}),
            {"output": 4},
            {"enabled": True, "prefill_ms": 1, "decode_ms": 2},
        )
        self.assertEqual(x.elapsed_ms, 13)

    def test_pareto_reads_fine_search_metrics(self):
        from ifsim.planner.global_search import pareto

        rows = [
            {"id": "base", "pricing": {"fine_search": {"ttft_ms": 3, "tpot_ms": 3, "cost": 2}}},
            {"id": "fine", "pricing": {"fine_search": {"ttft_ms": 2, "tpot_ms": 2, "cost": 2}}},
        ]
        self.assertEqual([x["id"] for x in pareto(rows)], ["fine"])

    def test_fine_robust_bounds(self):
        from ifsim.planner.fine_robust import summarize

        x = summarize(
            {"rows": [{"ttft_ms": 1, "tpot_ms": 2, "output_tps": 10}, {"ttft_ms": 2, "tpot_ms": 3, "output_tps": 8}]}
        )
        self.assertTrue(x["enabled"])
        self.assertEqual(x["ttft_ms"]["max"], 2)

    def test_fine_robust_gate_limits(self):
        from ifsim.planner.fine_gate import failures
        from ifsim.planner.fine_robust import summarize

        robust = summarize(
            {"rows": [{"ttft_ms": 1, "tpot_ms": 2, "output_tps": 10}, {"ttft_ms": 2, "tpot_ms": 3, "output_tps": 8}]},
            limits={"max_ttft_ms": 1.5, "min_output_tps": 9},
            required=True,
        )
        self.assertEqual(robust["violations"], ("max_ttft_ms", "min_output_tps"))
        result = type("R", (), {"pricing": {"fine_robust": robust}})()
        self.assertEqual(failures(result), ["fine_robust:max_ttft_ms", "fine_robust:min_output_tps"])
        with self.assertRaises(ValueError):
            summarize({"rows": []}, confidence=1.1)

    def test_fine_audit_attaches_all_search_evidence(self):
        from ifsim.planner.fine_audit import attach

        x = attach({}, type("R", (), {"pricing": {"fine_search": {"score": 1}, "fine_robust": {"enabled": True}, "fine_charge": {}, "fine_contract": {}}})())
        self.assertEqual(x["fine_search"]["score"], 1)
        self.assertTrue(x["fine_robust"]["enabled"])

    def test_billing_candidate_adds_fine_cost(self):
        from ifsim.planner.billing import candidate

        result = type(
            "R", (), {"pricing": {"fine_search": {"enabled": True, "output_tps": 10}}}
        )()
        bill = {
            "basis": "inventory", "good_tokens": 4, "elapsed_ms": 2,
            "card_ms": {"inventory": {}, "rented": {}},
            "joules": {"inventory": 1, "rented": 1},
            "cost": {"inventory": 3, "rented": 3},
            "cost_per_good": 3,
        }
        x = candidate(result, {}, bill)
        self.assertEqual(x["fine_search"]["cost"], 3)
        plain = type("R", (), {"pricing": {"fine_search": {"enabled": False}}})()
        self.assertNotIn("cost", candidate(plain, {}, bill)["fine_search"])

    def test_fine_search_summary(self):
        from ifsim.planner.fine_search import summarize

        x = summarize(
            type("R", (), {"ttft_ms": 2, "tpot_ms": 1, "output_tps": 10})(),
            {"objective": "latency"},
            {"fine_charge": {"enabled": True}, "fine_projection": {"projected": {}}},
        )
        self.assertTrue(x["enabled"])
        self.assertEqual(x["objective"], "latency")
        self.assertEqual(x["score"], -2)
        self.assertEqual(x["latency_ms"], 129)

    def test_fine_sensitivity_sweep(self):
        from ifsim.planner.fine_sensitivity import sweep

        x = sweep(
            type("R", (), {"ttft_ms": 2, "tpot_ms": 1, "output_tps": 10})(),
            {"enabled": True, "prefill_ms": 1, "decode_ms": 2, "total_ms": 3},
            {"baseline": {"ttft_ms": 2, "tpot_ms": 1}},
            {"output": 4},
        )
        self.assertEqual(len(x["rows"]), 3)
        self.assertTrue(x["monotonic_tpot"])

    def test_fine_contract_is_in_evidence_freeze(self):
        x = pm.run("continuous", "operators", True)
        self.assertIn("fine_contract", x.pricing["evidence_contract"])
        self.assertIn("fine_strict_ready", x.pricing["freeze"])

