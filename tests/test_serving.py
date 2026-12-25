import unittest
from dataclasses import replace

from ifsim import (DEVICES, Model, Plan, Request, ServingConfig, Topology,
                   analyze, predict, search, sensitivity)
from ifsim.schedule import Incompatible

M = Model(256, 2, 4, 2, 64, 512, 1024, 8192, experts=8, top=2, expert_dim=128, shared_dim=128)
P = Plan(ep=2, batch=2)
TRACE = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 8, 1])]
CFG = ServingConfig("online", 8, migration="balance")
OPTS = dict(requests=TRACE, device=DEVICES["b200"], ep_policy="round_robin")


class ServingTests(unittest.TestCase):
    def test_no_lookahead(self):
        for mode in ("fixed", "online"):
            def run(length):
                trace = [Request(str(i), 5, n) for i, n in enumerate([length, 5, 4, 7])]
                return predict(M, P, requests=trace, preemption="none",
                               serving=dict(estimator=mode, initial_output=2, migration="balance"))
            a, b = run(4), run(20)
            self.assertEqual(a.timeline[:3], b.timeline[:3])
            self.assertEqual(a.timeline[0]["reserved_pages"], 24)
            self.assertEqual(a.timeline[2]["reserved_pages"], 32)
            self.assertEqual(a.timeline[2]["predicted_outputs"]["0"], 4)

    def test_online_conditional_quantile(self):
        trace = [Request(str(i), 3, n) for i, n in enumerate([1, 3, 4])]
        trace.append(Request("late", 2, 6, 10, predicted_output=7))
        r = predict(M, Plan(batch=3), requests=trace, serving=dict(estimator="online", quantile=.5))
        late = [row for row in r.timeline if row["start_ms"] >= 10]
        self.assertEqual([x["predicted_outputs"]["late"] for x in late], [3, 3, 3, 4, 7, 7])
        self.assertEqual(late[0]["history_count"], 3)
        self.assertEqual(r.requests[-1]["initial_prediction"], 3)

    def test_dp_history_isolation(self):
        trace = [Request("a", 4, 2), Request("b", 4, 5),
                 Request("c", 4, 1, 10), Request("d", 4, 1, 10)]
        r = predict(M, Plan(dp=2), requests=trace, serving=dict(estimator="online"))
        self.assertEqual([x["initial_prediction"] for x in r.requests], [128, 128, 2, 5])

    def test_migration_does_not_see_stop_label(self):
        other = [replace(r, output=30) if r.id == "0" else r for r in TRACE]
        a = predict(M, P, **OPTS, serving=CFG)
        b = predict(M, P, **dict(OPTS, requests=other), serving=CFG)
        self.assertEqual(a.timeline[:7], b.timeline[:7])
        self.assertIsNotNone(a.timeline[1]["migration"]["event"])

    def test_copy_and_progress(self):
        r = predict(M, P, **OPTS, serving=replace(CFG, startup_us=10), block=4)
        row = r.timeline[1]
        e = row["migration"]["event"]
        self.assertEqual((e["source"], e["destination"], e["rows"], e["pages"]), (0, 1, 5, 2))
        self.assertEqual(e["bytes"], 5*2*2*2*64*2)
        self.assertEqual(e["destination_stage"]["cache"], 8*1024)
        self.assertAlmostEqual(row["ms"], max(row["ep"]["source_ms"])+.01+e["hbm_ms"]+e["link_ms"])
        self.assertAlmostEqual(row["ms"], sum(row["ops_ms"].values()))
        self.assertAlmostEqual(row["ms"], r.requests[0]["token_ms"][1]-r.requests[0]["token_ms"][0])
        self.assertEqual(r.metrics["migration"]["count"], 1)
        self.assertEqual([len(x["token_ms"]) for x in r.requests], [8, 1, 8, 1])
        self.assertEqual((r.preemptions, r.recomputed_tokens), (0, 0))
        self.assertEqual(row["ep"]["source_tokens"], (1, 1))

    def test_tp_pp_window_and_fabric(self):
        p = Plan(tp=2, ep=2, pp=2, batch=2)
        r = predict(replace(M, window=3), p, **OPTS, serving=CFG, kv_dtype="int8",
                    kv_group_size=32, topology=Topology(2, 50, 25), block=2)
        e = r.timeline[1]["migration"]["event"]
        self.assertTrue(e["inter_node"])
        self.assertEqual(e["rows"], 3)
        self.assertEqual(e["bytes"], 3*2*2*2*68)
        self.assertAlmostEqual(e["link_ms"], 1000*e["bytes"]/2/Topology(2, 50, 25).network_rate(p))

    def test_cost_and_deadline(self):
        cfg = replace(CFG, migration="cost_aware", initial_output=128)
        cheap = predict(M, P, **OPTS, serving=cfg)
        self.assertGreater(cheap.timeline[1]["migration"]["event"]["estimated_gain_ms"], 0)
        for reason, opts in [("cost", {}), ("deadline", dict(target_tpot_ms=.5))]:
            r = predict(M, P, **OPTS, **opts, serving=replace(cfg, startup_us=1000))
            self.assertEqual(r.metrics["migration"]["count"], 0)
            self.assertIn(reason, r.timeline[1]["migration"]["rejected"])
            self.assertEqual(r.requests[0]["ep_rank"], 0)

    def test_capacity_and_renewal(self):
        trace = [Request(str(i), n, 1 if n == 1 else 3) for i, n in enumerate([4, 10, 4, 1, 4, 1])]
        r = predict(M, Plan(ep=2, batch=3), requests=trace, ep_policy="round_robin",
                    max_cache_pages=13, serving=CFG)
        self.assertIn("capacity", r.timeline[1]["migration"]["rejected"])
        with self.assertRaises(Incompatible):
            predict(M, Plan(batch=2), requests=TRACE[:1], max_cache_pages=5,
                    preemption="none", serving=dict(estimator="fixed", initial_output=1))

    def test_planner(self):
        rows = search(M, 2, batches=[2], ep_sizes=[2], **OPTS, serving=CFG,
                      migration_policies=["off", "balance"])
        self.assertEqual({r.metrics["migration"]["count"] for r in rows}, {0, 1})
        s = sensitivity(M, P, "migration", ["off", "balance"], **OPTS, serving=CFG)
        self.assertEqual([x["metrics"]["migration"]["count"] for x in s], [0, 1])
        self.assertEqual(analyze(M, P, **OPTS, serving=CFG)["prediction"]["execution"]["serving"]["initial_output"], 8)

    def test_validation(self):
        for opts in (dict(estimator="future"), dict(quantile=0), dict(startup_us=-1),
                     dict(cooldown=True), dict(initial_output=0), dict(migration="dp")):
            with self.assertRaises(ValueError):
                ServingConfig(**opts)
        with self.assertRaises(ValueError):
            Request("x", 2, 3, predicted_output=0)
        with self.assertRaises(Incompatible):
            predict(M, Plan(), **OPTS, serving=CFG)
