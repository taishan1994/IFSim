"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


class PolicyReceipt(unittest.TestCase):
    def test_provenance_and_required(self):
        plain = run()
        off = run(integrated=False)
        self.assertEqual(plain, off)
        self.assertEqual(plain.pricing["source"], "omitted")
        self.assertEqual(off.pricing["source"], "explicit")
        self.assertEqual(run(integrated={}), run(integrated=True))
        r = run(integrated=dict(required=["buffering", "transactions"]))
        self.assertIn("network", r.pricing["unused"])
        self.assertIn("decode", r.pricing["workers"][0]["phases"])
        with self.assertRaisesRegex(ValueError, "network"):
            run(integrated=dict(required=["network"]))
        with self.assertRaisesRegex(ValueError, "invalid integrated"):
            run(integrated=dict(misspelled=True))
        self.assertEqual(run(), plain)

    def test_nested_workers(self):
        r = run(pd=dict(prefill_device="h100", request_count=2), integrated=dict(host=True))
        self.assertEqual(r.pricing["clock"], "client")
        self.assertEqual({w["device"]["gib"] for w in r.pricing["workers"]}, {80, 180})
        self.assertNotIn("elastic", r.pricing["applied"])

    def test_case_required(self):
        log = []
        rows = s.search(M, 1, batches=[1], prompt=16, output=3, device=B,
                        certify=dict(plans=[{}], log=log, required=["buffering"],
                                     cases={"no_buffer": {"integrated": {"buffering": False}}}))
        self.assertFalse(rows)
        receipt = log[0]["pricing"]
        self.assertEqual(receipt["base"]["source"], "certify.default")
        self.assertEqual(receipt["no_buffer"]["missing"], ["buffering"])
        self.assertEqual(receipt["no_buffer"]["source"], "case")


class TensorInventory(unittest.TestCase):
    def trace(self, m, **kw):
        a = run(m, detailed=True, output=1, integrated=dict(tensors=True, trace=True, fusion=False), **kw)
        b = run(m, detailed=True, output=1, integrated=dict(tensors=True, fusion=False), **kw)
        self.assertEqual((a.ttft_ms, a.peak.total), (b.ttft_ms, b.peak.total))
        return a.execution["integrated_trace"][0]["tensors"]

    def test_hybrid_views_and_lifetime(self):
        from pathlib import Path
        from dataclasses import replace
        q = s.Model.from_hf(Path(__file__).parents[1] / "examples/models/qwen3.8-27b")
        t = self.trace(replace(q, layers=2, layer_types=("linear_attention", "full_attention")))
        first = {x["name"]: x for x in t.values() if x["layer"] == 0}
        second = {x["name"]: x for x in t.values() if x["layer"] == 1}
        self.assertEqual(first["delta_chunk.in"]["logical"], 48*128*128*4)
        self.assertEqual(first["conv1d.in"]["logical"], 10240*4*2)
        self.assertEqual(first["delta_chunk.out"]["storage"], first["delta_chunk.in"]["id"])
        self.assertEqual(second["Q"]["logical"], 16*24*256*2)
        self.assertEqual(second["K"]["logical"], 16*4*256*2)
        for name in "QZKV":
            self.assertEqual(second[name]["storage"], second["qz_kv"]["id"])
            self.assertEqual(second[name]["allocation"], 0)
        self.assertGreaterEqual(second["qz_kv"]["last_use"], second["sigmoid_mul"]["producer"])
        self.assertGreater(first["down"]["last_use"], first["down"]["producer"])

    def test_metadata_experts_and_capacity(self):
        from dataclasses import replace
        t = self.trace(replace(M, experts=8, top=2, expert_dim=256),
                       plan=s.Plan(ep=2), moe=dict(chunks=1), quant="nvfp4")
        first = {x["name"]: x for x in t.values() if x["layer"] == 0}
        self.assertEqual(first["expert_gate_up"]["shape"], (32, 512))
        self.assertEqual(first["expert_gate_up.scales"]["span"], 4*(8*512+4))
        self.assertNotEqual(first["expert_gate_up.scales"]["storage"],
                            first["expert_gate_up.payload"]["storage"])
        no = run(integrated=True)
        cap = int(no.peak.total + 1024)
        a = run(integrated=dict(tensors=dict(alignment=2**20), arena=dict(capacity_bytes=cap)))
        self.assertFalse(a.fits)
        self.assertGreater(a.peak.total, no.peak.total)


class EventOwnership(unittest.TestCase):
    def test_shadow_charge_and_critical_path(self):
        from ifsim.execution_engine.ownership import replay
        from copy import deepcopy
        base = run(integrated=dict(tensors=True))
        for mode in ("shadow", "charge"):
            r = run(integrated=dict(tensors=True, ledger=dict(mode=mode, launch_us=2, allocate_us=1)),
                    theory=dict(verification=dict(strict=True)))
            g = r.extensions["event_ledger"]
            pre = g["submissions"]["phase/0"]
            self.assertAlmostEqual(replay(deepcopy(pre["events"]))["ms"], pre["ms"])
            delta = sum(e["ms"] for e in pre["events"] if e["kind"] in ("launch", "allocation"))
            self.assertGreater(delta, 0)
            self.assertAlmostEqual(r.ttft_ms, base.ttft_ms + (delta if mode == "charge" else 0))
            self.assertAlmostEqual(replay(deepcopy(g["events"]))["ms"], r.ttft_ms + 3*r.tpot_ms)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay([dict(id="a", ms=2), dict(id="a", ms=1)])

    def test_resource_forks_and_queued_microbatches(self):
        from ifsim.execution_engine.events import replay
        for same in (False, True):
            nodes = [dict(id=i, stream=i, ms=2, load={0 if same else i: 1}) for i in range(2)]
            self.assertEqual(replay(nodes)["ms"], 4 if same else 2)
        r = run(plan=s.Plan(batch=2, pp=2), requests=[s.Request("a", 8, 4), s.Request("b", 16, 2)],
                integrated=dict(ledger=dict(mode="charge", launch_us=1)),
                experiment=dict(pipeline=dict(microbatch_size=1, streaming=True)))
        g = r.metrics["event_ledger"]
        self.assertAlmostEqual(r.elapsed_ms, g["ms"])
        self.assertEqual(sum(e["kind"] == "commit" for e in g["events"]), 6)
        self.assertEqual(len(g["submissions"]), len(r.timeline))
        self.assertTrue(any(e.get("queue_ms", 0) > 0 for e in g["events"]))
