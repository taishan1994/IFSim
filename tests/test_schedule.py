import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Topology, analyze, max_batch, predict, search, sensitivity

ROOT = Path(__file__).resolve().parents[1] / "examples" / "models"
Q = Model.from_hf(ROOT / "qwen3.8-27b")
DENSE = Model.from_hf(ROOT / "qwen3-8b")
B200 = DEVICES["b200"]
OPTIONS = dict(prompt=8192, output=1024, device=B200)


class ChunkTests(unittest.TestCase):
    def test_legacy_and_gdn_alias(self):
        r = predict(Q, **OPTIONS)
        self.assertEqual(r.prefill_work, predict(Q, prefill_chunk_size=9000, **OPTIONS).prefill_work)
        self.assertAlmostEqual(r.ttft_ms, 204.8053551553)
        self.assertEqual(predict(Q, chunk=128), predict(Q, gdn_chunk_size=128))
        self.assertEqual(len(predict(Q, chunk=32).chunk_report), 1)

    def test_history_and_state(self):
        a = predict(Q, **OPTIONS)
        b = predict(Q, prefill_chunk_size=2048, **OPTIONS)
        self.assertEqual([s["history"] for s in b.chunk_report], [0, 2048, 4096, 6144])
        self.assertEqual([s["logits_rows"] for s in b.chunk_report], [0, 0, 0, 1])
        self.assertEqual(a.prefill_work["attention.flops"], b.prefill_work["attention.flops"])
        self.assertEqual(b.prefill_work["attention.hbm_bytes"]-a.prefill_work["attention.hbm_bytes"],
                         65536*(2048+4096+6144))
        self.assertEqual(b.prefill_work["state_read_bytes"], 3*147.75*2**20)
        self.assertEqual(b.prefill_work["delta_chunk.state_bytes"], 144*2**20)
        self.assertEqual(a.peak.weights, b.peak.weights)
        self.assertEqual(a.peak.cache, b.peak.cache)
        self.assertEqual(a.peak.activation, 4*b.peak.activation)
        self.assertEqual(a.tpot_ms, b.tpot_ms)
        self.assertEqual(b.prefill_work["matrix_bytes"], 4*48701112320+2542796800)
        self.assertAlmostEqual(sum(s["ms"] for s in b.chunk_report), b.ttft_ms)
        self.assertAlmostEqual(b.ttft_ms, 204.945993709)

    def test_tail_cached_quantized(self):
        r = predict(Q, Plan(batch=2), prompt=13, output=1, cached_tokens=3,
                    prefill_chunk_size=4, logits_to_keep=5, quant="nvfp4", device=B200,
                    kv_dtype="fp8", kv_group_size=128, prefix=2, block=2)
        self.assertEqual([s["query"] for s in r.chunk_report], [4, 4, 2])
        self.assertEqual([s["logits_rows"] for s in r.chunk_report], [0, 6, 4])
        self.assertEqual(r.prefill_work["kv_scale_bytes"], 2*512*(7+11+13))
        self.assertEqual(r.prefill_work["state_read_bytes"], 6*147.75*2**20)
        self.assertEqual(r.prefill_work["attention.flops"], 2*393216*(91-6))
        self.assertIsNone(r.tpot_ms)

    def test_window(self):
        m = replace(DENSE, window=5)
        r = predict(m, prompt=31, output=3, prefill_chunk_size=7)
        self.assertEqual(r.prefill_work["attention.flops"],
                         predict(m, prompt=31).prefill_work["attention.flops"])
        self.assertEqual(r.chunk_report[-1]["query"], 3)

    def test_mixed_budget_and_turnover(self):
        r = predict(Q, Plan(batch=2), prompt=17, output=5, decode_batch=4, decode_history=50,
                    max_num_batched_tokens=12, decode_steps=2)
        self.assertEqual([s["tokens"] for s in r.chunk_report], [12, 12, 12, 6])
        self.assertEqual([s["query"] for s in r.chunk_report], [4, 4, 6, 3])
        self.assertEqual([s["decode_history"] for s in r.chunk_report], [50, 51, 0, 0])
        self.assertEqual(r.background_tokens, 8)
        self.assertAlmostEqual(r.mixed_tpot_ms, sum(s["ms"] for s in r.chunk_report[:2])/2)
        self.assertEqual(r.peak.cache, (2*21+4*52)*65536+6*147.75*2**20)
        self.assertAlmostEqual(r.combined_output_tps, 1.8*r.output_tps)

    def test_decode_continues(self):
        opts = dict(device=B200, prompt=32, output=9, prefill_chunk_size=16,
                    decode_batch=3, decode_history=64, decode_steps=5)
        r = predict(Q, **opts)
        self.assertAlmostEqual(predict(Q, **opts, exact_decode=True).tpot_ms, r.tpot_ms)
        self.assertEqual(r.background_tokens, 15)
        self.assertEqual(r.peak.cache, (40+3*69)*65536+4*147.75*2**20)
        self.assertAlmostEqual(r.decode_work["lm_head.flops"], 2542796800*(8+9)/8)
        self.assertAlmostEqual(r.decode_work["attention.flops"],
                               393216*(sum(range(33, 41))+3*sum(range(67, 70)))/8)

    def test_mixed_shared_gemm(self):
        r = predict(Q, **OPTIONS, prefill_chunk_size=2048, decode_batch=8, decode_history=8192)
        self.assertEqual(r.prefill_work["matrix_bytes"], 4*51243909120)
        self.assertEqual(r.prefill_work["delta_step.flops"], 4*8*48*5505024)
        self.assertEqual([s["logits_rows"] for s in r.chunk_report], [8, 8, 8, 9])
        self.assertAlmostEqual(r.mixed_max_ms, 53.66412636)
        self.assertAlmostEqual(r.mixed_tpot_ms*4, r.ttft_ms)
        self.assertEqual(r.peak.cache, (9215+8*8196)*65536+9*147.75*2**20)

    def test_search(self):
        opts = dict(**OPTIONS, decode_batch=8, decode_history=8192)
        rows = search(Q, 1, batches=[1], chunk_sizes=[256, 512, 1024], max_mixed_ms=20, **opts)
        self.assertEqual([r.prefill_chunk_size for r in rows], [512, 256])
        scan = sensitivity(Q, Plan(), "prefill_chunk_size", [512, 1024], **opts)
        self.assertEqual([r["chunks"] for r in scan], [16, 8])
        self.assertEqual(max_batch(Q, limit=7, prompt=23, output=2, device=B200,
                                   max_num_batched_tokens=7, decode_batch=2), 5)

    def test_mla_moe_distributed(self):
        m = Model.from_hf(ROOT / "deepseek-v32")
        p = Plan(tp=4, pp=2, ep=2)
        opts = dict(device=B200, prompt=100, output=4, topology=Topology(2, 100, 50),
                    quant="int4", kv_dtype="int8", kv_group_size=128)
        a = predict(m, p, **opts)
        b = predict(m, p, prefill_chunk_size=32, **opts)
        self.assertEqual(a.prefill_work["mla_prefill.flops"], b.prefill_work["mla_prefill.flops"])
        self.assertGreater(b.prefill_work["latent_read.hbm_bytes"], 0)
        c = analyze(m, p, prefill_chunk_size=32, decode_batch=2, decode_history=100, **opts)
        self.assertEqual(c["schedule"]["background_tokens"], 16)
        self.assertGreater(c["prediction"]["prefill_work"]["inter_bytes"], 0)
        self.assertEqual(a.stage_parameters, tuple(c["resident_parameters_by_stage"]))

    def test_invalid(self):
        for opts in (dict(prefill_chunk_size=0), dict(cached_tokens=16),
                     dict(cached_tokens=1, logits_to_keep=0), dict(decode_history=3),
                     dict(decode_steps=2), dict(chunk=32, gdn_chunk_size=64),
                     dict(decode_batch=4, max_num_batched_tokens=4),
                     dict(decode_batch=1, decode_history=Q.context)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                predict(Q, prompt=16, **opts)
