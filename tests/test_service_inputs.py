"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


IMAGE = dict(height=32, width=32, patch=8, merge=2, hidden=32, layers=2)
ADAPTER = dict(id="a", rank=2, cold=True)


class DynamicInputTests(unittest.TestCase):
    def test_vision_adapter_parity(self):
        config = dict(experiment=dict(multimodal=dict(vision=IMAGE, adapters=[ADAPTER])),
                      integrated=dict(trace=True, kernel_us=1))
        base = run(**config)
        dynamic = run(requests=[s.Request("r",16,4)], **config)
        self.assertAlmostEqual(base.ttft_ms, dynamic.ttft_ms)
        self.assertAlmostEqual(base.tpot_ms, dynamic.tpot_ms)
        self.assertEqual(dynamic.metrics["inputs"]["loaded_bytes"], 2048)
        self.assertEqual(dynamic.metrics["inputs"]["image_count"], 1)
        self.assertEqual(dynamic.metrics["inputs"]["inserted_tokens"], 4)
        self.assertIn("inputs", dynamic.pricing["applied"])
        self.assertGreater(base.peak.weights, run(integrated=True).peak.weights)

    def test_chunked_hybrid(self):
        layers = [dict(attention="gdn", ffn="dense",
                       geometry=dict(key_heads=2, value_heads=2, key_dim=16, value_dim=16, conv_kernel=4)),
                  dict(attention="gqa", ffn="dense")]
        x = run(plan=s.Plan(pp=2), requests=[dict(id="x", prompt=16, output=4, vision=IMAGE, adapter="a")],
                experiment=dict(architecture=dict(layers=layers)), prefill_chunk_size=2,
                integrated=dict(inputs=dict(adapters=[ADAPTER]), timeline=True, trace=True))
        self.assertEqual(len(x.timeline),13)
        self.assertEqual(x.metrics["inputs"]["image_count"],1)
        self.assertEqual(sum(t["inputs"]["loaded_bytes"] for t in x.timeline),2048)
        self.assertEqual(sum(t["inputs"]["adapter_rows"]["a"] for t in x.timeline),23)
        self.assertEqual(sum("vision_to_text" in t["ops_ms"] for t in x.timeline),1)

    def test_encoder_and_cache_identity(self):
        rows = [dict(id=str(i),prompt=16,output=3,adapter=k,arrival_ms=i,token_ids=[1]*16)
                for i,k in enumerate("aaba")]
        cfg = dict(inputs=dict(adapters=[ADAPTER,dict(ADAPTER,id="b")],adapter_capacity_bytes=2048))
        x = run(requests=rows,integrated=cfg,
                prefix_cache=s.PrefixCacheConfig(hbm_bytes=2**20,block_tokens=4,trace=True))
        self.assertEqual(x.metrics["inputs"]["loaded_bytes"],3*2048)
        self.assertEqual([r["cache_hit_tokens"] for r in x.requests], [0,12,0,12])
        self.assertNotIn("cache_namespace",rows[0])
        a = run(requests=[dict(id="x",prompt=16,output=4,
                               encoder=dict(tokens=4,hidden=32,layers=2,ready_ms=1))],integrated=True)
        self.assertGreater(a.ttft_ms,1)
        self.assertEqual(a.metrics["inputs"]["cross_rows"],19)
        self.assertEqual(sum("encoder_wait" in t["ops_ms"] for t in a.timeline),1)

    def test_pd_and_no_input(self):
        opts = dict(requests=[s.Request("r",16,4)])
        x = run(**opts, integrated=True)
        y = run(**opts, integrated=dict(inputs=True))
        self.assertEqual(x.elapsed_ms,y.elapsed_ms)
        self.assertNotIn("inputs",y.metrics)
        z = run(requests=[dict(id="r",prompt=16,output=4,vision=IMAGE,adapter="a")],
                pd=s.PDConfig(trace=True,layerwise=True),integrated=dict(inputs=dict(adapters=[ADAPTER])))
        self.assertEqual(z.metrics["inputs"]["image_count"],1)
        self.assertEqual(z.metrics["inputs"]["loaded_bytes"],4096)
        self.assertEqual(z.metrics["payload_bytes"],20*256)
