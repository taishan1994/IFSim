import unittest
from dataclasses import replace

from ifsim import Plan, Model, predict, Request
from ifsim.context_kv import subset_counts
from ifsim.schedule import Incompatible

M = Model(128, 1, 8, 2, 16, 256, 256, 4096, latent=32, rope=8, nope=16, value=16)
D = replace(M, index_heads=4, index_dim=8, index_top=3)


class KVTests(unittest.TestCase):
    def test_window(self):
        g = Model(128, 1, 8, 2, 16, 256, 256, 4096, window=6)
        r = predict(g, Plan(cp=2), prompt=12, output=2)
        self.assertEqual(r.peak.cache, 3*128)
        self.assertEqual(r.decode_work["attention_pairs"], 3*8)
        self.assertEqual(r.prefill_work["attention_pairs"], max(
            sum(sum(j % 2 == i for j in range(max(0,x-5),x+1)) for x in range(12))
            for i in range(2))*8)

    def test_mla(self):
        r = predict(M, Plan(cp=3), prompt=12, output=2, prefill_chunk_size=6)
        self.assertEqual(r.prefill_work["kv_up.flops"], 2*(2+4)*32*8*32)
        self.assertEqual(r.decode_work["mla_decode.flops"], 2*8*5*72)
        self.assertEqual(r.decode_work["cp_partial_gather_bytes"], 4*8*34*2)
        self.assertEqual(r.decode_work["history_read_bytes"], 4*40*2)

    def test_candidates(self):
        r = predict(D, Plan(cp=2), prompt=12, output=2, attention_backend="paged",
                    dsa_layout="recent", sliding_window=8)
        self.assertEqual(r.decode_work["cp_topk_gather_bytes"], 3*8)
        self.assertEqual(r.decode_work["attention_index_selected"], 3)
        self.assertEqual(r.decode_work["attention_pairs"], 2*8)
        self.assertIn("cp_topk_merge", r.prefill_ms)
        self.assertEqual(r.peak.cache, 4*48*2+4*4)

    def test_owners(self):
        for scheme in ("scattered", "compact", "recent", "sink_recent", "striped"):
            for n in range(1,32):
                self.assertEqual(sum(subset_counts(n,17,7,4,scheme,2)), min(n,7))

    def test_mixed(self):
        r = predict(D, Plan(cp=2, batch=2), requests=[Request("a",2,3),Request("b",7,2)],
                    prefill_chunk_size=3)
        self.assertTrue(any("mla_decode" in x["ops_ms"] and "mla_prefill" in x["ops_ms"]
                            for x in r.timeline))
        with self.assertRaises(Incompatible):
            predict(M, Plan(cp=2), cp_algorithm="zigzag")
