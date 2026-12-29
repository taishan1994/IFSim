from pathlib import Path
import unittest

from ifsim import Model, Plan, Request, predict, search

M = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/qwen3.8-27b")


class GDNContextTests(unittest.TestCase):
    def test_state_and_weights(self):
        p = Plan(cp=4)
        r = predict(M, p, prompt=256, output=4, cp_algorithm="handoff")
        ref = predict(M, p, prompt=256, output=4)
        self.assertEqual(r.peak.weights, ref.peak.weights)
        self.assertEqual(r.peak.cache, ref.peak.cache)
        self.assertEqual(r.decode_ms, ref.decode_ms)
        state = (4*M.value_heads*M.key_dim*M.value_dim+
                 2*(2*M.key_heads*M.key_dim+M.value_heads*M.value_dim)*M.conv_kernel)*M.gdn_layers
        self.assertEqual(r.prefill_work["gdn_handoff_bytes"], 3*state)
        self.assertEqual(r.prefill_work["gdn_broadcast_bytes"], 2*state)
        self.assertEqual(r.prefill_work["gdn_qkv.flops"]*4, ref.prefill_work["gdn_qkv.flops"])
        self.assertNotIn("cp_output_gather", r.prefill_ms)
        self.assertEqual(r.prefill_work["delta_chunk.flops"], ref.prefill_work["delta_chunk.flops"])

    def test_tail_chunk(self):
        r = predict(M, Plan(cp=4), prompt=9, output=2, prefill_chunk_size=8, cp_algorithm="handoff")
        self.assertNotIn("gdn_handoff", r.chunk_report[-1]["ops_ms"])
        self.assertIn("gdn_broadcast", r.chunk_report[-1]["ops_ms"])

    def test_mixed(self):
        rows = search(M, 2, batches=[2], cp_sizes=[2], cp_algorithms=["handoff"],
                      requests=[Request("a",2,3), Request("b",17,2)], prefill_chunk_size=8)
        self.assertEqual(len(rows), 1)
        self.assertTrue(any("delta_step" in x["ops_ms"] and "gdn_handoff" in x["ops_ms"]
                            for x in rows[0].timeline))
