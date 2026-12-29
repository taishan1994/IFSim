"""Independent byte, head and time ledgers for composed context plans."""
import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, ServingConfig, Topology, predict, search
from ifsim.schedule import Incompatible

M = Model(256, 2, 4, 2, 64, 512, 1024, 8192)
MLA = Model(128, 1, 8, 8, 16, 256, 256, 4096, latent=32, rope=8, nope=16, value=16)
DSA = replace(MLA, index_heads=2, index_top=15, index_dim=8)
BOTH = Plan(tp=2, cp=2, pcp=2, dcp=2)
TRACE = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 16, 1])]
SERVING = ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=1, contention="full")
OPTS = dict(prompt=32, output=2, attention_backend="split_kv", kv_splits=4,
            attention_kv_tile=2, prefill_chunk_size=16, block=2, kernel_details=True)


def replay(model, plan, **kwargs):
    return predict(model, plan, requests=TRACE, serving=SERVING, block=4, **kwargs)


class MigrationTests(unittest.TestCase):
    def test_tail_page(self):
        r = replay(M, Plan(dp=2, cp=2, batch=2), attention_backend="paged")
        e = r.metrics["dp"]["events"][0]
        self.assertEqual(e["shard_rows"], [3,2])
        self.assertEqual((e["bytes"],e["critical_bytes"]), (5120,3072))
        self.assertEqual((e["pages"],e["pinned_pages"],e["destination_pages"]), (1,1,1))
        self.assertEqual(e["destination_stage"]["cache"], 4100)
        self.assertAlmostEqual(e["link_ms"], 1000*3072/DEVICES["h100"].hardware().link)
        self.assertEqual(r.recomputed_tokens, 0)
        self.assertEqual([len(x["token_ms"]) for x in r.requests], [8,1,16,1])

    def test_physical_lanes_and_flight(self):
        p = Plan(tp=4,cp=2,pcp=2,dcp=2,dp=2,batch=2,pp=2)
        r = replay(M, p, topology=Topology(4,100,50), attention_backend="split_kv",
                   kv_splits=2, attention_kv_tile=1, cuda=dict(cuda_graph=True, graph_pool="shared"))
        e = r.metrics["dp"]["events"][0]
        self.assertTrue(e["inter_node"])
        self.assertEqual(e["shard_rows"], [2,1,1,1])
        self.assertEqual((e["physical_lanes"], e["kv_copies"]), (16,4))
        self.assertEqual(e["stage_total_bytes"], [5120,5120])
        self.assertAlmostEqual(sum(x["bytes"] for x in e["slices"]), e["bytes"])
        self.assertEqual(e["bytes"], 10240)
        self.assertEqual(e["critical_bytes"], 1024)
        self.assertEqual(e["rate_Bps"], 25e9)

    def test_window_rotation_and_scales(self):
        r = replay(replace(M, window=4), Plan(dp=2,cp=3,batch=2), kv_dtype="int8",kv_group_size=32)
        e = r.metrics["dp"]["events"][0]
        self.assertEqual(e["shard_rows"], [1,2,1])
        self.assertEqual(e["bytes"], 4*2*2*2*(64+4))

    def test_state_replicates(self):
        m = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/qwen3.8-27b")
        a, b = [replay(m, Plan(dp=2, cp=n, batch=2)).metrics["dp"]["events"][0] for n in (1,2)]
        self.assertEqual(b["kv_bytes"], a["kv_bytes"])
        self.assertEqual(b["state_bytes"], 2*a["state_bytes"])
        self.assertEqual(b["bytes"], b["kv_bytes"]+b["state_bytes"])

    def test_ep(self):
        m = replace(M, experts=8, top=2, expert_dim=128, shared_dim=128)
        r = predict(m, Plan(ep=2,batch=2,cp=2), requests=TRACE, ep_policy="round_robin",
                    serving=ServingConfig("online",8,migration="balance"), block=4)
        e = r.timeline[1]["migration"]["event"]
        self.assertEqual(e["shard_rows"], [3,2])
        self.assertEqual(e["bytes"], 5120)


class NestedTests(unittest.TestCase):
    def test_gqa_two_level(self):
        p = Plan(cp=2)
        a, b = [predict(M,p,**dict(OPTS,kv_splits=n)) for n in (1,4)]
        wa, wb = a.decode_work, b.decode_work
        self.assertEqual(wa["cp_partial_gather_bytes"], wb["cp_partial_gather_bytes"])
        self.assertEqual(wa["attention_pairs"], wb["attention_pairs"])
        self.assertNotIn("split_kv_reduce", a.decode_ms)
        self.assertEqual(wb["split_kv_reduce.reciprocal"], 0)
        self.assertEqual(wb["cp_softmax_merge.reciprocal"], 8)
        self.assertEqual(wb["split_kv_reduce.hbm_bytes"], 2*5*4*4*66)
        self.assertEqual(wb["attention_workspace_bytes"], 5*4*4*66)
        self.assertEqual(b.peak.cache, a.peak.cache)
        op = next(x for x in b.execution["decode_samples"][0]["kernels"] if x["op"]=="attention")
        self.assertEqual(op["attention"]["ctas"], 16)

    def test_short_local_span(self):
        r = predict(M, Plan(cp=8), **dict(OPTS,prompt=3))
        self.assertNotIn("split_kv_reduce", r.decode_ms)
        self.assertIn("cp_softmax_merge", r.decode_ms)

    def test_mla_replicated_latent(self):
        p = Plan(tp=2,dcp=2,pcp=2)
        r = predict(MLA,p,**OPTS)
        self.assertEqual(r.prefill_work["dcp_history_gather_bytes"], 8*40*2)
        self.assertEqual(r.prefill_work["pcp_output_gather_bytes"], 2*2*4*8*16)
        self.assertNotIn("cp_softmax_merge", r.prefill_ms)
        self.assertNotIn("cp_partial_gather", r.decode_ms)
        self.assertEqual(r.decode_work["dcp_query_gather_bytes"], 2*4*40)
        self.assertEqual(r.decode_work["history_read_bytes"], 16*40*2)
        with self.assertRaises(Incompatible):
            predict(MLA, Plan(tp=2,dcp=4))

    def test_dsa_composition(self):
        r = predict(DSA,BOTH,**OPTS)
        w = r.decode_work
        self.assertEqual(w["attention_index_selected"],15)
        self.assertEqual(w["attention_local_partials"],2)
        self.assertEqual(w["cp_topk_gather_bytes"]+w["dcp_topk_gather_bytes"], 8*9*3)
        self.assertEqual(w["cp_partial_gather_bytes"]+w["dcp_partial_gather_bytes"], 4*8*34*3)
        self.assertEqual(w["cp_softmax_merge.reciprocal"], 8)
        self.assertEqual(w["attention_workspace_bytes"], 4*8*34*4+2*8*40)
        self.assertEqual(r.peak.cache, 5*(2*48*2+4))
        self.assertEqual(r.prefill_work["dcp_history_gather_bytes"],4*48*2)

    def test_pcp_only_keeps_decode_local(self):
        r = predict(MLA, Plan(pcp=2), **OPTS)
        ref = predict(MLA, Plan(), **OPTS)
        self.assertEqual(r.peak.cache, ref.peak.cache)
        self.assertEqual(r.decode_ms, ref.decode_ms)
        self.assertNotIn("cp_softmax_merge", r.prefill_ms)
        self.assertIn("pcp_output_gather", r.prefill_ms)

    def test_realistic_latent_shape(self):
        m = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/deepseek-v32")
        r = predict(m, replace(BOTH, ep=2), device=DEVICES["b200"], quant="int4",
                    attention_backend="split_kv", kv_splits=4, prompt=1024, output=2,
                    prefill_chunk_size=512, topology=Topology(8,400,50))
        self.assertTrue(r.fits)
        self.assertEqual(r.decode_work["cp_softmax_merge.reciprocal"], 128*61)
        self.assertEqual(r.decode_work["cp_partial_gather_bytes"]+
                         r.decode_work["dcp_partial_gather_bytes"], 48159744)

    def test_combined_replay_and_search(self):
        r = replay(DSA, replace(BOTH,dp=2,batch=2), attention_backend="split_kv",
                   attention_kv_tile=1, kv_splits=4, sliding_window=16, cp_chunk_sizes=[4,8])
        self.assertEqual(r.metrics["dp"]["events"][0]["bytes"],5*48*2*2)
        self.assertTrue(any("split_kv_reduce" in x["ops_ms"] for x in r.timeline))
        rows = search(DSA,8,tp_sizes=[2],pp_sizes=[1],cp_sizes=[2],pcp_sizes=[2],dcp_sizes=[2],
                      kv_split_sizes=[1,2,4],batches=[1],**dict(OPTS, kv_splits=None))
        self.assertEqual({x.execution["attention"]["splits"] for x in rows}, {1,2,4})
        self.assertTrue(all(x.plan == BOTH for x in rows))
