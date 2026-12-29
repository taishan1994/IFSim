import unittest
from dataclasses import replace
from math import ceil
from pathlib import Path

from ifsim import (AttentionConfig, DEVICES, Model, Plan, Request, PROFILES,
                   analyze, latent_cost, predict, search, sensitivity)
from ifsim.sparse import positions
from ifsim.schedule import Incompatible

DSA = Model.from_hf(Path(__file__).resolve().parents[1]/"examples"/"models"/"deepseek-v32")
MLA = replace(DSA, index_top=0, index_heads=0, index_dim=0)
GPU = DEVICES["b200"]
P = Plan(tp=8)
HW = GPU.hardware()
OPTS = dict(device=GPU, quant="fp8", performance_model="hardware_aware", block=4,
            attention_backend="split_kv", dsa_layout="recent", sliding_window=9,
            attention_kv_tile=4, kv_splits=8)


class WindowFusionTests(unittest.TestCase):
    def test_position_patterns(self):
        for layout, expected in (("compact", [5, 6, 7, 8, 16]),
                                 ("recent", [12, 13, 14, 15, 16]),
                                 ("sink_recent", [5, 6, 14, 15, 16]),
                                 ("striped", [5, 8, 11, 15, 16])):
            runs = positions(17, 12, 5, layout, 2)
            self.assertEqual([i for a, b in runs for i in range(a, b)], expected)
            for k in (1, 2, 3, 7, 32):
                for end in range(1, 32):
                    ids = [i for a, b in positions(end, 9, k, layout, 2) for i in range(a, b)]
                    self.assertEqual(len(set(ids)), min(end, 9, k))
                    self.assertEqual(sorted(set(ids)), ids)
                    self.assertGreaterEqual(min(ids), max(0, end-9))
                    self.assertEqual(ids[-1], end-1)

    def test_enumerated_sparse_union(self):
        for layout in ("compact", "recent", "sink_recent", "striped"):
            for window in (1, 4, 12):
                for group in (1, 3, 8):
                    cfg = AttentionConfig("paged", 4, 3, dsa_layout=layout, dsa_sinks=2, dsa_fusion=group)
                    m = replace(DSA, window=window, index_top=5)
                    cost = latent_cost(m, 2, 11, 7, 3, HW, config=cfg)
                    rows = [{i for a, b in positions(n, window, 5, layout, 2) for i in range(a, b)}
                            for n in range(8, 19)]
                    loaded = tiles = updates = 0
                    for i in range(0, 11, group):
                        chunk = rows[i:i+group]
                        union = sorted(set.union(*chunk))
                        loaded += len(union)
                        tiles += ceil(len(union)/3)
                        updates += sum(bool(row.intersection(union[j:j+3]))
                                       for row in chunk for j in range(0, len(union), 3))
                    st = cost["mla_prefill"][2]
                    pairs = 6*sum(map(len, rows))
                    self.assertEqual(st["pairs"], pairs)
                    self.assertEqual(st["fusion_saved_rows"], pairs-6*loaded)
                    self.assertEqual(st["padded_pairs"], 6*tiles*group*3)
                    self.assertEqual(st["online_updates"], 6*updates)
                    self.assertEqual(cost["index_score"][2]["index_candidates"],
                                     2*sum(min(n, window) for n in range(8, 19)))

    def test_dense_window(self):
        for w in (1, 2, 5, 64):
            cfg = AttentionConfig("paged", 4, 3)
            c = latent_cost(replace(MLA, window=w), 1, 11, 7, 2, HW, config=cfg, block=4)
            st = c["mla_prefill"][2]
            rows = [set(range(max(0, n-w), n)) for n in range(8, 19)]
            self.assertEqual(st["pairs"], 2*sum(map(len, rows)))
            updates = 0
            for i in range(0, 11, 4):
                left = min(rows[i])
                updates += sum(len({(x-left)//3 for x in r}) for r in rows[i:i+4])
            self.assertEqual(st["online_updates"], 2*updates)

    def test_page_offsets(self):
        m = replace(DSA, window=8, index_top=5)
        for layout in ("recent", "sink_recent", "compact", "striped"):
            cfg = AttentionConfig("split_kv", kv_tile=2, splits=2, dsa_layout=layout, dsa_sinks=2)
            costs = latent_cost(m, 1, 1, 12, 4, HW, config=cfg, decode=True, block=4)
            self.assertEqual(costs["index_score"][2]["page_lookups"], 2)
            ids = [x for a, b in positions(13, 8, 5, layout, 2) for x in range(a, b)]
            expected = sum(len({x//4 for x in ids[i:i+2]}) for i in (0, 2))
            self.assertEqual(costs["mla_decode"][2]["page_lookups"], 4*expected+1)

    def test_cache_and_reconstruction(self):
        for backend in ("ideal", "flash", "paged", "split_kv"):
            r = predict(MLA, P, device=GPU, quant="fp8", prompt=27, output=3,
                        sliding_window=5, block=4, prefill_chunk_size=10, attention_backend=backend)
            self.assertEqual(r.peak.cache, 8*61*1152+(8 if backend in ("paged", "split_kv") else 0))
            self.assertEqual(r.prefill_work["latent_read.hbm_bytes"], 2*4*1152*61)
            self.assertEqual(r.prefill_work["kv_up.flops"], 2*(27+8)*512*16*256*61)
            self.assertEqual(r.decode_work["history_read_bytes"], 4*1152*61)

    def test_replay_and_scales(self):
        m = replace(DSA, index_top=6)
        opts = dict(OPTS, kv_dtype="fp8", kv_group_size=128, prefill_chunk_size=8, dsa_fusion=4)
        r = predict(m, P, prompt=27, output=5, exact_decode=True, **opts)
        t = predict(m, P, requests=[Request("x", 27, 5)], max_cache_pages=3, **opts)
        self.assertAlmostEqual(t.ttft_ms, r.ttft_ms)
        self.assertAlmostEqual(t.tpot_ms, r.tpot_ms)
        self.assertEqual(r.peak.cache, t.timeline[-1]["peak_stage"]["cache"])
        self.assertEqual(r.decode_work["kv_scale_bytes"], 61*(12+8*2+5*10))
        self.assertEqual(r.decode_work["attention_workspace_bytes"], 4*16*2*514)
        self.assertEqual(r.decode_work["attention_fusion_saved_rows"], 0)
        self.assertEqual(r.prefill_work["attention_index_candidates"], 61*sum(min(n, 9) for n in range(1, 28)))

    def test_search_and_sensitivity(self):
        opts = dict(OPTS, prompt=33, output=3)
        rows = search(DSA, 8, batches=[1], dsa_fusion_sizes=[1, 4], **opts)
        self.assertEqual({x.execution["attention"]["dsa_fusion"] for x in rows}, {1, 4})
        for axis, values in (("sliding_window", [0, 4]), ("dsa_fusion", [1, 4])):
            self.assertEqual(len(sensitivity(DSA, P, axis, values, **opts)), 2)
        self.assertEqual(analyze(DSA, P, **opts)["prediction"]["execution"]["attention"]["window"], 9)
        self.assertEqual(predict(replace(DSA, window=8), P, **dict(opts, sliding_window=0)).ttft_ms,
                         predict(DSA, P, **dict(opts, sliding_window=0)).ttft_ms)

    def test_invalid(self):
        for options in (dict(dsa_fusion=0), dict(dsa_layout="scattered", dsa_fusion=2),
                        dict(sliding_window=-1), dict(dsa_sinks=2)):
            with self.assertRaises(ValueError):
                predict(DSA, P, **dict(OPTS, **options))
        with self.assertRaises(Incompatible):
            latent_cost(DSA, 1, 4, 8, 16, HW, profile=PROFILES["b200_sxm"],
                        config=AttentionConfig("flash", dsa_layout="recent", dsa_fusion=1024))
