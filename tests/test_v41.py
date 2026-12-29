"""Regression checks for V4.1 source reuse, batch accounting and causal history."""
import json
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

from ifsim import AttentionConfig, DEVICES, Model, Plan, Request, Scenario, latent_cost, predict
from ifsim.operators.engram import cost
from ifsim.operators.v41 import span

ROOT = Path(__file__).resolve().parents[1]/"examples"/"models"
CONFIG = json.loads((ROOT/"deepseek-v41-flash-1017"/"config.json").read_text())
MODEL = Model.from_hf(CONFIG)
DEVICE = DEVICES["rtx_pro_6000_server"]
OPTIONS = dict(device=DEVICE, quant="fp8", quant_overrides={"expert_gate_up":"nvfp4","expert_down":"nvfp4"},
               kv_dtype="fp8", sliding_window=128, attention_backend="split_kv", kv_splits=4,
               performance_model="hardware_aware", moe={}, block=16)


class Resources:
    def estimate(self, work, dtype):
        return {"us": work.on(DEVICE.hardware(dtype)).us}


class V41Tests(TestCase):
    def test_nested_official_config(self):
        cfg = dict(CONFIG, model_type="deepseek_v41_text")
        for key in ("intermediate_size", "latent_dim", "qk_nope_head_dim", "v_head_dim"):
            del cfg[key]
        for key in ("kv_source", "index_source"):
            cfg[key+"_layer_ids"] = cfg.pop(key+"_layers")
        cfg["candidate_source_layer_id"] = cfg.pop("candidate_source_layer")
        self.assertEqual(Model.from_hf({"text_config":cfg}), MODEL)
        with self.assertRaises(ValueError):
            Model.from_hf(dict(cfg, kv_source_layer_ids=[2,8,14]))

    def test_engram_layer_and_batch(self):
        one = cost(MODEL,1,1,Resources(),layer_id=1)
        packed = cost(MODEL,1,11,Resources(),layer_id=14)
        self.assertEqual(one["weight_bytes"], packed["weight_bytes"])
        self.assertEqual(one["lookup_bytes"]*11, packed["lookup_bytes"])
        self.assertEqual(cost(MODEL,1,11,Resources())["hbm_bytes"],2*packed["hbm_bytes"])
        self.assertEqual(cost(MODEL,1,11,Resources(),layer_id=2)["us"],0)

    def test_partial_groups_and_windows(self):
        for r in (0,1,2):
            for start in (0,1,129,8192):
                n = range(start+1,start+18)
                raw,k,score,reads,compressed,fresh = span(start,17,r,128,512,4,True)
                self.assertEqual(raw,sum(min(i,128) for i in n))
                self.assertEqual(k,sum(min(i//r,512) for i in n) if r else 0)
                self.assertEqual(score,sum(i//r for i in n) if r else 0)
                self.assertEqual(fresh,(start+17)//r-start//r if r else 0)
                self.assertLessEqual(reads,raw)
                self.assertLessEqual(compressed,k+1e-6)
        self.assertEqual(span(8191,1,2,128,512,1)[:2],(128,512))

    def test_source_and_layer_conservation(self):
        r = predict(MODEL,Plan(tp=4),prompt=256,output=1,**OPTIONS)
        w = r.prefill_work
        self.assertEqual(w["v41_index_rows"],8*256)
        self.assertEqual(w["v41_compressed_writes"],3*128+256)
        self.assertEqual(w["engram_host_bytes"],2*256*24*264)
        self.assertEqual(w["v41_window_pairs"],40*sum(min(i,128) for i in range(1,257)))
        self.assertEqual(w["v41_sparse_pairs"],sum(18*(i//2)+20*i for i in range(1,257)))
        self.assertAlmostEqual(r.prefill_ms["engram_prefetch"], w["engram_host_bytes"]*.2/64e6)
        self.assertNotIn("kv_up",r.prefill_ms)
        self.assertGreater(r.prefill_ms["out_group"],0)

    def test_packed_matches_static(self):
        p = Plan(tp=4,batch=2)
        r = predict(MODEL,p,prompt=256,output=2,**OPTIONS)
        q = predict(MODEL,p,requests=[Request("A",256,2),Request("B",256,2)],**OPTIONS)
        self.assertAlmostEqual(r.ttft_ms,q.ttft_ms)
        self.assertAlmostEqual(r.tpot_ms,q.tpot_ms)
        self.assertEqual(q.timeline[-1]["peak_stage"]["cache"],r.peak.cache)

    def test_tile_reuse_reaches_planner(self):
        p = Plan(tp=4)
        fast,slow = [predict(MODEL,p,prompt=2048,output=1,dsa_layout="striped",dsa_fusion=f,
                             **OPTIONS) for f in (16,1)]
        self.assertEqual(fast.prefill_work["attention_pairs"],slow.prefill_work["attention_pairs"])
        self.assertLess(fast.ttft_ms,slow.ttft_ms)

    def test_generic_dsa_non_truncating(self):
        m = replace(Model.from_hf(ROOT/"deepseek-v32"),window=128)
        a,b = [latent_cost(m,1,256,0,2,DEVICE.hardware(),config=AttentionConfig("paged"),
                           scenario=Scenario(l2_reuse=r))["mla_prefill"] for r in (1,0)]
        self.assertEqual(a[2]["pairs"],b[2]["pairs"])
        self.assertLess(a[0].hbm_bytes,b[0].hbm_bytes)

    def test_round_operator_work_is_opt_in_and_conserved(self):
        kwargs = dict(OPTIONS, requests=[Request("A",256,2),Request("B",256,2)])
        from ifsim.planner.evaluate import trace_operator_work
        with trace_operator_work():
            traced = predict(MODEL, Plan(tp=4,batch=2), **kwargs)
        plain = predict(MODEL, Plan(tp=4,batch=2), **kwargs)
        self.assertEqual(plain.elapsed_ms, traced.elapsed_ms)
        for a,b in zip(plain.timeline,traced.timeline,strict=True):
            self.assertEqual(a["ops_ms"], b["ops_ms"])
            w = b["work"]
            self.assertNotIn("expert_down.traffic_bytes", a["work"])
            self.assertGreater(w["expert_down.tensor_ms"],0)
            for suffix,total in ((".traffic_bytes","modeled_hbm_bytes"),(".flops","flops")):
                self.assertAlmostEqual(sum(v for k,v in w.items() if k.endswith(suffix)),
                                       w[total], delta=1)
