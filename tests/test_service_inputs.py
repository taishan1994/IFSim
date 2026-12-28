"""Cross-path contract tests for the end-to-end Planner."""

import unittest
from dataclasses import replace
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


class DeliveryTests(unittest.TestCase):
    def variants(self, host, **overrides):
        for kw in ({}, dict(requests=[s.Request("a",16,4)]), dict(pd=s.PDConfig(trace=True))):
            x = run(**dict(kw,**overrides), integrated=dict(host=host))
            r = x.requests[0] if kw else x.extensions["client"]["requests"][0]
            yield x,r

    def test_feedback_exactly_once(self):
        opts = dict(feedback="sync", sample_us=1000, top_k=16, top_p=.9)
        for x, row in self.variants(opts):
            self.assertGreater(x.ttft_ms, 1.)
            self.assertLess(x.ttft_ms, 1.01)
            self.assertEqual(row["device_token_ms"],row["token_ms"])
            self.assertTrue(all(b-a>=1 for a,b in zip(row["token_ms"],row["token_ms"][1:])))
            self.assertIn("feedback", x.pricing["applied"])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            run(integrated=dict(host=opts),experiment=dict(output_path=dict(sample=True)))
        a,b = [run(plan=s.Plan(tp=2), integrated=dict(host=dict(feedback="sync",top_k=k)))
               for k in (1,64)]
        self.assertGreater(b.tpot_ms, a.tpot_ms)

    def test_async_batch_backpressure(self):
        for x,r in self.variants(dict(detokenize_us=1000,stream_tokens=2,max_pending_tokens=2)):
            times = r["token_ms"]
            self.assertEqual(times[0],times[1])
            self.assertEqual(times[2],times[3])
            self.assertGreaterEqual(r["device_token_ms"][2],times[1])
        for _,r in self.variants(dict(detokenize_us=1000,stream_tokens=2)):
            self.assertLess(r["device_token_ms"][-1],r["token_ms"][0])
        with self.assertRaisesRegex(ValueError,"buffer"):
            run(integrated=dict(host=dict(stream_tokens=2,max_pending_tokens=1)))

    def test_cancel_and_drain(self):
        h = dict(feedback="sync",sample_us=1000,cancel_after_ms=1.5)
        for x,r in self.variants(h):
            self.assertTrue(r["cancelled"])
            self.assertEqual(r["truncated_tokens"],2)
            self.assertEqual(len(r["token_ms"]),2)
        pd = s.PDConfig(trace=True,layerwise=True,bandwidth_gbs=.00001)
        y = run(integrated=dict(host=dict(h,cancel_after_ms=.5)),pd=pd)
        self.assertEqual(y.metrics["good_tokens"],0)
        self.assertGreater(y.elapsed_ms,y.requests[0]["token_ms"][0])
        self.assertFalse(s.search(M,1,batches=[1],device=B,prompt=16,output=4,
                                  integrated=dict(host=h),certify={}))


class PoolSpeculation(unittest.TestCase):
    def test_full_accept_and_reject(self):
        for p, expected in [(0,9),(1,0)]:
            x = run(pd=s.PDConfig(trace=True, layerwise=True),requests=[s.Request("a",16,7)],
                    experiment=dict(speculation=dict(k=2,acceptance=p,rollback_us=10)),integrated=True)
            stats = x.metrics["speculation"]
            state = stats["states"]["a"]
            self.assertEqual(state["committed"],7)
            self.assertEqual(state["pending"],0)
            self.assertEqual(state["rolled_back"],expected)
            self.assertEqual(state["verified"]+expected,state["proposed"])
            self.assertAlmostEqual(sum(e.get("rollback_ms",0) for e in x.timeline),expected*.01)
            self.assertEqual(len(x.requests[0]["token_ms"]),7)
            self.assertEqual(stats["rounds"]["a"], 2 if p else 5)

    def test_priced_tree_and_shared_link(self):
        config = dict(k=3,nodes=[[0,.6],[0,.4],[1,.8],[2,.4],[3,.5]],
                      tree_policy={},verify_kernel="sparse",draft=M,
                      draft_pool=dict(device="h100",workers=1,dynamic_kv=True))
        cfg = dict(network=dict(links={"sw":.1},paths=[dict(kind="*",links=["sw"])]))
        x = run(pd=s.PDConfig(trace=True,layerwise=True),requests=[s.Request("a",16,7)],
                integrated=cfg,experiment=dict(speculation=config))
        spec = x.metrics["speculation"]
        self.assertEqual(spec["total_cards"],3)
        choice = spec["decisions"][0]["a"]
        self.assertGreater(len(choice["bills"]),1)
        self.assertEqual(choice["score"],max(b["expected"]/b["ms"] for b in choice["bills"]))
        for b in choice["bills"]:
            self.assertAlmostEqual(b["ms"],sum(b[k+"_ms"] for k in ("draft","verify","transfer","rollback")))
        total = 0
        for e in spec["transfers"]:
            self.assertLessEqual(e["draft_tx_end_ms"],e["compute_start_ms"])
            self.assertLessEqual(e["compute_start_ms"]+e["compute_ms"], e["draft_rx_start_ms"]+1e-9)
            total += e["input_bytes"]+e["output_bytes"]
        self.assertAlmostEqual(x.metrics["path_bytes"]["path/sw"],total+x.metrics["payload_bytes"])

    def test_abort_before_publish(self):
        cfg = dict(host=dict(cancel_after_ms=.005))
        x = run(pd=s.PDConfig(trace=True),
                prefix_cache=s.PrefixCacheConfig(hbm_bytes=2**20,topology=s.CacheTopology(),
                                                 block_tokens=4,trace=True),
                requests=[s.Request("x",16,8,token_ids=[1]*16,generated_ids=[2]*8)],integrated=cfg,
                experiment=dict(speculation=dict(k=3,acceptance=1,draft=M,
                                                  draft_pool=dict(workers=1,latency_us=5))))
        state = x.metrics["speculation"]["states"]["x"]
        self.assertTrue(x.requests[0]["cancelled"])
        self.assertEqual(state["committed"],1)
        self.assertEqual(state["rolled_back"],4)
        self.assertEqual(x.metrics["good_tokens"],0)
        self.assertEqual(x.metrics["prefix_cache"].get("decoded_blocks",0),0)

    def test_prefix_only_matches_streaming(self):
        q = dict(requests=[s.Request("a",16,9)],integrated=True,
                 experiment=dict(speculation=dict(k=2,acceptance=1,draft=M,
                                                  draft_pool=dict(device="h100",workers=1))))
        a = run(**q)
        b = run(**q,prefix_cache=s.PrefixCacheConfig(block_tokens=4,hbm_bytes=4096,trace=True))
        self.assertEqual(len(a.requests[0]["token_ms"]),9)
        for t,u in zip(a.requests[0]["token_ms"],b.requests[0]["token_ms"]):
            self.assertAlmostEqual(t,u)

    def test_inventory(self):
        opts = dict(batches=[1], device=B, prompt=16, output=5, pd=s.PDConfig(trace=True),
                    integrated=True, experiment=dict(speculation=dict(k=2,acceptance=1,draft=M,
                                                        draft_pool={"workers":1})),certify={})
        self.assertFalse(s.search(M,2,**opts))
        self.assertTrue(s.search(M,3,**opts))


class SnapshotGeometry(unittest.TestCase):
    layers = [dict(attention="gdn", ffn="dense",geometry=dict(key_heads=2, value_heads=2, key_dim=16, value_dim=16, conv_kernel=4)), dict(attention="gqa", ffn="dense")]
    arch=dict(architecture=dict(layers=layers))
    policy=dict(snapshots=dict(interval=6),trace=True)
    r=[s.Request(str(i),16,4,100*i,token_ids=[1]*15,cache_namespace=("a" if i<2 else "b")) for i in range(3)]
    c=s.PrefixCacheConfig(block_tokens=4,hbm_bytes=2**20,trace=True,topology={})
    traf=dict(qps=10,duration_ms=300,warmup_ms=0,arrivals="regular",min_samples=1,trace=True)

    def replay(self, **options):
        return run(**dict(dict(experiment=self.arch,block=4,integrated=self.policy,
                               requests=self.r,prefix_cache=self.c),**options))

    def test_two_granularities(self):
        a = self.replay()
        b = self.replay(integrated=dict(snapshots=dict(interval=8)))
        self.assertEqual([r["cache_hit_tokens"] for r in a.requests],[0,12,0])
        self.assertEqual([r["cache_hit_tokens"] for r in b.requests],[0,8,0])
        data = a.metrics["prefix_cache"]["layout"]
        self.assertEqual(data["pages_per_extent"],3)
        self.assertEqual(data["state_bytes"],2816)
        self.assertEqual(data["kv_bytes"],1536)
        self.assertEqual(data["save_bytes"],11264)
        self.assertEqual(data["restore_bytes"],5632)
        self.assertEqual(data["active_pins"],0)
        self.assertAlmostEqual(a.requests[0]["ttft_ms"],a.requests[2]["ttft_ms"])
        self.assertLess(a.requests[1]["ttft_ms"],a.requests[0]["ttft_ms"])
        self.assertIn("snapshots", a.pricing["applied"])
        with self.assertRaises(ValueError):
            self.replay(integrated=dict(snapshots=dict(interval=0)))

    def test_offload_or_recompute(self):
        def decision(rate):
            return self.replay(prefix_cache=replace(self.c,hbm_bytes=0,dram_bytes=5000,read_policy="fastest",
                                                     topology=dict(pcie_gbs=rate)))
        cold, warm = decision(.1), decision(256)
        self.assertEqual(cold.metrics["prefix_cache"]["recomputed_tokens"],12)
        self.assertEqual(cold.metrics["prefix_cache"]["reload_bytes"],0)
        self.assertEqual(warm.metrics["prefix_cache"]["reload_bytes"],4352)
        for x in (cold,warm):
            d = x.requests[1]["cache_decision"]
            self.assertLessEqual(d["chosen_ms"],d["cold_ms"])
            self.assertEqual(x.metrics["prefix_cache"]["layout"]["active_pins"],0)

    def test_fleet_same_storage_and_final_state(self):
        def play(n):
            return run(block=4,experiment=self.arch,traffic=self.traf,
                       integrated=dict(self.policy, prefix=dict(tokens=15,pages=n)))
        x = play(6)
        d = x.metrics["runs"][0]["prefix"]
        self.assertEqual(d["resident_bytes_per_stage"],[8704])
        self.assertEqual(d["final_pages"],3)
        self.assertEqual(d["hit_tokens"],24)
        self.assertEqual(d["active_pins"],0)
        self.assertEqual(play(2).metrics["runs"][0]["prefix"]["hit_tokens"],0)
        self.assertEqual(x.timeline[1]["work"]["prefix_fill_bytes"],8704)
        self.assertEqual(x.timeline[1]["tokens"],12)

    def test_reshard_and_migrate(self):
        x = self.replay(pd=s.PDConfig(prefill_plan=s.Plan(tp=2),trace=True))
        tx = [a for a in x.timeline if a["kind"]=="send"]
        self.assertEqual(sum(a["state_bytes"] for a in tx),3*2816)
        self.assertEqual(sum(a["kv_bytes"] for a in tx),3*16*128)
        self.assertEqual(sum(a["bytes"] for a in tx),x.metrics["payload_bytes"])
        x = run(experiment=self.arch,plan=s.Plan(dp=2,pp=2,batch=3),
                requests=[s.Request(str(i),12,8 if i%2==0 else 2) for i in range(8)],
                integrated=dict(self.policy,arena=dict(mode="simultaneous"),timeline=dict(microbatch_size=2)),
                serving=dict(dp_migration="balance",copy_overlap=1,max_inflight=2))
        copies = x.metrics["pipeline"]["copies"]
        self.assertTrue(copies)
        self.assertEqual(len(copies),len(x.metrics["residency"]["source_pins"]))
        for e in copies:
            self.assertEqual(e["state_bytes"],2816)
            self.assertEqual(e["kv_bytes"]+e["state_bytes"],e["bytes"])

    def test_dense_no_alignment_penalty(self):
        a, b = self.replay(experiment=None), self.replay(experiment=None,integrated=dict(trace=True))
        self.assertEqual(a.elapsed_ms,b.elapsed_ms)
        self.assertEqual(a.metrics["prefix_cache"]["layout"]["pages_per_extent"],1)
