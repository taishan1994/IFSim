"""Cross-path regression cases for the integrated Planner."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
import path_matrix as pm
import ifsim as s


def predict(route, integrated=True, **kw):
    opts = dict(pm.cases[route],integrated=integrated)
    opts.update(kw)
    return s.predict(pm.M,s.Plan(batch=1 if route in ("prefix","agent") else 2,pp=2 if route=="stream" else 1),block=8,prompt=16,output=4,device=pm.B,**opts)


class Unified(unittest.TestCase):

    def test_evidence(self):
        from ifsim.planner.evidence import missing
        for mode in ("shadow","charge"):
            x=predict("continuous",dict(ledger=dict(mode=mode,launch_us=2),contract=True))
            rule=dict(capability="launch",request="one",phase="prefill")
            self.assertFalse(list(missing(x.pricing,[dict(rule,level="observed")])))
            self.assertEqual(bool(list(missing(x.pricing,[rule]))),mode=="shadow")
            self.assertTrue(list(missing(x.pricing,[dict(rule,request="absent")])))

    def test_agent_binding(self):
        from dataclasses import asdict
        items=[dict(asdict(x),vision=pm.setups["vision"]["experiment"]["multimodal"]["vision"],
                    image_id="shared",adapter="a") for x in pm.agent_trace]
        x=predict("agent",dict(inputs=dict(adapters=[dict(id="a",rank=4)])),requests=items)
        events=x.metrics["inputs"]["events"]
        self.assertEqual(events[0]["templates"],["p"])
        self.assertEqual(events[0]["ids"],["0/0/p"])
        self.assertEqual(events[0]["adapter_rows"],{"a":20})
        self.assertEqual(x.metrics["inputs"]["image_count"],1)

    def test_adapter_counts(self):
        def quote(*counts):
            adapters=[dict(id=str(i),rank=4,requests=n) for i,n in enumerate(counts)]
            return predict("continuous",experiment=dict(multimodal=dict(adapters=adapters))).metrics["inputs"]["events"][0]["adapter_rows"]
        self.assertEqual(quote(1),{"0":16})
        self.assertEqual(quote(1,1),{"0":16,"1":16})
        with self.assertRaisesRegex(ValueError,"requests"):
            quote(1,2)

    def test_pricing_paths(self):
        for route,flag in (("continuous","speculation"),("open_pd","paths")):
            x=pm.run(route,flag)
            self.assertIn(flag,x.pricing["applied"])
            self.assertTrue(any(e["capability"]==flag for e in x.pricing["evidence"]))
            self.assertNotIn(flag,pm.run(route,"priced").pricing["applied"])

    def test_lease(self):
        for route in ("stream","continuous"):
            cfg=dict(arena=dict(mode="simultaneous",leases=[dict(storage="x",bytes=4194304,start=0,end=10)]),contract=True)
            x=predict(route,cfg)
            self.assertTrue(x.metrics["contract"]["memory"]["checked"])
            self.assertEqual(x.timeline[0]["integrated_memory"][0]["lease_extent_bytes"],4194304)

    def test_guard(self):
        cfg=dict(timeline=dict(reservations=[dict(resource="sm/0",start_ms=0,end_ms=1,fraction=1)]))
        for r in pm.cases:
            x=predict(r,cfg)
            self.assertEqual(bool(x.pricing["uncovered"]),r == "static")

    def covers(self,flag,routes=None,metric=None):
        for route in routes or list(pm.cases)[1:]:
            with self.subTest(route=route,flag=flag):
                row=pm.case(route,flag,pm.score(pm.run(route,"priced")))
                self.assertEqual(row["status"],"checked",row["reason"])
                if metric:
                    self.assertIn(metric,row["changed"])

    def test_output(self):
        self.covers("sampling",metric="ttft_ms")

    def test_lifetime(self):
        self.covers("lifetime",metric="peak_gib")
        x=predict("continuous",experiment=dict(lifetime=dict(axis="clock",allocations=[dict(bytes=4096,start=0,end=1)])))
        self.assertEqual(x.timeline[0]["integrated_memory"][0]["lease_extent_bytes"],4096)

    def test_formats(self):
        self.covers("formats",metric="ttft_ms")
        x=pm.run("continuous","formats")
        t=x.metrics["dynamic_events"][0]["formats"][0]
        self.assertEqual(t["count"],2)
        self.assertGreater(t["conversion_ms"][0],0)

    def test_locality(self):
        self.covers("locality",metric="ttft_ms")
        cfg=dict(kernels=[dict(writes={"a":8}),dict(reads={"b":8}),dict(reads={"a":8})],l2_bytes=8,writeback=True)
        rows=predict("continuous",experiment=dict(locality=cfg)).metrics["dynamic_events"][0]["locality"]
        self.assertEqual(rows[1]["writeback_bytes"],8)
        self.assertEqual(rows[2]["hit_bytes"],0)

    def test_pipeline(self):
        self.covers("pipeline")
        x=predict("continuous",experiment=dict(pipeline=dict(batches=[1,2])))
        self.assertEqual([len(t["lanes"]) for t in x.timeline[:2]],[1,2])
        with self.assertRaisesRegex(ValueError,"batches"):
            predict("continuous",experiment=dict(pipeline=dict(batches=[1],streaming=True)))

    def test_graph(self):
        self.covers("graph",["open","stream"],"ttft_ms")
        def graph(ms):
            return predict("stream",experiment=dict(pipeline=dict(microbatch_size=1,streaming=True),
                graph=dict(prefill=[dict(id="a",ms=ms),dict(id="b",ms=.5)]))).requests[0]["ttft_ms"]
        self.assertAlmostEqual(graph(5)-graph(1),4)
        with self.assertRaisesRegex(ValueError,"cycle"):
            predict("continuous",experiment=dict(graph=dict(prefill=[dict(id="c",ms=1,deps=["c"])])))

    def test_network(self):
        self.covers("network",metric="ttft_ms")
        def run(link):
            cfg=dict(links={"tx":1,"rx":1},flows=[dict(id=str(i),bytes=1000000,paths=[[k]]) for i,k in enumerate(("tx",link))])
            return predict("continuous",experiment=dict(network=cfg)).metrics["dynamic_events"][0]["network"]
        self.assertEqual(run("tx")["ms"],2)
        self.assertEqual(run("rx")["ms"],1)

    def test_pool_windows(self):
        for route in ("pd","open_pd","prefix","agent"):
            def run(card):
                cfg=dict(timeline=dict(reservations=[dict(resource="sm/"+str(card),start_ms=0,end_ms=1)]),contract=True)
                return predict(route,cfg).requests[0]["ttft_ms"]
            self.assertAlmostEqual(run(0)-run(100),1)
            x=predict(route,dict(arena=dict(mode="simultaneous",leases=[dict(start=0,end=10,bytes=4194304)]),contract=True))
            self.assertTrue(x.metrics["contract"]["memory"]["checked"])

    def test_vision(self):
        self.covers("vision",["open","open_pd"],"ttft_ms")
        for route in ("open","open_pd"):
            x=pm.run(route,"vision")
            self.assertEqual(x.metrics["inputs"]["image_count"],5)
            self.assertEqual(x.metrics["inputs"]["inserted_tokens"],20)

    def test_open_adapters(self):
        self.covers("lora",["open","open_pd"],"ttft_ms")
        for route in ("open","open_pd"):
            cfg=dict(adapters=[dict(id="a",cold=True,rank=4)],adapter_capacity_bytes=4096)
            x=predict(route,experiment=dict(multimodal=cfg))
            self.assertEqual(x.metrics["inputs"]["loaded_bytes"],4096 if route=="open" else 8192)
            self.assertEqual(sum(sum(e["adapter_rows"].values()) for e in x.metrics["inputs"]["events"]),95)

    def test_dag_images(self):
        from dataclasses import asdict
        self.covers("vision",["prefix","agent"],"ttft_ms")
        for route in ("prefix","agent"):
            self.assertEqual(pm.run(route,"vision").metrics["inputs"]["image_count"],1)
            rows=[asdict(x) for x in pm.agent_trace]
            rows[1]["vision"]=pm.setups["vision"]["experiment"]["multimodal"]["vision"]
            x=predict(route,requests=rows,**pm.setups["vision"])
            self.assertEqual(x.metrics["inputs"]["image_count"],2)
            rows[1]["cache_namespace"]="other"
            with self.assertRaises(ValueError):
                predict(route,requests=rows,**pm.setups["vision"])

    def test_combo(self):
        exp={}
        for key in ("formats","lifetime","locality","sampling","network","pipeline","graph"):
            exp.update(pm.setups[key]["experiment"])
        for r in ("continuous","pd","open","open_pd"):
            x=predict(r,dict(contract=True),experiment=exp)
            self.assertTrue(x.metrics["dynamic_events"])
            self.assertEqual(x.metrics["contract"]["status"],"checked")

    def test_limits_negative(self):
        from unittest.mock import patch
        import csv
        with (Path(__file__).resolve().parents[1]/"docs/data/paths-v215.csv").open(encoding="utf8") as f:
            limits=[r for r in csv.DictReader(f) if r["status"]=="unsupported"]
        self.assertEqual(len(limits),50)
        illegal=dict(sampling=dict(output_path=dict(top_p=2)),
            lifetime=dict(lifetime=dict(allocations=[dict(bytes=1,start=1,end=0)])),
            formats=dict(formats=dict(tensors=[dict(name="bad",shape=[0,2],source="bf16",wire="int8",target="bf16")])),
            locality=dict(locality=dict(kernels=[],l2_bytes=-1)),pipeline=dict(pipeline=dict(batches=[0])),
            graph=dict(graph=dict(prefill=[dict(id="x",ms=1,deps=["x"])])),
            network=dict(network=dict(links={},flows=[])),
            vision=dict(multimodal=dict(vision=dict(height=1,width=1,patch=0,hidden=8,layers=1))),
            lora=dict(multimodal=dict(adapters=[dict(id="a",rank=0)])))
        for r in limits:
            flag=r["setting"]
            with self.subTest(case=(r["route"],flag)),patch.dict(pm.setups,{flag:dict(experiment=illegal[flag])}):
                with self.assertRaises(ValueError):
                    pm.run(r["route"],flag)

    def test_request_cache(self):
        from ifsim.hardware.cache_state import partition,Sets
        from ifsim.planner.integration import Transactions
        self.assertEqual(dict(partition(2064,{"b":2048,"a":16})),{"a":16,"b":2048})
        cfg=dict(state="cold",l2_bytes=4096,ways=1,history_page_bytes=64)
        cache=Sets(Transactions(**cfg))
        cache.access("a",32,True,True)
        self.assertEqual(cache.access("b",32,False,True)[2],32)
        x=predict("continuous",dict(transactions=cfg,contract=True))
        self.assertTrue(x.metrics["contract"]["status"]=="checked")

    def test_rank_pages(self):
        from ifsim.operators.access import rank_runs
        self.assertEqual(rank_runs([(0,4),(8,12)],2,4,()),[[(0,8)],[]])
        self.assertEqual(rank_runs([(0,8)],2,4,()),[[(0,4)],[(0,4)]])
        x=s.predict(pm.M,s.Plan(cp=2),prompt=64,output=3,device=pm.B,block=8,
                    attention_backend="paged",integrated=dict(access=dict(rank_pages=True),trace=True))
        self.assertIn("critical_kv_rank",str(x.execution["integrated_trace"]))

    def test_joint_replay(self):
        x=predict("continuous",dict(fusion=dict(replay_top=3),transactions=dict(state="cold",l2_bytes=65536),
                    operators=True,access=True,contract=True),performance_model="hardware_aware")
        t=x.timeline[0]["integrated"]
        self.assertEqual(t["replay_candidates"],3)
        self.assertGreaterEqual(t["replay_gain_ms"],0)
        self.assertEqual(t["replay_exhaustive"],0)

    def test_hybrid(self):
        a=predict("continuous",dict(operators=dict(hybrid=True),trace=True))
        b=predict("continuous",dict(operators=dict(hybrid=True,dependency_ns=100),contract=True))
        self.assertGreater(b.requests[0]["ttft_ms"],a.requests[0]["ttft_ms"])
        self.assertGreater(b.timeline[0]["integrated"]["dependency_ms"],0)
        self.assertIn("deps",str(b.timeline[0]["integrated_trace"]["kernels"]))

    def test_expert_nodes(self):
        from dataclasses import replace
        model=replace(pm.M,experts=8,top=2,expert_dim=256)
        cfg=dict(routing=dict(request_routes={"one":[[0,1]],"two":[[2,3]]},capacity_factor=8))
        x=s.predict(model,s.Plan(batch=2),requests=pm.req,device=pm.B,integrated=cfg,
                    experiment=dict(speculation=dict(k=2,acceptance=0)))
        report=x.metrics["routing"]
        self.assertEqual(report["assignments"],report["accepted"]+report["dropped"])
        self.assertGreater(report["assignments"],2*19*2*2)
        self.assertEqual(report["blocks"][0]["request_nodes"][0][0][0],"one")

    def test_release_fence(self):
        cfg=dict(contract=True,arena=dict(mode="simultaneous",retire_us=1000,
                           allocations=[dict(bytes=8192,start=0,end=1)]))
        for r in ("continuous","pd","prefix"):
            x=predict(r,cfg)
            held=[e.get("lease_extent_bytes",0) for t in x.timeline for e in t.get("integrated_memory",())]
            self.assertGreaterEqual(max(held),8192)
            self.assertEqual(x.metrics["contract"]["status"],"checked")

    def test_sequence(self):
        from test_control_review import run,split
        cfg=dict(control=dict(windows=2,sequences=True,chunks=[4,16],prior_qps=1000))
        a=run(**split,integrated=cfg).metrics["runs"][0]["control"]
        self.assertEqual(len(a[0]["sequence"]),2)
        self.assertEqual(len(a[0]["candidates"]),a[0]["total"])
        self.assertEqual(a[0]["regret"],[0,0,0])
        self.assertEqual(a[0]["selected"],a[0]["sequence"][0][0])
        self.assertEqual(len(a[-1]["sequence"]),1)

    def test_candidate(self):
        winners=[]
        for mode in ("certify","capacity","frontier","refinement"):
            rows=s.search(pm.M,1,batches=[1,2],prompt=16,output=4,device=pm.B,
                objective="good_token_throughput",**{mode:dict(plans=[{}],keep=1)})
            record=rows[0].extensions["certificate"]["cases"]["base"][0]["candidate"]
            self.assertIsNone(record["joules"])
            self.assertAlmostEqual(record["physical_tps"],record["good_token_tps"])
            winners.append(rows[0].plan.batch)
        self.assertEqual(len(set(winners)),1)

    def test_stability(self):
        def scan(n):
            log=[]
            rows=s.search(pm.M,1,batches=[2],device=pm.B,prompt=16,output=4,traffic=pm.traffic,
                objective="sustainable_qps",qps_values=[1000,2000],certify=dict(plans=[{}],
                log=log,stability=dict(windows_ms=[10],min_tail=n,max_slope_qps=0)))
            return rows,log
        rows,log=scan(3)
        self.assertTrue(rows)
        self.assertEqual(log[0]["qps_grid"]["feasible"],2000)
        self.assertEqual(log[0]["cases"]["window/10"][0]["stability"]["samples"],10)
        rows,log=scan(100)
        self.assertFalse(rows)
        self.assertEqual(log[0]["qps_grid"]["unresolved"],[1000,2000])
