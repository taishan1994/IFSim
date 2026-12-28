"""Per-request auxiliary work. Only selected batches acquire encoder and adapter state."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from math import ceil
import json

from ifsim.execution_engine import auxiliary
from ifsim.execution_engine.cuda import Kernel
from ifsim.hardware.core import dimensions, positive, Work
from ifsim.operators.blocks import Op
from ifsim.serving.schedule import Incompatible


@dataclass(frozen=True)
class Image:
    height: int
    width: int
    patch: int
    hidden: int
    layers: int
    images: int = 1
    merge: int = 1

    def __post_init__(self):
        dimensions(**vars(self))

    @property
    def patches(self):
        return ceil(self.height/self.patch) * ceil(self.width/self.patch)

    @property
    def inserted(self):
        return self.images * ceil(self.height/(self.patch*self.merge)) * ceil(self.width/(self.patch*self.merge))


@dataclass(frozen=True)
class Adapter:
    id: str
    rank: int
    input: int | None = None
    output: int | None = None
    copies: int | None = None
    stage: int | None = None
    cold: bool = False
    version: str = "1"

    def __post_init__(self):
        if (not isinstance(self.id,str) or not self.id or not isinstance(self.version,str)
                or not self.version or type(self.cold) is not bool):
            raise ValueError("invalid adapter")
        dimensions(rank=self.rank)
        for n in (self.input,self.output,self.copies):
            if n is not None:
                dimensions(size=n)
        if self.stage is not None and (type(self.stage) is not int or self.stage < 0):
            raise ValueError("invalid adapter stage")


@dataclass(frozen=True)
class Inputs:
    adapters: tuple = ()
    load_gbs: float = 32.
    adapter_capacity_bytes: int | None = None

    def __post_init__(self):
        positive(speed=self.load_gbs)
        if self.adapter_capacity_bytes is not None:
            dimensions(bytes=self.adapter_capacity_bytes)
        entries = tuple(a if isinstance(a,Adapter) else Adapter(**a) for a in self.adapters)
        if len({a.id for a in entries}) != len(entries):
            raise ValueError("duplicate adapter")
        object.__setattr__(self, "adapters", entries)


@dataclass(frozen=True)
class Encoder:
    tokens: int
    hidden: int
    layers: int
    ready_ms: float = 0.

    def __post_init__(self):
        from ifsim.planner.integration import nonnegative
        dimensions(tokens=self.tokens, hidden=self.hidden, layers=self.layers)
        nonnegative(ready_ms=self.ready_ms)


def prepare(options, policy, audit):
    from ifsim.serving.continuous import Request
    requests = options.get("requests")
    if not isinstance(requests, (list,tuple)):
        return options
    experiment = dict(options.get("experiment") or {})
    old = experiment.pop("multimodal", None)
    if not old and not any(isinstance(r,dict) and {"vision","adapter","encoder","image_id"} & r.keys()
                           for r in requests):
        return options
    if not policy:
        raise ValueError("dynamic auxiliary inputs require integrated pricing")
    cfg = policy.inputs or Inputs()
    common = default = None
    assigned = []
    if old:
        if policy.inputs or set(old)-{"vision","adapters","load_gbs"}:
            raise ValueError("use one dynamic input catalogue")
        common = old.get("vision")
        adapters = old.get("adapters", ())
        if any("requests" in a for a in adapters):
            for a in adapters:
                count = a.get("requests")
                if type(count) is not int or count < 0 or count > len(requests)-len(assigned):
                    raise ValueError("adapter.requests requires nonnegative counts within the trace")
                assigned.extend([a["id"]]*count)
            if any(isinstance(r,dict) and "adapter" in r for r in requests):
                raise ValueError("choose adapter.requests or per-request adapter")
        elif len(adapters)>1 and not all(isinstance(r,dict) and "adapter" in r for r in requests):
            raise ValueError("specify adapter.requests counts or explicit adapter on each request")
        elif len(adapters) == 1:
            default = adapters[0]["id"]
        cfg = Inputs(tuple({k:v for k,v in a.items() if k!="requests"} for a in adapters),
                     old.get("load_gbs",32))
    catalog = {a.id:a for a in cfg.adapters}
    by_id, trace = {}, []
    dag=any((r.get("parent_id") or r.get("parent_ids")) if isinstance(r,dict) else r.parents for r in requests)
    image_dag=dag and bool(common or any(isinstance(i,dict) and i.get("vision") for i in requests))
    assets=audit.setdefault("assets",{})
    # Reserve a token range disjoint from all actual prompt and generated tokens.
    marker=1+max((x for item in requests for k in ("token_ids","generated_ids")
                  for x in ((item if isinstance(item,dict) else vars(item)).get(k) or ())),default=0)
    ids={}
    for item in requests:
        row = dict(item) if isinstance(item,dict) else {}
        parents=(row.get("parent_id") or row.get("parent_ids")) if isinstance(item,dict) else item.parents
        raw = row.pop("vision",None if parents and not row.get("image_id") else common)
        image = Image(**raw) if raw is not None else None
        encoder = row.pop("encoder",None)
        encoder = Encoder(**encoder) if encoder is not None else None
        key = row.pop("adapter",assigned[len(trace)] if len(trace)<len(assigned) else default)
        ident = row.pop("image_id",None)
        req = Request(**row) if isinstance(item,dict) else item
        if key is not None and (not isinstance(key,str) or key not in catalog):
            raise ValueError(f"unknown adapter {key}")
        if ident is not None and (not isinstance(ident,str) or not ident or not (image or encoder)):
            raise ValueError("image_id requires an image or encoder")
        if image_dag or key or image or encoder:
            n = image.inserted if image else 0
            # No asset identity means no sharing across requests of the same shape.
            signature = [req.cache_namespace, asdict(catalog[key]) if key else None,
                         asdict(image) if image else None, asdict(encoder) if encoder else None,
                         (ident or req.id) if image or encoder else None]
            code=0
            if image:
                asset=json.dumps(signature,sort_keys=True)
                assets[req.id]=(asset,bool(dag))
                if ident is None:
                    audit.setdefault("anonymous_images",set()).add(req.id)
                code=ids.setdefault(asset,marker+len(ids))
            if dag and not encoder:
                signature=[req.cache_namespace,signature[1],"dag-images",marker]
            req = replace(req, prompt=req.prompt+n, cache_namespace=json.dumps(signature,sort_keys=True),
                          token_ids=(code,)*n + req.token_ids if req.token_ids is not None else None)
            by_id[req.id] = (image,key,encoder)
        trace.append(req)
    audit["inputs"] = (cfg, by_id, {r.id:r.prompt+r.output-1 for r in trace})
    return dict(options, requests=trace, experiment=experiment or None)


class Pending:
    def __init__(self, owner, key, state, bill):
        self.owner, self.key, self.state, self.bill = owner, key, state, bill

    def commit(self):
        from ifsim.planner.pricing import applied, active
        self.owner.workers[self.key] = self.state
        self.owner.objects[self.key] = self.snapshot
        report = active.get()
        if self.bill.get("dynamic"):
            report.setdefault("dynamic_events",[]).append(dict(worker=self.key,ids=self.bill["ids"],phase=self.bill["phase"],seed=report.get("arrival_seed"),**self.bill["dynamic"]))
        if not report or not report.get("inputs") or not self.bill["owners"]["inputs"]:
            return
        applied("inputs")
        if report is not None:
            report.setdefault("input_events", []).append(dict(self.bill, seed=report.get("arrival_seed"),worker=self.key, templates=[report.get("templates",{}).get(i,i) for i in self.bill["ids"]]))


class Domain:
    def __init__(self, config, m, p, depths, resources, policy):
        self.cfg, self.requests, self.ends = config
        self.model, self.plan, self.resources, self.policy = m, p, resources, policy
        self.catalog = {a.id:a for a in self.cfg.adapters}
        from ifsim.planner.pricing import active
        from ifsim.planner.dynamic import RoundWork
        config=(active.get() or {}).get("round_work")
        self.dynamic=RoundWork(config,resources.device) if config else None
        self.workers = {}
        self.objects = {}
        self.layout = []
        for i, n in enumerate(depths):
            self.layout.extend([i]*n)
        self.sizes = {}
        for key,a in self.catalog.items():
            if a.stage is not None and a.stage >= p.pp:
                raise Incompatible("adapter outside PP")
            k,n = a.input or m.hidden,a.output or m.hidden
            stages = ([a.stage]*(a.copies or m.layers) if a.stage is not None else
                      self.layout if (a.copies or m.layers) == m.layers else
                      [i for i in range(p.pp) for _ in range(a.copies//p.pp + (i < a.copies%p.pp))])
            self.sizes[key] = (2*a.rank*(k+n), stages)

    def preview(self, replica, rank, lanes, local, program, times, work):
        worker = replica,rank
        encoded, resident, contexts = self.workers.get(worker,(set(),[k for k,a in self.catalog.items() if not a.cold],{}))
        contexts = dict(contexts)
        encoded, resident = set(encoded), list(resident)
        active, images, cross = Counter(), Counter(), []
        weights = [0]*len(local)
        scratch = [0]*len(local)
        cache = [0]*len(local)
        from collections import OrderedDict
        objects,dirty=self.objects.get(worker,(OrderedDict(),set()))
        snapshot=objects.copy(),dirty.copy()
        ops, dynamic = (self.dynamic.quote(lanes,worker,snapshot,weights,scratch)
                        if self.dynamic else ([],{}))
        load, evicted = 0, []
        phase = "decode" if all(x.decode for x in lanes) else "prefill"
        owners=dict(lora=[],vision=[],inputs=[])
        for x in lanes:
            image, key, enc = self.requests.get(x.id,(None,None,None))
            if key:
                active[key] += x.query
                owners["lora"].append(x.id)
            if enc:
                if x.id not in encoded and not x.decode and enc.ready_ms:
                    ops.append((0, -1, Kernel("encoder_wait", enc.ready_ms, 0,0,0,())))
                cross.append((x,enc))
                contexts[x.id] = enc
            if image and not x.decode:
                from ifsim.planner.pricing import active as context
                audit=context.get() or {}
                template=audit.get("templates",{}).get(x.id,x.id)
                asset,dag=audit.get("assets",{}).get(template,(x.id,False))
                if template in audit.get("anonymous_images",()):
                    asset=(asset,x.id)
                token=("asset",asset,audit.get("asset_domains",{}).get(x.id))
                if token not in encoded and (dag or x.history<image.inserted):
                    images[image]+=1
                    owners["vision"].append(x.id)
                encoded.add(token)
            if image or enc:
                encoded.add(x.id)

        def size(k):
            unit, placement = self.sizes[k]
            return unit*len(placement)

        for key in active:
            if key in resident:
                resident.remove(key)
            else:
                load += size(key)
            resident.append(key)
        while self.cfg.adapter_capacity_bytes and sum(map(size,resident)) > self.cfg.adapter_capacity_bytes:
            old = next((k for k in resident if k not in active),None)
            if old is None:
                return None
            evicted.append(old)
            resident.remove(old)
        for key in resident:
            unit, placement = self.sizes[key]
            for i in placement:
                weights[i] += unit
        if load:
            bw = self.resources.device.bandwidth
            if self.policy.events:
                bw *= 1-self.policy.events.hbm_reserved
            ops.append((0,-1,Kernel("adapter_load",load/(min(self.cfg.load_gbs,bw)*1e6),load,0,0,(load,))))
        arch = {(v.patch,v.hidden,v.layers) for v,_,_ in self.requests.values() if v}
        for patch,d,depth in arch:
            weights[0] += 2*(3*patch*patch*d + 12*depth*d*d + d*self.model.hidden)
        for v,count in images.items():
            batch = v.images * count
            items = auxiliary.vision_ops(batch,v.patches,v.patch,v.hidden,v.layers,count*v.inserted,self.model.hidden)
            scratch[0] = max(scratch[0], 8*batch*v.patches*v.hidden, 2*count*v.inserted*self.model.hidden)
            aux = []
            auxiliary.quote(items,self.resources,self.policy,phase,sink=aux)
            ops.extend((0,-1,s.op) for s in aux)
        for enc in contexts.values():
            if enc.layers > self.model.layers:
                raise ValueError("cross attention exceeds text layers")
            for layer in range(enc.layers):
                cache[self.layout[layer]] += 4*enc.tokens*enc.hidden
        for x,enc in cross:
            for layer in range(enc.layers):
                stage = self.layout[layer]
                aux = []
                op = Op("cross_attention",Work(4*x.query*enc.tokens*enc.hidden,
                                               4*(enc.tokens+x.query)*enc.hidden))
                auxiliary.quote([(layer,op)],self.resources,self.policy,phase,sink=aux)
                ops.extend((stage,layer,s.op) for s in aux)
        for key,t in active.items():
            a = self.catalog[key]
            _, placement = self.sizes[key]
            aux = []
            auxiliary.quote(auxiliary.adapter_ops(t,a.input or self.model.hidden,a.rank,
                                                  a.output or self.model.hidden,len(placement)),
                            self.resources,self.policy,phase,sink=aux)
            for s in aux:
                i = placement[s.layer]
                scratch[i] = max(scratch[i],2*t*a.rank)
                ops.append((i,s.layer,s.op))
        order = defaultdict(list)
        for i,j,k in ops:
            order[i,j].append(k)
            times[k.name] = times.get(k.name,0.) + k.ms
        if program and ops:
            path = list(program.settled or ())
            # Encoder dependency precedes text. Layer-local side branches precede the next layer.
            for (i,j), extra in order.items():
                edges = [z for z,(stage,layer,_) in enumerate(path) if stage == i and layer == j]
                pos = 0 if j < 0 else max(edges)+1 if edges else next(
                    (z for z,(stage,_,_) in enumerate(path) if stage > i),len(path))
                path[pos:pos] = [(i,j,k) for k in extra]
            program.settled = path
        duration = sum(k.ms for _,_,k in ops)
        volume = sum(k.hbm for _,_,k in ops)
        owners["inputs"]=list(dict.fromkeys(owners["vision"]+owners["lora"]+[x.id for x,_ in cross]))
        bill = dict(owners=owners,phase="mixed" if len({x.decode for x in lanes})>1 else phase,ms=duration, ids=[x.id for x in lanes], image_count=sum(i.images*n for i,n in images.items()),
                    inserted_tokens=sum(i.inserted*n for i,n in images.items()),
                    loaded_bytes=load, resident=resident, evicted=evicted,
                    adapter_rows=dict(active), cross_rows=sum(x.query for x,_ in cross),
                    extra_weights=weights, scratch=scratch)
        if dynamic:
            bill["dynamic"]=dynamic
        if ops:
            delta = dict(inputs_delta_ms=duration, ms=duration, delta_ms=duration,
                         kernels=len(ops), hbm_bytes=volume)
            for name,v in delta.items():
                work["integrated_"+name] += v
            if program and program.breakdown:
                summary = program.breakdown["summary"]
                for name,v in delta.items():
                    summary[name] = summary.get(name,0) + v
                program.breakdown["auxiliary"] = bill
                program.breakdown["kernels"].extend(
                    dict(stage=i, layer=j, name=k.name, ms=k.ms, hbm_bytes=k.hbm,
                         local_bytes=k.local, remote_bytes=k.remote, path_bytes=getattr(k,"path_bytes",{}),shape=k.shape, matrix=bool(k.shape),
                         origin=(k.name,)) for i,j,k in ops)
        memory = [replace(m, weights=m.weights+weights[i], activation=max(m.activation,scratch[i]),
                          cache=m.cache+cache[i]) for i,m in enumerate(local)]
        for lane in lanes:
            if lane.emit and lane.history+lane.query >= self.ends.get(lane.id, float("inf")):
                contexts.pop(lane.id,None)
        action=Pending(self,worker,(encoded,resident,contexts),bill)
        action.snapshot=snapshot
        return memory, action


def bind_arrivals(arrivals,seed):
    """Attach synthetic side inputs only after the paired arrival trace is drawn."""
    from ifsim.planner.integration import current
    from ifsim.planner.pricing import active
    audit=active.get()
    if not audit or "open_inputs" not in audit or not arrivals:
        return arrivals
    audit["arrival_seed"]=seed
    cfg=dict(audit["open_inputs"])
    users=cfg.pop("tenants",{})
    if any(set(row)-{"adapter","vision","image_id","encoder"} for row in users.values()):
        raise ValueError("tenant input overrides must be auxiliary fields")
    rows=[dict(vars(r),**users.get(t.name,{})) for t,r in arrivals]
    for row,(t,r) in zip(rows,arrivals):
        row["cache_namespace"]=json.dumps([t.name,r.cache_namespace])
    capacity=cfg.pop("adapter_capacity_bytes",None)
    opts=prepare(dict(requests=rows,experiment=dict(multimodal=cfg)),current(),audit)
    catalogue,bindings,ends=audit["inputs"]
    if catalogue.adapters:
        entries={a.id:a for a in catalogue.adapters}
        scoped={}
        for tenant,r in arrivals:
            if r.id not in bindings:
                continue
            image,key,enc=bindings[r.id]
            if key:
                ident=json.dumps([tenant.name,key],separators=(",",":"))
                scoped[ident]=replace(entries[key],id=ident)
                bindings[r.id]=image,ident,enc
        audit["inputs"]=replace(catalogue,adapters=tuple(scoped.values()),
                                adapter_capacity_bytes=capacity),bindings,ends
    return [(t,r) for (t,_),r in zip(arrivals,opts["requests"])]
