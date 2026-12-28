"""Progress of compute streams while asynchronous DMA consumes HBM."""

from bisect import bisect_right
from collections import defaultdict
from ifsim.distributed.pd_ports import port_keys, demands, budgets

EPS = 1e-10


class RoundClock:
    """Advance in isolated kernel milliseconds, stopping at relevant boundaries."""

    def __init__(self, unit, worker, jobs, lanes, bill, event, layerwise):
        self.unit, self.worker = unit, worker
        self.jobs, self.lanes, self.event = jobs, lanes, event
        self.duration = bill["ms"]
        self.progress = self.delay = 0.0
        self.ends, self.program = [], bill.get("_program", ())
        self.layers = []
        if self.program:
            overhead = bill["ops_ms"].get("cuda_submit", 0.0)
            # Preserve the Planner's total even for exposed communication terms.
            scale = (self.duration - overhead) / sum(op.ms for _, _, op in self.program)
            self.scale = scale
            total = overhead
            ends = {}
            for stage, layer, op in self.program:
                total += op.ms * scale
                self.ends.append(total)
                if layerwise and 0 <= layer < unit.depth:
                    ends[layer] = total
            if layerwise and len(ends) != unit.depth:
                raise RuntimeError("missing PD layer completion")
            self.layers = list(reversed(list(ends.items())))
            self.overhead = overhead

    def prepare(self, resources, capacities, residual, share):
        self.speed = 1.0
        self.limiting = None
        self.limit = self.layers[-1][1] if self.layers else self.duration
        self.keys = []
        if not resources or not self.program:
            return
        if self.progress + EPS < self.overhead:
            self.limit = min(self.limit, self.overhead)
            return
        i = bisect_right(self.ends, self.progress + EPS)
        if i == len(self.program):
            return
        stage, _, op = self.program[i]
        self.limit = min(self.limit, self.ends[i])
        for key, demand in demands(
            resources, self.unit, self.worker, stage, op, self.scale
        ):
            self.keys.append((key, demand if not capacities[key] else min(capacities[key], demand)))
            if residual is not None:
                residual[key] = capacities[key] - min(
                    demand, capacities[key] * (1 - share)
                )
        self.op = op.name

    def advance(self, dt):
        self.progress += dt * self.speed
        lost = dt * (1 - self.speed)
        self.delay += lost
        self.unit.busy += lost
        if lost:
            self.unit.stalls[self.op] += lost
            if self.limiting == "pd_port":
                self.unit.port_stalls[self.op] += lost


def arbitrate(
    clocks, active, capacities, share, fair_rates, trace=False, unified=False
):
    """Reserve compute's guaranteed fraction, then return unused DMA bandwidth."""
    touched = defaultdict(set)
    ports = set()
    if share is not None:
        for flow in active:
            for key in flow[2]:
                if isinstance(key, tuple) and len(key) == 3:
                    touched[key[:2]].add(key)
                elif isinstance(key, tuple) and key[0] == "pd_port":
                    ports.add(key)
    shared = {k for k in capacities if isinstance(k, str) and k.startswith("path/")}
    for pair, clock in clocks.items():
        side, worker = pair
        effective = "read" if unified else side
        keys = touched.get((effective, worker), set()) | port_keys(
            clock.unit, effective, worker, ports
        )
        clock.side = effective
        clock.prepare(keys | shared, capacities, None, share)
    total, residual = budgets(clocks, capacities, share)
    rates = fair_rates([x[2] for x in active], residual)
    usage = defaultdict(float)
    if touched or shared:
        for flow, rate in zip(active, rates):
            for key, weight in flow[2].items():
                usage[key] += rate * weight
        for clock in clocks.values():
            for key, demand in clock.keys:
                ratio = max(0, capacities[key] - usage[key]) / total[key]
                if ratio < clock.speed:
                    clock.speed = ratio
                    clock.limiting = "pd_port" if key in shared else key[0]
    samples = []
    if trace and touched:
        for clock in clocks.values():
            for key, demand in clock.keys:
                if key in shared:
                    samples.append(dict(side=clock.side, worker=clock.worker, resource="switch",
                                        port=key, op=clock.op, port_gbs=capacities[key]/1e6,
                                        dma_gbs=usage[key]/1e6, compute_gbs=demand*clock.speed/1e6, speed=clock.speed))
                    continue
                if key[0] == "pd_port":
                    samples.append(
                        dict(
                            side=key[1],
                            worker=clock.worker,
                            resource=key[2],
                            port=key[3],
                            op=clock.op,
                            port_gbs=capacities[key] / 1e6,
                            dma_gbs=usage[key] / 1e6,
                            compute_gbs=demand * clock.speed / 1e6,
                            speed=clock.speed,
                        )
                    )
                    continue
                samples.append(
                    dict(
                        side=key[0],
                        worker=key[1],
                        gpu=key[2],
                        op=clock.op,
                        hbm_gbs=capacities[key] / 1e6,
                        dma_gbs=usage[key] / 1e6,
                        compute_gbs=demand * clock.speed / 1e6,
                        speed=clock.speed,
                    )
                )
    return rates, samples


def ceilings(capacities, flows, windows, now, split, p, d):
    """Translate endpoint reservations to the same constraints as PD/Draft/cache DMA."""
    load=defaultdict(float)
    edge=float("inf")
    for w in windows:
        if w.start_ms<=now<w.end_ms:
            load[w.resource]+=w.fraction
        for boundary in (w.start_ms,w.end_ms):
            if boundary>now:
                edge=min(edge,boundary-now)
    limits=dict(capacities)
    for key,value in capacities.items():
        if isinstance(key,str):
            fraction=load.get(key,0.)
        elif len(key)==3 and key[0] in ("read","write"):
            side,worker,local=key
            gpu=(split if side=="write" else 0)+worker*(p if side=="read" else d).plan.cards+local
            fraction=load.get(f"hbm/{gpu}",0.)
        else:
            fraction=0.
        limits[key]=value*max(0.,1-fraction)
    # Limit only transfer users for DMA/NIC reservations, never unrelated arithmetic.
    result=[]
    for item in flows:
        req=dict(item[2])
        for key,volume in item[2].items():
            if not isinstance(key,tuple) or len(key)!=3 or key[0] not in ("read","write"):
                continue
            side,worker,local=key
            gpu=(split if side=="write" else 0)+worker*(p if side=="read" else d).plan.cards+local
            for kind in ("dma","nic"):
                name=f"{kind}/{gpu}"
                if name in load:
                    limits[name]=capacities["fabric"]*max(0.,1-load[name])
                    req[name]=req.get(name,0.)+volume
        result.append([item[0],item[1],req])
    return result,limits,edge


def external(clocks, windows, now):
    """Piecewise external service ceilings, with a lease fence before dispatch."""
    edge=float("inf")
    for c in clocks.values():
        release=c.event["start_ms"]+c.event["lease_wait_ms"]
        if release>now:
            edge=min(edge,release-now)
            c.speed=0.
        origin=c.event["physical_start"]
        load=defaultdict(float)
        for w in windows:
            kind,_,index=w.resource.partition("/")
            if kind not in ("sm","hbm") or not index.isdecimal() or not origin<=int(index)<origin+c.unit.plan.cards:
                continue
            for t in (w.start_ms,w.end_ms):
                if t>now:
                    edge=min(edge,t-now)
            if w.start_ms<=now<w.end_ms:
                load[w.resource]+=w.fraction
        c.speed=min(c.speed,max(0.,1-max(load.values(),default=0.)))
        if c.speed<1 and not hasattr(c,"op"):
            c.op="external"
    return edge
