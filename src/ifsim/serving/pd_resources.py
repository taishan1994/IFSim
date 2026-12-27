"""Progress of compute streams while asynchronous DMA consumes HBM."""
from bisect import bisect_right
from collections import defaultdict

EPS = 1e-10


class RoundClock:
    """Advance in isolated kernel milliseconds, stopping at relevant boundaries."""
    def __init__(self, unit, worker, jobs, lanes, bill, event, layerwise):
        self.unit, self.worker = unit, worker
        self.jobs, self.lanes, self.event = jobs, lanes, event
        self.duration = bill["ms"]
        self.progress = self.delay = 0.
        self.ends, self.program = [], bill.get("_program", ())
        self.layers = []
        if self.program:
            overhead = bill["ops_ms"].get("cuda_submit", 0.)
            # Preserve the Planner's total even for exposed communication terms.
            scale = (self.duration-overhead)/sum(op.ms for _, _, op in self.program)
            self.scale = scale
            total = overhead
            ends = {}
            for stage, layer, op in self.program:
                total += op.ms*scale
                self.ends.append(total)
                if layerwise and 0 <= layer < unit.depth:
                    ends[layer] = total
            if layerwise and len(ends) != unit.depth:
                raise RuntimeError("missing PD layer completion")
            self.layers = list(reversed(list(ends.items())))
            self.overhead = overhead

    def prepare(self, resources, capacities, residual, share):
        self.speed = 1.
        self.limit = self.layers[-1][1] if self.layers else self.duration
        self.keys = []
        if not resources or not self.program:
            return
        if self.progress+EPS < self.overhead:
            self.limit = min(self.limit, self.overhead)
            return
        i = bisect_right(self.ends, self.progress+EPS)
        if i == len(self.program):
            return
        stage, _, op = self.program[i]
        self.limit = min(self.limit, self.ends[i])
        if not op.hbm:
            return
        width = self.unit.plan.cards//self.unit.plan.pp
        for key in resources:
            if key[2]//width != stage:
                continue
            cap = capacities[key]
            demand = min(cap, op.hbm/(op.ms*self.scale))
            residual[key] = cap-min(demand, cap*(1-share))
            self.keys.append((key, demand))
        self.op = op.name

    def advance(self, dt):
        self.progress += dt*self.speed
        lost = dt*(1-self.speed)
        self.delay += lost
        self.unit.busy += lost
        if lost:
            self.unit.stalls[self.op] += lost


def arbitrate(clocks, active, capacities, share, fair_rates, trace=False, unified=False):
    """Reserve compute's guaranteed fraction, then return unused DMA bandwidth."""
    touched = defaultdict(set)
    if share is not None:
        for flow in active:
            for key in flow[2]:
                if isinstance(key, tuple) and len(key) == 3:
                    touched[key[:2]].add(key)
    residual = capacities.copy()
    for pair, clock in clocks.items():
        side, worker = pair
        clock.prepare(touched.get(("read",worker) if unified else (side,worker)), capacities, residual, share)
    rates = fair_rates([x[2] for x in active], residual)
    usage = defaultdict(float)
    if touched:
        for flow, rate in zip(active, rates):
            for key, weight in flow[2].items():
                usage[key] += rate*weight
        for clock in clocks.values():
            for key, demand in clock.keys:
                clock.speed = min(clock.speed, (capacities[key]-usage[key])/demand)
    samples = []
    if trace and touched:
        for clock in clocks.values():
            for key, demand in clock.keys:
                samples.append(dict(side=key[0], worker=key[1], gpu=key[2], op=clock.op,
                                    hbm_gbs=capacities[key]/1e6, dma_gbs=usage[key]/1e6,
                                    compute_gbs=demand*clock.speed/1e6, speed=clock.speed))
    return rates, samples
