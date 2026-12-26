"""Fluid service for concurrent DP copies and participating compute rounds."""
from collections import Counter
from dataclasses import dataclass

from .cuda import commands, record

EPS = 1e-12


def rates(demands, available=None):
    """Max-min fair fractions of isolated service rates, with unit resource caps."""
    speed = [0.0]*len(demands)
    active = set(range(len(speed)))
    residual = dict(available or {})
    while active:
        slope = Counter()
        for i in active:
            slope.update(demands[i])
        step = min(1-max(speed[i] for i in active),
                   min((residual.get(k, 1)/v for k, v in slope.items() if v > 0), default=1))
        for i in active:
            speed[i] += step
        for key, amount in slope.items():
            residual[key] = max(0, residual.get(key, 1)-amount*step)
        active = {i for i in active if speed[i] < 1-EPS and
                  not any(v and residual[k] < EPS for k, v in demands[i].items())}
    return speed


def arbitrate(demands, copies, priority):
    if priority == "fair" or not copies:
        return rates(demands)
    first, second = demands[:copies], demands[copies:]
    if priority == "compute_first":
        first, second = second, first
    speed = rates(first)
    residual = {}
    for v, use in zip(speed, first):
        for key, amount in use.items():
            residual[key] = max(0, residual.get(key, 1)-v*amount)
    rest = rates(second, residual)
    return rest+speed if priority == "compute_first" else speed+rest


class Fabric:
    def __init__(self, plan, hardware, topology):
        self.p = plan
        self.hw = hardware
        self.topology = topology

    def group(self, dp, rank, stage):
        p = self.p
        return ((dp*p.pp+stage)*p.ep+rank)*p.tp*p.prefill_ranks

    def port(self, gpu, remote, direction):
        # One GPU represents the most heavily loaded TP/CP/PCP lane;
        # node injection is charged for all co-located lanes.
        if not remote:
            return {f"local-{direction}/{gpu}": 1}
        topo = self.topology
        share = self.topology.network_rate(self.p)*min(self.p.tp*self.p.prefill_ranks, topo.per_node)/(topo.node_gbs*1e9)
        return {f"nic-{direction}/{gpu}": 1,
                f"node-{direction}/{gpu//topo.per_node}": share}

    def phases(self, event):
        result = []
        if event["startup_ms"]:
            result.append(("startup", event["startup_ms"], {}, 0))
        for stage, (payload, table) in enumerate(event["stage_bytes"]):
            if not payload:
                continue
            a = self.group(event["source_dp"], event["source"], stage)
            b = self.group(event["destination_dp"], event["destination"], stage)
            remote = event["inter_node"]
            ports = self.port(a, remote, "tx") | self.port(b, remote, "rx")
            volume = (event["stage_total_bytes"][stage] if "stage_total_bytes" in event
                      else payload*self.p.tp)
            result.extend([("read", 1000*payload/self.hw.hbm, {f"hbm/{a}": 1}, 0),
                           ("link", 1000*payload/event["rate_Bps"], ports, volume),
                           ("write", 1000*(payload+table)/self.hw.hbm, {f"hbm/{b}": 1}, 0)])
        return result

    def forecast(self, event, flights, compute, overlap):
        """Admission estimate: align remaining competing phases by resource.

        Forecast only work already admitted, plus independent endpoint work.
        Release times and subsequent rounds are resolved in the actual replay.
        """
        blocked = event["ms"]*(1-overlap)
        elapsed = source_delay = serial_time = 0.
        for _, duration, demand, _ in self.phases(event):
            pressure = {key: value+sum(max(p[2].get(key, 0) for p in f.phases)
                                       for f in flights) for key, value in demand.items()}
            serial = min(blocked, duration)
            blocked -= serial
            factor = max(1, max(pressure.values(), default=0))
            elapsed += serial*factor
            serial_time += serial*factor
            active = duration-serial
            if active and demand:
                shared = max(1, max(v+sum(c.get(k, 0) for c in compute)
                                    for k, v in pressure.items()))
                elapsed += active*shared
                if any(compute[0].get(k, 0) for k in demand):
                    source_delay += active*(shared-1)
            else:
                elapsed += active
        return elapsed, source_delay, serial_time

    def kernel(self, r, rank, stage, op, mode):
        if mode == "none" or stage < 0:
            return {}
        gpu = self.group(r, rank, stage)
        demand = {}
        if op.hbm:
            demand[f"hbm/{gpu}"] = min(1, 1000*op.hbm/(self.hw.hbm*op.ms))
        if mode == "full":
            for remote, volume in ((False, op.local), (True, op.remote)):
                if not volume:
                    continue
                bw = self.topology.network_rate(self.p) if remote else self.hw.link
                load = min(1, 1000*volume/(bw*op.ms))
                for direction in ("tx", "rx"):
                    for k, value in self.port(gpu, remote, direction).items():
                        demand[k] = value*load
        return demand

    def compute(self, r, cost, mode):
        if mode == "none" or not cost:
            return {}
        demand = Counter()
        # Average each source's roofline traffic over its synchronized round.
        seconds = cost["ms"]/1000
        for rank, (hbm, local, remote) in enumerate(cost["rank_traffic"]):
            for stage in range(self.p.pp):
                gpu = self.group(r, rank, stage)
                demand[f"hbm/{gpu}"] = min(1, hbm/(self.hw.hbm*seconds*self.p.pp))
                if mode == "full":
                    for cross, volume in ((False, local), (True, remote)):
                        if not volume:
                            continue
                        bw = self.topology.network_rate(self.p) if cross else self.hw.link
                        use = min(1, volume/(bw*seconds*self.p.pp))
                        for direction in ("tx", "rx"):
                            for k, v in self.port(gpu, cross, direction).items():
                                demand[k] += use*v
        return {k: min(1, v) for k, v in demand.items() if v}


@dataclass
class RoundTask:
    iterator: object
    cost: dict
    remaining: float
    demand: dict
    stall: float = 0

    def finish(self, now):
        if self.stall:
            self.cost["contention_ms"] = self.stall
            self.cost["ops_ms"]["copy_contention"] = self.stall
            self.cost["ms"] += self.stall
        try:
            self.iterator.send(now)
        except StopIteration:
            return
        raise RuntimeError("round yielded twice")


class KernelRound(RoundTask):
    """Issue the next dependent command after the current stream event."""
    def __init__(self, iterator, cost, fabric, replica, mode, cfg, now):
        super().__init__(iterator, cost, 0, {})
        self.fabric, self.replica, self.mode, self.cfg = fabric, replica, mode, cfg
        self.program = commands(cost, cfg)
        self.current = None
        self.issue(now)

    def issue(self, now):
        self.current = next(self.program, None)
        if self.current is None:
            return False
        stage, layer, stream, op = self.current
        rank = self.cost.get("ep", {}).get("critical_source", 0)
        self.demand = self.fabric.kernel(self.replica, rank, stage, op, self.mode)
        self.remaining = op.ms
        self.started, self.prior_stall = now, self.stall
        return True

    def finish(self, now):
        if self.current:
            record(self.cost, self.cfg, *self.current, self.started, now, self.stall-self.prior_stall)
            if self.issue(now):
                return False
        super().finish(now)
        return True


class Flight:
    def __init__(self, fabric, event, job, overlap):
        self.event, self.job = event, job
        self.phases = fabric.phases(event)
        self.remaining = self.phases[0][1]
        self.blocked = event["ms"]*(1-overlap)
        event.update(isolated_ms=event["ms"], link_wait_ms=0., hbm_wait_ms=0., slices=[],
                     unblock_ms=event["start_ms"] if not self.blocked else None)

    def advance(self, now, dt, speed):
        name, duration, demand, volume = self.phases[0]
        service = min(self.remaining, dt*speed)
        self.remaining -= service
        if self.blocked > 0:
            self.blocked -= service
            if self.blocked <= EPS:
                self.blocked = 0
                self.event["unblock_ms"] = now+dt
        if name != "startup":
            key = "link_wait_ms" if name == "link" else "hbm_wait_ms"
            self.event[key] += dt*(1-speed)
        self.event["slices"].append(dict(phase=name, start_ms=now, end_ms=now+dt,
                                         fraction=speed, resources=demand, bytes=volume*service/duration,
                                         link_gbs=volume*speed/duration/1e6))
        if self.remaining <= EPS:
            self.phases.pop(0)
            if self.phases:
                self.remaining = self.phases[0][1]
            else:
                e = self.event
                e.update(end_ms=now+dt, ms=e["isolated_ms"]+e["link_wait_ms"]+e["hbm_wait_ms"]
                         +e["stream_wait_ms"]+e["engine_wait_ms"],
                         link_gbs=e["bytes"]/(e["link_ms"]+e["link_wait_ms"])/1e6)


def advance(now, flights, running, arrival, priority="fair"):
    """Advance exactly to the next arrival, phase, unblock or compute completion."""
    copies = [f.phases[0][2] for f in flights]
    used = set().union(*copies)
    tasks = list(running.values())
    # Existing Planner already accounts for contention within compute. Add
    # only resources currently requested by DMA, avoiding a second charge.
    demands = copies+[{k: v for k, v in t.demand.items() if k in used} for t in tasks]
    speed = arbitrate(demands, len(copies), priority) if flights else [1.]*len(tasks)
    dt = arrival-now
    for f, v in zip(flights, speed):
        if not v:
            continue
        dt = min(dt, f.remaining/v)
        if f.blocked:
            dt = min(dt, f.blocked/v)
    for t, v in zip(tasks, speed[len(copies):]):
        if v:
            dt = min(dt, t.remaining/v)
    if not 0 < dt < float("inf") or now+dt == now:
        raise ValueError("DP replay cannot advance its clock")
    for f, v in zip(flights, speed):
        f.advance(now, dt, v)
    for t, v in zip(tasks, speed[len(copies):]):
        t.remaining -= dt*v
        if v < 1:
            t.stall += dt*(1-v)
            t.cost.setdefault("contention_slices", []).append(dict(
                start_ms=now, end_ms=now+dt, fraction=v,
                resources={k: x for k, x in t.demand.items() if k in used}))
    return now+dt
