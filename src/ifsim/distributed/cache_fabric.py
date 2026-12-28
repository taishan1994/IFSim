"""Physical links and dependency-ordered cache DMA on the PD event clock."""

from collections import Counter
from dataclasses import dataclass
from math import ceil, inf

from ifsim.hardware.core import dimensions, positive


@dataclass(frozen=True)
class CacheTopology:
    gpus_per_node: int = 8
    pcie_gbs: float = 64.0
    nvlink_gbs: float = 450.0
    rdma_gbs: float = 50.0
    nvme_gbs: float = 7.0
    dram_gbs: float = 128.0
    engines: int = 2
    colocate: bool = False
    dma_share: float = 0.5

    def __post_init__(self):
        dimensions(gpus_per_node=self.gpus_per_node, engines=self.engines)
        positive(
            pcie=self.pcie_gbs,
            nvlink=self.nvlink_gbs,
            rdma=self.rdma_gbs,
            nvme=self.nvme_gbs,
            dram=self.dram_gbs,
        )
        if type(self.colocate) is not bool or not 0 < self.dma_share < 1:
            raise ValueError("invalid placement or DMA share")


class Copy:
    def __init__(self, job, action, node, size, demand, deps, now, deadline):
        self.job, self.action, self.node = job, action, node
        self.size, self.demand = size, demand
        self.deps = set(deps)
        self.submitted, self.deadline = now, deadline
        self.start = self.end = None
        self.flow = [job, size, demand, node, action]


class CacheFabric:
    def __init__(self, config, p, d, workers, capacities, active, timeline, unified):
        self.cfg, self.t = config, config.topology
        self.p, self.d = p, d
        self.cap, self.pd, self.timeline = capacities, active, timeline
        n = self.t.gpus_per_node
        cards = p.plan.cards * workers
        self.unified = unified
        self.offset = 0 if unified else cards if self.t.colocate else ceil(cards / n) * n
        self.tasks = []
        self.stats, self.bytes = Counter(), Counter()
        self.peak = 0

    def node(self, endpoint):
        side, worker, gpu = endpoint
        base, layout = (0, self.p.plan) if side == "read" else (self.offset, self.d.plan)
        return (base + worker * layout.cards + gpu) // self.t.gpus_per_node

    def link(self, demand, name, node, fraction=1.0):
        key = name + "@" + str(node)
        share=1.
        network=getattr(self.p,"network",None)
        if network and name in ("pcie","nvlink","rdma"):
            share=1-(network.nic_reserved if name=="rdma" else network.link_reserved)
        self.cap[key] = getattr(self.t, name + "_gbs") * 1e6 * share
        demand[key] = demand.get(key, 0.0) + fraction

    def memory(self, demand, ep, fraction):
        if self.unified:
            ep = ('read', *ep[1:])
        unit = self.p if ep[0] == "read" else self.d
        self.cap[ep] = getattr(unit,'hbm_gbs',unit.device.bandwidth) * 1e6
        demand[ep] = demand.get(ep, 0.0) + fraction

    def connect(self, demand, src, dst, fraction):
        a, b = self.node(src), self.node(dst)
        if a == b:
            self.link(demand, "nvlink", a, fraction)
        else:
            for n in (a, b):
                self.link(demand, "pcie", n, fraction)
                self.link(demand, "rdma", n, fraction)

    def host(self, site, weights, level, direction="prefetch"):
        demand = {}
        for gpu, fraction in weights.items():
            endpoint = ("read", site[0], gpu)
            n = self.node(endpoint)
            from .paths import demand as extend
            a, b = site[0]*self.p.plan.cards + gpu, n
            if direction == "prefetch":
                a,b = b,a
            extend(getattr(self.p, "network", None), direction, a,b,fraction,demand,self.cap)
            self.link(demand, "dram", n, fraction)
            self.link(demand, "pcie", n, fraction)
            if level == 1:
                self.memory(demand, endpoint, fraction)
            else:
                self.link(demand, "nvme", n, fraction)
        return demand

    def peer(self, source, dest, weights, target):
        demand = {}
        for (gpu, fraction), other in zip(sorted(weights.items()), sorted(target)):
            a, b = ("read", source[0], gpu), ("read", dest[0], other)
            self.memory(demand, a, fraction)
            self.memory(demand, b, fraction)
            self.connect(demand, a, b, fraction)
            from .paths import demand as extend
            extend(getattr(self.p, "network", None), "peer", source[0]*self.p.plan.cards+gpu,
                   dest[0]*self.p.plan.cards+other, fraction,demand,self.cap)
        return demand

    def submit(self, job, action, node, size, stages, deps, now, deadline=inf):
        for demand in stages:
            task = Copy(job, action, node, size, demand, deps, now, deadline)
            self.tasks.append(task)
            deps = {task}
        return set(deps)

    def dispatch(self, now):
        slots = self.t.engines - sum(t.start is not None for t in self.tasks)
        ready = [t for t in self.tasks if t.start is None and all(x.end is not None for x in t.deps)]
        if self.cfg.prefetch_policy in ("slack", "future","online"):
            # Propagate a waiting reader's priority through earlier writebacks.
            urgent = {t: t.deadline for t in self.tasks}
            for t in reversed(self.tasks):
                for prior in t.deps:
                    if prior in urgent:
                        urgent[prior] = min(urgent[prior], urgent[t])
            ready.sort(key=lambda t: (urgent[t], t.action == "replica"))
        for t in ready[:slots]:
            t.start = now + self.cfg.startup_us / 1000
            t.deps.clear()
        running = [t for t in self.tasks if t.start is not None]
        self.peak = max(self.peak, len(running))
        return (
            [t for t in running if t.start <= now + 1e-10],
            min((t.start - now for t in running if t.start > now + 1e-10), default=inf),
        )

    def forecast(self, now):
        """Dry-run issued transfers in dependency order. Actual service is fluid."""
        ports, ends = Counter(), {}
        engines = [0.0] * self.t.engines
        startup = self.cfg.startup_us / 1000

        def schedule(demand, size, ready, launch):
            idx = min(range(len(engines)), key=engines.__getitem__)
            begin = max(ready, engines[idx]) + launch
            begin = max(begin, max(ports[k] for k in demand))
            end = begin + max(size * w / self.cap[k] for k, w in demand.items())
            engines[idx] = end
            for k in demand:
                ports[k] = end
            return end

        for _, remaining, demand, *_ in self.pd:
            for k, w in demand.items():
                ports[k] += remaining * w / self.cap[k]
        for t in self.tasks:
            ready = max((ends[x] for x in t.deps if x in ends), default=0.0)
            delay = startup if t.start is None else max(0.0, t.start - now)
            ends[t] = schedule(t.demand, t.flow[1], ready, delay)
        return ports, ends, min(engines)

    def estimate(self, snapshot, prior, deps, stages, size):
        ports, ends, engine = snapshot
        finish = max(prior, max((ends.get(t, 0.0) for t in deps), default=0.0))
        for demand in stages:
            finish = max(max(finish, engine) + self.cfg.startup_us / 1000, max(ports[k] for k in demand))
            finish += max(size * w / self.cap[k] for k, w in demand.items())
        return finish

    def advance(self, tasks, flows, rates, now, dt, samples):
        usage = Counter()
        for flow, rate in zip(flows, rates):
            for key, w in flow[2].items():
                if isinstance(key, str) and ("@" in key or key.startswith("path/")):
                    usage[key] += w * rate
        for k, v in usage.items():
            self.bytes[k] += v * dt
        if tasks and self.pd:
            self.stats["pd_overlap_ms"] += dt
        if tasks and samples:
            self.stats["kernel_overlap_ms"] += dt
        if usage and self.timeline is not None:
            self.timeline.append(
                {
                    "kind": "fabric",
                    "start_ms": now,
                    "end_ms": now + dt,
                    "actions": [t.action for t in tasks],
                    "pd_flows": len(self.pd),
                    "links_gbs": {k: v / 1e6 for k, v in usage.items()},
                    "hbm": samples,
                }
            )
        for t, rate in zip(tasks, rates[len(self.pd) :]):
            if not rate or t.flow[1] / rate > dt + 1e-10:
                t.flow[1] -= dt * rate
                continue
            t.end = now + dt
            self.tasks.remove(t)
            self.stats[t.action + "_bytes"] += t.size
            self.stats[t.action + "_ms"] += t.end - t.start
            if self.timeline is not None:
                self.timeline.append(
                    {
                        "kind": "cache_" + t.action,
                        "id": t.job.req.id,
                        "node": t.node,
                        "start_ms": t.start,
                        "end_ms": t.end,
                        "submitted_ms": t.submitted,
                        "bytes": t.size,
                        "links": [k for k in t.demand if isinstance(k, str)],
                    }
                )

CacheTopology.__module__="ifsim.cache_fabric"
