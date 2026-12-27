"""Per-replica graph workspace reservations. Probes never mutate committed state."""
from dataclasses import replace

from ifsim.hardware.residency import align


class GraphPool:
    def __init__(self, cfg, stages, ranks=1, capacity=None, arena=None):
        self.arena = arena
        self.cfg = cfg
        self.stages = stages
        self.capacity = capacity
        self.shapes = {}
        self.reserved = (0,)*(stages*ranks)

    def preview(self, key, memory):
        """Vectors are flattened in EP rank, then PP stage order."""
        if key is None:
            return [replace(m, graph_pool=n) for m, n in zip(memory, self.reserved)], None
        old = self.shapes.get(key, (0,)*len(memory))
        size = tuple(max(prev, align(m.activation+self.cfg.graph_extra_bytes, self.cfg.pool_alignment))
                     for prev, m in zip(old, memory))
        if self.cfg.graph_pool == "private":
            totals = tuple(total+new-prev for total, new, prev in zip(self.reserved, size, old))
        else:
            totals = tuple(max(a, b) for a, b in zip(self.reserved, size))
        priced = [replace(m, activation=0, graph_pool=n) for m, n in zip(memory, totals)]
        return priced, (key, size, totals)

    def commit(self, pending):
        if pending is not None:
            key, size, self.reserved = pending
            self.shapes[key] = size

    def price(self, cost):
        memory = cost.pop("_stage_memory")
        priced, pending = self.preview(cost["_graph_key"], memory)
        if self.arena:
            from .reservation import charge
            priced, cost['integrated_memory'] = charge(priced, self.arena, self.stages)
        peak = max(priced, key=lambda x: x.total)
        if peak.total > self.capacity:
            return None
        cost["_pool_pending"] = pending
        cost.update(peak_stage=vars(peak), peak_bytes=peak.total)
        cost["cuda"].update(pool_bytes=max(m.graph_pool for m in priced),
                            pool_growth_bytes=max(m.graph_pool-n for m, n in zip(priced, self.reserved)),
                            workspace_bytes=max(m.activation for m in memory))
        if "ep" in cost:
            peaks = [max(x.total for x in priced[i:i+self.stages])
                     for i in range(0, len(priced), self.stages)]
            cost["ep"].update(rank_peak_bytes=peaks, peak_rank=peaks.index(max(peaks)))
        return cost
