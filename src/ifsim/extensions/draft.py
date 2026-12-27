"""Independent BF16 proposer colocated on each last-stage TP group."""

from math import ceil

from ..config import Model, Plan
from ..continuous import Lane
from ..schedule import Incompatible


class Draft:
    def __init__(self, model, plan, device, target, block, requests):
        from ..pd import KERNEL_ENGINE
        from ..planner import predict

        self.model = Model(**model) if isinstance(model, dict) else model
        if not isinstance(self.model, Model) or self.model.vocab != target.vocab:
            raise ValueError("draft vocabulary mismatch")
        if any(
            (r["prompt"] + r["output"] if isinstance(r, dict) else r.prompt + r.output)
            > self.model.context
            for r in requests
        ):
            raise Incompatible("draft context too short")
        self.engine = predict(
            self.model,
            Plan(tp=plan.tp, batch=plan.batch),
            device=device,
            requests=KERNEL_ENGINE,
            reserve=0,
            block=block,
        )
        self.prefix = {}
        self.limit = min(target.context, self.model.context)
        self.pages = plan.batch * ceil(self.limit / block)
        # Dedicated cache and conservative prompt workspace for all resident slots.
        peak = self.price(
            [Lane(str(i), 0, self.limit, False, 1, 0) for i in range(plan.batch)]
        )
        self.memory = peak["peak_bytes"]

    def price(self, lanes):
        cost = self.engine([(lanes, self.pages, 0)], 0, "ring")
        if not cost or (hasattr(self, "memory") and cost["peak_bytes"] > self.memory):
            raise Incompatible("independent draft exceeds reserved memory")
        return cost

    def run(self, ranks, jobs, depths, d, stage, dma, start, tree):
        t = start
        passes = []
        for level in range(max(depths.values())):
            service = 0
            traffic = []
            rows = {}
            for rank, group in enumerate(ranks):
                lanes = []
                for key in group:
                    if level >= depths[key]:
                        continue
                    j = jobs[key]
                    owner = (d, rank, j.preemptions, j.migrations)
                    old, valid = self.prefix.get(key, (None, 0))
                    h = min(valid, j.context) if old == owner else 0
                    q = j.context + 1 - h
                    if level:
                        h = j.context + 1 + sum(tree[: level - 1])
                        q = tree[level - 1]
                    rows[key] = q
                    lanes.append(Lane(key, h, q, q == 1, q if level else 1, 0))
                    self.prefix[key] = (owner, j.context + level + 1)
                size = link = 0
                if lanes:
                    cost = self.price(lanes)
                    service = max(service, cost["ms"])
                    work = cost["work"]
                    size = work["hbm_bytes"]
                    link = work.get("link_bytes", 0) + work.get("intra_bytes", 0)
                traffic.append([(0, 0, 0)] * stage + [(size, link, 0)])
            end, segments = dma.stage(d, stage, t, service, traffic)
            dma.reserved.extend(segments)
            passes.append(
                {
                    "start_ms": t,
                    "end_ms": end,
                    "service_ms": service,
                    "segments": segments,
                    "rows": rows,
                }
            )
            t = end
        return t, passes
