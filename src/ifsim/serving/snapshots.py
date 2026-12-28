"""One atomic prefix extent = complete pages plus the matching recurrent image."""
from dataclasses import dataclass
from math import lcm
from ifsim.hardware.core import dimensions


@dataclass(frozen=True)
class Snapshots:
    interval: int
    namespace: str = "default"

    def __post_init__(self):
        dimensions(interval=self.interval)
        if not isinstance(self.namespace, str) or not self.namespace:
            raise ValueError("snapshot namespace must be nonempty")


def identity(tenant, original, sharing=True):
    label = ("group", tenant.prefix_group) if sharing and tenant.prefix_group else ("tenant", tenant.name)
    return repr((*label, original))


class Layout:
    def __init__(self, page, block, recurrent):
        from ifsim.planner.integration import current
        from ifsim.planner.pricing import applied
        policy = current()
        self.cfg = cfg = policy.snapshots if policy else None
        self.page = page
        self.interval = (cfg.interval if cfg else block) if recurrent else None
        self.width = lcm(block, self.interval or 1)
        self.pages = self.width // page
        self.capture = bool(cfg and recurrent)
        if cfg:
            applied("snapshots")

    def key(self, namespace):
        return (self.cfg.namespace, namespace) if self.cfg else namespace

    def report(self):
        return dict(page_tokens=self.page, snapshot_tokens=self.interval,
                    extent_tokens=self.width, pages_per_extent=self.pages)


def account(store, unit, jobs, lanes, bill):
    """Persistent KV aliases pages in P. Copy only mutable GDN data at legal cuts."""
    from collections import Counter
    from ifsim.execution_engine.cuda import Kernel
    weights = Counter()
    for job, lane in zip(jobs, lanes):
        if lane.decode:
            continue
        end = lane.history + lane.query
        if job.hit and lane.history == job.hit:
            weights[job.pr, "restore"] += 1
        if end > job.hit and end % store.width == 0 and end // store.width <= len(store.paths[job.req.id]):
            weights[job.pr, "save"] += 1
    if not weights:
        return bill
    # Never mutate a memoized round quote. EP lanes run concurrently.
    bill = dict(bill, ops_ms=dict(bill["ops_ms"]))
    for kind in ("restore", "save"):
        count = max((n for (r, k), n in weights.items() if k == kind), default=0)
        if not count:
            continue
        size = 2 * store.state_local * count
        ms = size / (unit.hbm_gbs * 1e6)
        name = "snapshot_" + kind
        bill["ops_ms"][name] = ms
        bill["ms"] += ms
        unit.busy += ms
        store.stats[name + "_bytes"] += 2 * store.state * sum(n for (_, k), n in weights.items() if k == kind)
        if "_program" in bill:
            op = (0, -1, Kernel(name, ms, size, 0, 0, ()))
            program = list(bill["_program"])
            bill["_program"] = [op] + program if kind == "restore" else program + [op]
    return bill
