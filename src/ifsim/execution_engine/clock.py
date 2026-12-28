"""Global clock for committed PP, copy and CUDA streams. Units are milliseconds."""
from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass
from math import inf, isclose


@dataclass(frozen=True)
class Window:
    resource: str
    start_ms: float
    end_ms: float
    fraction: float = 1.

    def __post_init__(self):
        from ifsim.planner.integration import nonnegative
        nonnegative(start=self.start_ms, end=self.end_ms, fraction=self.fraction)
        if not isinstance(self.resource, str) or not self.resource or self.end_ms <= self.start_ms or not 0 < self.fraction <= 1:
            raise ValueError("invalid resource reservation")


@dataclass(frozen=True)
class Timeline:
    reservations: tuple = ()
    microbatch_size: int | None = None

    def __post_init__(self):
        from ifsim.hardware.core import dimensions
        if self.microbatch_size is not None:
            dimensions(microbatch_size=self.microbatch_size)
        windows = tuple(v if isinstance(v, Window) else Window(**v) for v in self.reservations)
        object.__setattr__(self, "reservations", windows)
        peaks([(w.start_ms, w.end_ms, {w.resource: w.fraction}) for w in windows])


def peaks(spans):
    edges = defaultdict(list)
    for start, end, resources in spans:
        for key, rate in resources.items():
            edges[key].extend(((start, rate), (end, -rate)))
    maximum = {}
    for key, events in edges.items():
        maximum[key] = use = 0.
        for _, delta in sorted(events):  # release before reacquiring on a boundary
            use += delta
            maximum[key] = max(maximum[key], use)
        if maximum[key] > 1 + 1e-8:
            raise ValueError(f"resource overcommitted: {key}")
    return maximum


def bind(options, experiment, plan, cfg):
    """Enable a single kernel arbiter without modifying the caller's experiment."""
    from ifsim.serving import ServingConfig
    from dataclasses import replace
    exp = dict(experiment or {})
    pipe = dict(exp.get("pipeline", {}))
    if not pipe.get("streaming", True):
        raise ValueError("timeline requires streaming")
    size = pipe.get("microbatch_size", cfg.microbatch_size or plan.batch)
    exp["pipeline"] = dict(pipe, streaming=True, microbatch_size=size)
    serving = options.get("serving") or ServingConfig()
    if isinstance(serving, dict):
        serving = ServingConfig(**serving)
    options["serving"] = replace(serving, dma_policy="kernel", contention="full")
    return exp


def forecast(joint, replica, now, candidate, inflight):
    """Fork only owned task queues. Never run live finish hooks in a probe."""
    shadow = copy(joint)
    shadow.engines = joint.engines.copy()
    shadow.streams = joint.streams.copy()
    shadow.reserved = []
    shadow.queue, shadow.running = deepcopy((joint.queue, joint.running))
    shadow.queues, shadow.tasks, shadow.compute = {}, {}, {}
    memo = {}

    def clone(events):
        return deepcopy(events, memo)

    def noop(t):
        pass

    for key, queue in joint.queues.items():
        shadow.queues[key] = [(ready, clone(events), noop) for ready, events, _ in queue]
    for key, (event, phases) in joint.compute.items():
        _, events, _ = joint.tasks[id(event)]
        batch = clone(events)
        shadow.tasks[id(batch[0])] = key, batch, noop
        shadow.compute[key] = batch[0], deepcopy(phases)
    trial = clone(candidate)
    shadow.enqueue(replica, trial, now, noop)
    jobs = [(t, group, rec, memo.get(id(rec["pipeline"]["events"][-1]))) for t, group, rec in inflight]
    while trial[-1]["end_ms"] == inf or any(e and e["end_ms"] == inf for *_, e in jobs):
        now = shadow.advance(now, inf)
        if now == inf:
            raise ValueError("unfinished resource forecast")
    projected = [(e["end_ms"] if e else t, group, rec) for t, group, rec, e in jobs]
    return trial, projected


def report(timeline, pipeline, cfg):
    rows = []
    spans = [(w.start_ms, w.end_ms, {w.resource: w.fraction}) for w in cfg.reservations]
    for kind, records in (("copy", pipeline["copies"]), ("import", pipeline["imports"])):
        for i, e in enumerate(records):
            rows.append((f"{kind}/{i}", e))
    for i, r in enumerate(timeline):
        for worker in r.get("draft", {}).get("workers", ()):
            for flow in worker["transfers"]:
                spans.extend((seg["start"],seg["end"],seg["load"]) for seg in flow.get("segments", ()))
        for e in r["pipeline"]["events"]:
            rows.append((f"batch/{i}/stage/{e['stage']}", e))
        for j, e in enumerate(r.get("draft", {}).get("passes", ())):
            if "segments" in e and "stage" in e:
                rows.append((f"batch/{i}/draft/{j}", e))
    service = {}
    for name, event in rows:
        total = 0.
        for seg in event["segments"]:
            total += (seg["end"] - seg["start"]) * seg["speed"]
            spans.append((seg["start"], seg["end"], seg["load"]))
        expected = event["ms"] + event.get("rollback_ms", 0)
        if not isclose(total, expected, abs_tol=1e-7):
            raise ValueError(f"unbalanced clock for {name}: {total} vs {expected}")
        service[name] = dict(start_ms=event["start_ms"], end_ms=event["end_ms"],
                             service_ms=total, wait_ms=event.get("resource_wait_ms", 0.),
                             queue_ms=event.get("wait_ms", event.get("queue_ms", 0.)))
    usage = defaultdict(float)
    for start, end, load in spans[len(cfg.reservations):]:
        for resource, rate in load.items():
            if resource.startswith("path/"):
                from ifsim.planner.integration import current
                usage[resource] += (end-start) * rate * dict(current().network.links)[resource[5:]] * 1e6
    return dict(peak_load=peaks(spans), service=service,
                **({"path_bytes": dict(usage)} if usage else {}),
                commits=sum(sum(r.get("speculation", {}).get(x["id"], {}).get("committed", 1)
                                for x in r["lanes"] if x["emit"]) for r in timeline))
