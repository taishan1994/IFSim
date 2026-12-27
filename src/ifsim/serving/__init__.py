"""Causal length forecasts and synchronous EP ownership transfers."""
from bisect import bisect_right
from dataclasses import dataclass, replace
from math import ceil, isfinite

from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import Incompatible


@dataclass(frozen=True)
class ServingConfig:
    estimator: str = "oracle"
    initial_output: int = 128
    quantile: float = .75
    migration: str = "off"
    startup_us: float = 0
    cooldown: int = 2
    min_gain_ms: float = 0
    dp_policy: str = "round_robin"
    dp_migration: str = "off"
    copy_overlap: float = 0
    max_inflight: int = 1
    contention: str = "none"
    kv_lookahead: int | None = None
    dma_policy: str = "fifo"

    def __post_init__(self):
        dimensions(initial_output=self.initial_output, max_inflight=self.max_inflight)
        if self.kv_lookahead is not None and (type(self.kv_lookahead) is not int or self.kv_lookahead<0):
            raise ValueError("kv_lookahead must be nonnegative")
        if self.dma_policy not in ("fifo", "fair", "joint", "kernel"):
            raise ValueError("invalid dma_policy")
        if self.contention not in ("none", "hbm", "full"):
            raise ValueError("contention must be none, hbm or full")
        if self.estimator not in ("oracle", "fixed", "online"):
            raise ValueError("invalid output estimator")
        if self.dp_policy not in ("round_robin", "least_loaded"):
            raise ValueError("invalid DP request policy")
        if type(self.copy_overlap) not in (int, float) or not 0 <= self.copy_overlap <= 1:
            raise ValueError("copy_overlap must be in [0, 1]")
        if any(x not in ("off", "balance", "cost_aware") for x in (self.migration, self.dp_migration)):
            raise ValueError("invalid migration policy")
        if type(self.cooldown) is not int or self.cooldown < 0:
            raise ValueError("cooldown must be a nonnegative integer")
        for x in (self.startup_us, self.min_gain_ms, self.quantile):
            if type(x) not in (int, float) or not isfinite(x) or x < 0:
                raise ValueError("expected finite nonnegative serving parameters")
        if not 0 < self.quantile <= 1:
            raise ValueError("quantile must be in (0, 1]")

    def forecast(self, job, history, limit):
        r = job.request
        if self.estimator == "oracle":
            return r.output
        emitted = len(job.times)
        prior = r.predicted_output or self.initial_output
        total = prior*(1+emitted//prior)
        if self.estimator == "online":
            start = bisect_right(history, emitted)
            n = len(history)-start
            if n:
                total = history[start+ceil(self.quantile*n)-1]
        return min(limit-r.prompt, total)


def rebalance(ready, queues, baseline, launch, transfer, config, slots, step, now, target, ttft):
    """Try moves without changing the live jobs. Commit at most one per barrier."""
    loads = [sum(j.planned_context-j.context for j in q) for q in queues]
    decision = dict(loads=loads, rejected={}, event=None)

    def reject(reason):
        counts = decision["rejected"]
        counts[reason] = counts.get(reason, 0)+1

    before, held, _ = baseline
    original = {x.id: x for x in before.lanes}
    best = None
    for job in ready:
        src = job.source
        work = job.planned_context-job.context
        if not job.context or (job.last_move is not None and step-job.last_move <= config.cooldown):
            continue
        for dst, queue in enumerate(queues):
            if len(queue) >= slots or loads[dst]+work >= loads[src]:
                continue
            drop = min(work, loads[src]-loads[dst]-work)
            event = transfer(job, dst, queue)
            if event is None:
                reject("capacity")
                continue
            trial = [[] for _ in queues]
            for j in ready:
                item = replace(j, source=dst) if j is job else j
                trial[item.source].append(item)
            try:
                candidate = launch(trial, now+event["ms"])
            except Incompatible:
                reject("capacity")
                continue
            after, paused, _ = candidate
            lanes = {x.id: x for x in after.lanes}
            if (job.request.id not in lanes or not set(held) <= set(paused) | lanes.keys()
                    or any(k not in lanes or lanes[k].query < x.query for k, x in original.items())):
                reject("progress")
                continue
            end = now+event["ms"]+after.cost["ms"]
            if any(end > (j.times[-1]+target if j.times else j.request.arrival_ms+ttft)+1e-9
                   for j in ready if (target if j.times else ttft) is not None):
                reject("deadline")
                continue
            # Extrapolate only while the current all-decode cohort is unchanged.
            horizon = 1
            if lanes == original and all(x.decode for x in lanes.values()):
                horizon = min(j.prediction-len(j.times) for j in ready if j.request.id in lanes)
            gain = horizon*(before.cost["ms"]-after.cost["ms"])-event["ms"]
            if config.migration == "cost_aware" and gain <= config.min_gain_ms:
                reject("cost")
                continue
            score = (gain, drop) if config.migration == "cost_aware" else (drop, gain)
            if best is None or score > best[0]:
                event.update(request=job.request.id, source=src, destination=dst, horizon=horizon,
                             baseline_ms=before.cost["ms"], compute_ms=after.cost["ms"],
                             estimated_gain_ms=gain, load_drop=drop)
                best = score, job, event, candidate
    if best is None:
        return baseline, queues, decision
    _, job, event, candidate = best
    decision["event"] = event
    job.source = event["destination"]
    job.last_move = step
    job.migrations += 1
    updated = [[] for _ in queues]
    for j in ready:
        updated[j.source].append(j)
    cost = candidate[0].cost
    peaks = cost["ep"]["rank_peak_bytes"]
    peaks[job.source] = max(peaks[job.source], event["destination_peak_bytes"])
    if peaks[job.source] > cost["peak_bytes"]:
        cost.update(peak_bytes=peaks[job.source], peak_stage=event["destination_stage"])
        cost["ep"]["peak_rank"] = job.source
    cost["ms"] += event["ms"]
    cost["ops_ms"]["kv_migration"] = event["ms"]
    return candidate, updated, decision
