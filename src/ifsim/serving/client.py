"""Client-side FCFS queues and causal closed-loop admission over Planner events."""

from contextvars import ContextVar
from dataclasses import replace
from heapq import heapify, heappop, heappush
from itertools import accumulate, pairwise
from .continuous import Request, distribution

_active = ContextVar("ifsim_client", default=False)


def ingress(trace, cfg):
    from ifsim.planner.pricing import applied
    applied("host")
    pool = [0.0] * cfg.workers
    link = 0.0
    rows = {}
    ready = []
    for r in sorted(trace, key=lambda r: r.arrival_ms):
        at = r.arrival_ms + cfg.inbound_ms
        link = max(link, at) + r.prompt * cfg.wire
        start = max(link, heappop(pool))
        end = start + (cfg.schedule_us + r.prompt * cfg.tokenize_us) / 1000
        heappush(pool, end)
        rows[r.id] = dict(
            id=r.id,
            arrival_ms=r.arrival_ms,
            ingress_ms=end - r.arrival_ms,
            ingress_queue_ms=start - link,
            ready_ms=end,
            token_ms=[],
        )
        ready.append(replace(r, arrival_ms=end))
    return ready, rows


def deliver(times, rows, cfg, *, static=False):
    """One outstanding CPU task per request. Different streams can make progress."""
    from ifsim.planner.pricing import active
    state = active.get() or {}
    if cfg.flow_control and static:
        from .packets import fixed
        fixed(cfg,times,rows)
    elif cfg.flow_control and state.get("packets"):
        state["packets"].populate(rows,times)
    else:
        offline(times, rows, cfg)
    for k, r in rows.items():
        ts = r["token_ms"]
        if ts:
            r.update(ttft_ms=ts[0]-r["arrival_ms"], completion_ms=ts[-1],
                     latency_ms=ts[-1]-r["arrival_ms"], device_token_ms=times[k],
                     tpot_ms=(ts[-1]-ts[0])/(len(ts)-1) if len(ts)>1 else None)
    return rows


def offline(times, rows, cfg):
    pool = [0.0] * cfg.output_workers
    releases = [(ts[0], k, 0) for k, ts in times.items() if ts]
    heapify(releases)
    link = 0.0
    while releases:
        at, key, i = heappop(releases)
        start = max(at, heappop(pool))
        end = start + cfg.output_ms
        heappush(pool, end)
        size = i+1-len(rows[key]["token_ms"])
        if size == cfg.stream_tokens or i+1 == len(times[key]):
            link = max(link, end) + cfg.wire*size
            rows[key]["token_ms"].extend([link + cfg.outbound_ms]*size)
        if i + 1 < len(times[key]):
            heappush(releases, (max(times[key][i + 1], end), key, i + 1))


def device_paths(result, n):
    count = result.plan.requests
    pp = result.extensions.get("pipeline", {})
    if "token_ms" in pp:
        weights = pp.get("token_weights", pp["batches"])
        if (
            len(weights) != len(pp["token_ms"])
            or sum(weights) != result.plan.batch
            or any(type(w) is not int or w < 1 for w in weights)
        ):
            raise ValueError("invalid pipeline token weights")
        paths = [t for t, w in zip(pp["token_ms"], weights) for _ in range(w)]
        if count % len(paths):
            raise ValueError("invalid pipeline token weights")
        paths *= count // len(paths)
    else:
        gaps = result.decode_intervals or [result.tpot_ms] * (n - 1)
        paths = [list(accumulate([result.ttft_ms, *gaps]))] * count
    if any(len(t) != n for t in paths):
        raise ValueError("incomplete GPU token trace")
    return paths


def request_samples(result, n):
    if "client" in result.extensions:
        return result.extensions["client"]["requests"]
    return [
        dict(
            arrival_ms=0,
            token_ms=ts,
            ttft_ms=ts[0],
            tpot_ms=(ts[-1] - ts[0]) / (n - 1) if n > 1 else None,
            latency_ms=ts[-1],
            completion_ms=ts[-1],
        )
        for ts in device_paths(result, n)
    ]


def static_client(result, opts, cfg):
    count = result.plan.requests
    n = opts.get("output", 128)
    ready, rows = ingress(
        [Request(str(i), opts.get("prompt", 512), n) for i in range(count)], cfg
    )
    start = max(r.arrival_ms for r in ready)
    paths = device_paths(result, n)
    times = {str(i): [start + t for t in ts] for i, ts in enumerate(paths)}
    deliver(times, rows, cfg, static=True)
    batch = [max(ts) for ts in zip(*(r["token_ms"] for r in rows.values()))]
    gaps = tuple(b - a for a, b in pairwise(batch))
    tpot = (batch[-1] - batch[0]) / (n - 1) if n > 1 else None
    summary = dict(
        requests=list(rows.values()),
        device_ttft_ms=result.ttft_ms,
        device_tpot_ms=result.tpot_ms,
        first_ready_ms=start,
        completion_ms=batch[-1],
    )
    dec = result.decode_ms.copy()
    if n > 1:
        dec["client"] = tpot - result.tpot_ms
    return replace(
        result,
        ttft_ms=batch[0],
        tpot_ms=tpot,
        decode_intervals=gaps,
        output_tps=1000 * count * n / batch[-1],
        combined_output_tps=1000 * (count * n + result.background_tokens) / batch[-1],
        prefill_ms=dict(result.prefill_ms, client=batch[0] - result.ttft_ms),
        decode_ms=dec,
        extensions=dict(result.extensions, client=summary),
    )


def deadlines(reports, first, slo):
    joint = None
    if slo:
        for r in reports:
            r["missed_intervals"] = sum(
                b - a > slo["target_ms"] + 1e-9 for a, b in pairwise(r["token_ms"])
            )
        missed = sum(r["missed_intervals"] for r in reports)
        total = sum(len(r["token_ms"]) - 1 for r in reports)
        slo = dict(
            slo,
            missed=missed,
            met=not missed,
            intervals=total,
            attainment=1 - missed / total if total else None,
        )
    if first:
        for r in reports:
            r["ttft_slack_ms"] = first["target_ms"] - r["ttft_ms"]
            r["missed_ttft"] = r["ttft_slack_ms"] < -1e-9
        missed = sum(r["missed_ttft"] for r in reports)
        first = dict(
            first, missed=missed, met=not missed, attainment=1 - missed / len(reports)
        )
        if slo:
            for r in reports:
                r["joint_met"] = not (r["missed_intervals"] or r["missed_ttft"])
            failures = [r["id"] for r in reports if not r["joint_met"]]
            joint = dict(
                failed_requests=failures,
                met=not failures,
                attainment=1 - len(failures) / len(reports),
            )
    return first, slo, joint


def continuous_result(x, rows, passes):
    reports = [dict(r, **rows[r["id"]]) for r in x.requests]
    for r in reports:
        r["device_queue_ms"] = r["queue_ms"]
        r["queue_ms"] = r["start_ms"] - r["arrival_ms"]
    elapsed = max(r["completion_ms"] for r in reports) - min(
        r["arrival_ms"] for r in reports
    )
    metrics = x.metrics.copy()
    for k in (
        "queue_ms",
        "ttft_ms",
        "tpot_ms",
        "latency_ms",
        "ingress_ms",
        "ingress_queue_ms",
        "device_queue_ms",
    ):
        metrics[k] = distribution(r[k] for r in reports)
    metrics["itl_ms"] = distribution(
        b - a for r in reports for a, b in pairwise(r["token_ms"])
    )
    metrics["client"] = dict(
        passes=passes, device_elapsed_ms=x.elapsed_ms, device_output_tps=x.output_tps
    )
    tokens = sum(len(r["token_ms"]) for r in reports)
    if any("cancelled" in r for r in reports):
        metrics["goodput_tps"] = 1000*sum(len(r["token_ms"]) for r in reports if not r["cancelled"])/elapsed
        metrics["client"].update(cancelled=[r["id"] for r in reports if r["cancelled"]],
                                 backpressure_ms=sum(r["backpressure_ms"] for r in reports))
    if "background" in metrics:
        bg = metrics["background"]
        metrics["background"] = dict(
            bg, combined_output_tps=1000 * (tokens + bg["tokens"]) / elapsed
        )
    first, slo, joint = deadlines(reports, x.ttft_slo, x.tpot_slo)
    return replace(
        x,
        requests=reports,
        metrics=metrics,
        elapsed_ms=elapsed,
        output_tps=1000 * tokens / elapsed,
        ttft_ms=metrics["ttft_ms"]["mean"],
        tpot_ms=(metrics["tpot_ms"] or {}).get("mean"),
        ttft_slo=first,
        tpot_slo=slo,
        joint_slo=joint,
    )


def serve(run, plan, options, cfg):
    req = options.get("requests")
    if _active.get() or (req is not None and not isinstance(req, (list, tuple))):
        return run(options)
    mark = _active.set(True)
    try:
        if any(options.get(k) is not None for k in ("pd", "agent", "prefix_cache")):
            return run(options)
        if options.get("traffic") is not None:
            raise ValueError("open host timing requires integrated.elastic")
        if req is None:
            result = static_client(run(options), options, cfg)
            if cfg.cancel_after_ms:
                samples = result.extensions["client"]["requests"]
                limit = min((i + 1 for r in samples for i,t in enumerate(r["device_token_ms"])
                             if t > cfg.cancel_after_ms), default=options.get("output",128))
                if limit < options.get("output",128):
                    short = dict(options,output=limit)
                    result = static_client(run(short),short,cfg)
                for row in result.extensions["client"]["requests"]:
                    row["truncated_tokens"] = options.get("output",128) - limit
                    row["cancelled"] = row["cancelled"] or limit < options.get("output",128)
                result.extensions["client"]["cancelled"] = [
                    r["id"] for r in result.extensions["client"]["requests"] if r["cancelled"]]
            return result
        trace = [Request(**r) if isinstance(r, dict) else r for r in req]
        loop = options.get("closed_loop", False)
        if loop and any(r.arrival_ms for r in trace):
            raise ValueError("closed_loop requires zero initial arrival_ms")
        if len({r.id for r in trace}) != len(trace):
            raise ValueError("duplicate request id")
        sent = trace[: plan.requests] if loop else trace
        passes = 0
        while True:
            passes += 1
            ready, rows = ingress(sent, cfg)
            from ifsim.planner.pricing import active
            if active.get() is not None:
                active.get()["client_arrivals"] = {r.id:r.arrival_ms for r in sent}
                active.get().pop("input_events",None)
            x = run(dict(options, requests=ready, closed_loop=False))
            deliver({r["id"]: r["token_ms"] for r in x.requests}, rows, cfg)
            if cfg.cancel_after_ms:
                for request in sent:
                    row = rows[request.id]
                    row["truncated_tokens"] = request.output - len(row["token_ms"])
            if len(sent) == len(trace):
                return continuous_result(x, rows, passes)
            # Replay only through the next completion frontier. Future arrivals
            # cannot change the token that released this concurrency slot.
            frontier = sorted(r["completion_ms"] for r in rows.values())
            cursor = len(sent) - plan.requests
            when = frontier[cursor]
            while (
                cursor < len(frontier)
                and frontier[cursor] == when
                and len(sent) < len(trace)
            ):
                sent.append(replace(trace[len(sent)], arrival_ms=when))
                cursor += 1
    finally:
        _active.reset(mark)


class Online:
    """Incremental host queues for PD, dependent turns and elastic pools."""

    def __init__(self, cfg, push):
        self.cfg = cfg
        self.push = push
        self.in_cpu = [0.0] * cfg.workers
        self.out_cpu = [0.0] * cfg.output_workers
        self.in_link = self.out_link = 0.0
        self.rows = {}
        self.busy = set()
        self.processed = {}
        self.cancelled = set()

    def admit(self, job, now):
        from ifsim.planner.pricing import applied
        applied("host")
        cfg = self.cfg
        r = job.req
        self.in_link = max(self.in_link, now + cfg.inbound_ms) + r.prompt * cfg.wire
        start = max(self.in_link, heappop(self.in_cpu))
        ready = start + (cfg.schedule_us + r.prompt * cfg.tokenize_us) / 1000
        heappush(self.in_cpu, ready)
        self.rows[job] = dict(
            ready_ms=ready,
            ingress_ms=ready - job.arrival,
            ingress_queue_ms=start - self.in_link,
            token_ms=[],
        )
        self.push(ready, "client_ready", job)

    def credit(self, job, now):
        limit = self.cfg.max_pending_tokens
        return not limit or job.generated < limit or (
            len(self.rows[job]["token_ms"]) > job.generated-limit
            and self.rows[job]["token_ms"][job.generated-limit] <= now + 1e-10)

    def expire(self, job, now, produced):
        if self.cfg.cancel_after_ms and now > job.arrival + self.cfg.cancel_after_ms:
            self.cancelled.add(job)
            if produced < job.req.output:
                from .packets import trim
                job.req = trim(job.req,produced)

    def emit(self, job, now):
        # Only a single CPU task per stream may be queued at once. A stream
        # with a backlog rejoins the ready queue after its current task.
        times = self.rows[job]["token_ms"]
        seen = self.processed.get(job,0)
        if job in self.busy or seen >= job.generated:
            return
        self.busy.add(job)
        cfg = self.cfg
        start = max(now, heappop(self.out_cpu))
        end = start + cfg.output_ms
        heappush(self.out_cpu, end)
        self.processed[job] = seen + 1
        self.push(end, "client_free", job)
        size = seen+1-len(times)
        if size == cfg.stream_tokens or seen+1 == job.req.output:
            self.out_link = max(self.out_link, end) + size*cfg.wire
            for _ in range(size):
                times.append(self.out_link + cfg.outbound_ms)
                self.push(times[-1], "client_token", (job, len(times)))

    def close(self,job,now):
        """A cancellation before verify releases the final partial output packet."""
        times = self.rows[job]["token_ms"]
        if self.processed.get(job,0) < job.generated:
            return False
        if len(times) == job.generated:
            return times[-1] <= now + 1e-10
        size = job.generated-len(times)
        self.out_link = max(now,self.out_link)+size*self.cfg.wire
        for _ in range(size):
            times.append(self.out_link+self.cfg.outbound_ms)
            self.push(times[-1],"client_token",(job,len(times)))
        return False

    def next(self, job, now):
        self.busy.remove(job)
        self.emit(job, now)

    def report(self, job, row):
        row.update(self.rows.pop(job))
        self.processed.pop(job,None)
        if self.cfg.cancel_after_ms:
            row["cancelled"] = job in self.cancelled
        ts = row["token_ms"]
        row.update(
            device_token_ms=job.token_ms,
            device_first_ms=job.first,
            device_queue_ms=job.start - row["ready_ms"],
            device_end_ms=job.last,
            first_ms=ts[0],
            ttft_ms=ts[0] - job.arrival,
            first_gap_ms=ts[1] - ts[0] if len(ts) > 1 else None,
            max_gap_ms=max((b - a for a, b in pairwise(ts)), default=None),
            tpot_ms=(ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else None,
        )
