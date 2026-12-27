"""Event-driven max-min sharing of residual bandwidth between copy engines."""

from math import inf

from ..distributed.dma import Engines


def rates(loads, capacity):
    x = [0.0] * len(loads)
    active = set(range(len(x)))
    while active:
        limits = {}
        for k in {k for i in active for k in loads[i]}:
            demand = sum(loads[i].get(k, 0) for i in active)
            if demand:
                used = sum(v * load.get(k, 0) for v, load in zip(x, loads))
                limits[k] = max(0, capacity.get(k, 1) - used) / demand
        step = min([1 - max(x[i] for i in active), *limits.values()])
        blocked = {k for k, v in limits.items() if v <= step}
        for i in active:
            x[i] += step
        active = {
            i for i in active if x[i] < 1 - 1e-12 and not blocked.intersection(loads[i])
        }
    return x


class Fair(Engines):
    def __init__(self, *args):
        super().__init__(*args)
        self.queue = []
        self.running = {}
        self.compute = {}
        self.imports = []

    def preview(self, now, event, dst):
        return dict(event, queued_ms=now, end_ms=inf, dst_replica=dst, segments=[])

    def commit(self, e):
        self.queue.append(e)

    def advance(self, now, wake):
        while self.queue and len(self.running) < min(
            len(self.engines), len(self.streams)
        ):
            e = self.queue.pop(0)
            i = min(range(len(self.engines)), key=self.engines.__getitem__)
            j = min(range(len(self.streams)), key=self.streams.__getitem__)
            wait = max(0, self.streams[j] - e["queued_ms"])
            e.update(
                engine=i,
                stream=j,
                start_ms=now,
                queue_ms=now - e["queued_ms"],
                stream_wait_ms=wait,
                engine_wait_ms=max(0, now - e["queued_ms"] - wait),
            )
            self.engines[i] = self.streams[j] = inf
            phases = [
                [
                    duration,
                    {
                        k: v
                        for k, v in load.items()
                        if v > 0 and (self.mode == "full" or k.startswith("hbm/"))
                    },
                ]
                for duration, load in self.phases(e)
                if duration > 0
            ]
            self.running[i] = (e, phases or [[0, {}]])
        flows = [*self.running.values(), *self.compute.values()]
        if not flows:
            return wake
        cap = {}
        for span in self.reserved:
            if span["start"] > now:
                wake = min(wake, span["start"])
            elif span["end"] > now:
                wake = min(wake, span["end"])
                for k, v in span["load"].items():
                    cap[k] = max(0, cap.get(k, 1) - v)
        speeds = rates([ph[0][1] for _, ph in flows], cap)
        for speed, (_, ph) in zip(speeds, flows):
            if speed:
                wake = min(wake, now + ph[0][0] / speed)
        for speed, (e, ph) in zip(speeds, flows):
            left, load = ph[0]
            if wake > now:
                e["segments"].append(
                    {
                        "start": now,
                        "end": wake,
                        "speed": speed,
                        **({"kernels": e["_names"][-len(ph)]} if "_names" in e else {}),
                        "load": {k: v * speed for k, v in load.items()},
                    }
                )
            if speed and now + left / speed <= wake:
                ph.pop(0)
            else:
                ph[0][0] = max(0, left - speed * (wake - now))
            if not ph:
                e.update(
                    end_ms=wake, resource_wait_ms=max(0, wake - e["start_ms"] - e["ms"])
                )
                e.pop("_names", None)
                if "engine" not in e:
                    self.complete(e, wake)
                    continue
                self.engines[e["engine"]] = self.streams[e["stream"]] = wake
                del self.running[e["engine"]]
        return wake


class Joint(Fair):
    """Advance one active kernel per stage alongside the DMA phases."""

    def __init__(self, *args):
        super().__init__(*args)
        self.queues = {}
        self.tasks = {}

    def enqueue(self, d, events, now, finish, rollback=0):
        self.reserved.clear()
        for event in events:
            event["ms"] = event["end_ms"] - event["start_ms"]
            event["demand"] = event["segments"][0]["load"] if event["segments"] else {}
            event["segments"] = []
            event["end_ms"] = inf
        events[-1]["ms"] -= rollback
        events[-1]["rollback"] = rollback
        events[-1]["rollback_ms"] = rollback
        self.submit(d, events, now, finish)

    def submit(self, d, events, now, finish):
        key = (d, events[0]["stage"])
        self.queues.setdefault(key, []).append((now, events, finish))

    def occupied(self, d):
        return (d, 0) in self.compute or self.queues.get((d, 0))

    def advance(self, now, wake):
        for key, q in self.queues.items():
            if q and key not in self.compute:
                ready, events, finish = q.pop(0)
                e = events[0]
                e.update(start_ms=now, wait_ms=now - ready)
                phases = [[max(0, e["ms"]), e.pop("demand")]]
                slices = e.pop("_slices", None)
                if slices:
                    phases = [[duration, demand] for duration, demand, _ in slices]
                    e["_names"] = [names for _, _, names in slices]
                if e.get("rollback"):
                    if slices:
                        e["_names"].append(["rollback"])
                    phases.append([e["rollback"], {}])
                self.tasks[id(e)] = (key, events, finish)
                self.compute[key] = (e, phases)
        return super().advance(now, wake)

    def complete(self, e, t):
        key, events, finish = self.tasks.pop(id(e))
        del self.compute[key]
        e["resource_wait_ms"] = max(
            0, t - e["start_ms"] - e["ms"] - e.pop("rollback", 0)
        )
        if len(events) > 1:
            self.submit(key[0], events[1:], t, finish)
        else:
            finish(t)

    def pipeline(self, cost, now, background):
        d = cost["replica"]

        def finish(t):
            cost.update(end_ms=t, ms=t - now)
            if cost.get("background", {}).get("rows"):
                background.ready[d] = t

        cost["end_ms"] = inf
        self.enqueue(
            d, cost["pipeline"]["events"], now, finish, cost.get("rollback_ms", 0)
        )

    def local_draft(self, d, record, spec, stage):
        log = record["draft"]
        for e in log["passes"]:
            e["stage"] = stage

        def finish(t):
            log.update(start_ms=log["passes"][0]["start_ms"], end_ms=t)
            spec.draft_ms += sum(v["end_ms"] - v["start_ms"] for v in log["passes"])
            spec.ready.update(dict.fromkeys(log["depths"], t))

        spec.ready.update(dict.fromkeys(log["depths"], inf))
        self.enqueue(d, log["passes"], record["end_ms"], finish)
