"""Event-driven max-min sharing of residual bandwidth between copy engines."""

from math import inf

from .dma import Engines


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
        if not self.running:
            return wake
        cap = {}
        for span in self.reserved:
            if span["start"] > now:
                wake = min(wake, span["start"])
            elif span["end"] > now:
                wake = min(wake, span["end"])
                for k, v in span["load"].items():
                    cap[k] = max(0, cap.get(k, 1) - v)
        speeds = rates([ph[0][1] for _, ph in self.running.values()], cap)
        for speed, (_, ph) in zip(speeds, self.running.values()):
            if speed:
                wake = min(wake, now + ph[0][0] / speed)
        for speed, (e, ph) in zip(speeds, list(self.running.values())):
            left, load = ph[0]
            if wake > now:
                e["segments"].append(
                    {
                        "start": now,
                        "end": wake,
                        "speed": speed,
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
                self.engines[e["engine"]] = self.streams[e["stream"]] = wake
                del self.running[e["engine"]]
        return wake
