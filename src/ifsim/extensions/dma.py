"""Copy reservations shared by runtime migrations and prefix imports."""


class Engines:
    def __init__(self, cuda, serving):
        n = getattr(cuda, "dma_engines", None) or serving.max_inflight
        self.engines = [0.0] * n
        self.streams = [0.0] * (getattr(cuda, "copy_streams", None) or n)

    def preview(self, now, event, dst):
        i = min(range(len(self.engines)), key=self.engines.__getitem__)
        j = min(range(len(self.streams)), key=self.streams.__getitem__)
        ready = max(now, self.streams[j])
        start = max(ready, self.engines[i])
        return dict(
            event,
            engine=i,
            stream=j,
            queued_ms=now,
            queue_ms=start - now,
            stream_wait_ms=ready - now,
            engine_wait_ms=start - ready,
            start_ms=start,
            end_ms=start + event["ms"],
            dst_replica=dst,
        )

    def commit(self, e):
        self.engines[e["engine"]] = self.streams[e["stream"]] = e["end_ms"]


def summary(events):
    edges = sorted(
        (e[k], v)
        for e in events
        if e["end_ms"] > e["start_ms"]
        for k, v in (("start_ms", 1), ("end_ms", -1))
    )
    count = peak = 0
    last = wall = 0.0
    for t, delta in edges:
        if count:
            wall += t - last
        count += delta
        peak = max(count, peak)
        last = t
    return {
        "peak_dma": peak,
        "dma_wall_ms": wall,
        "engine_wait_ms": sum(e["engine_wait_ms"] for e in events),
        "stream_wait_ms": sum(e["stream_wait_ms"] for e in events),
        "operations": len(events),
    }
