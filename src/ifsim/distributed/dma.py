"""Copy reservations shared by runtime migrations and prefix imports."""


class Engines:
    def __init__(self, cuda, serving, fabric):
        self.fabric = fabric
        self.kernel_mode = getattr(serving, "dma_policy", None) == "kernel"
        self.mode = serving.contention
        self.reserved = []
        n = getattr(cuda, "dma_engines", None) or serving.max_inflight
        self.engines = [0.0] * n
        self.streams = [0.0] * (getattr(cuda, "copy_streams", None) or n)

    def preview(self, now, event, dst):
        i = min(range(len(self.engines)), key=self.engines.__getitem__)
        j = min(range(len(self.streams)), key=self.streams.__getitem__)
        ready = max(now, self.streams[j])
        start = max(ready, self.engines[i])
        result = dict(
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

        t = start
        spans = []
        if self.mode != "none":
            for duration, load in self.phases(result):
                t, extra = self.price(t, duration, load)
                spans.extend(extra)
        else:
            t = start + event["ms"]
        result.update(
            end_ms=t, resource_wait_ms=max(0, t - start - event["ms"]), segments=spans
        )
        return result

    def commit(self, e):
        self.reserved.extend(e["segments"])
        self.engines[e["engine"]] = self.streams[e["stream"]] = e["end_ms"]

    def price(self, start, duration, load):
        # Earlier admissions own their booked service, later ones use residual bandwidth.
        load = {
            k: min(1.0, v)
            for k, v in load.items()
            if v > 0 and (self.mode == "full" or k.startswith("hbm/"))
        }
        if self.mode == "none" or not load or not duration:
            return start + duration, []
        t = start
        remaining = duration
        spans = []
        relevant = [
            x
            for x in self.reserved
            if x["end"] > start and x["load"].keys() & load.keys()
        ]
        while remaining > 0:
            speed = 1.0
            stop = float("inf")
            busy = {}
            for x in relevant:
                if x["start"] > t:
                    stop = min(stop, x["start"])
                elif x["end"] > t:
                    stop = min(stop, x["end"])
                    for key, v in x["load"].items():
                        busy[key] = busy.get(key, 0.0) + v
            for key, v in load.items():
                speed = min(speed, max(0.0, 1 - busy.get(key, 0.0)) / v)
            if speed <= 1e-12:
                t = stop
                continue
            end = min(stop, t + remaining / speed)
            spans.append(
                {
                    "start": t,
                    "end": end,
                    "load": {k: v * speed for k, v in load.items()},
                }
            )
            remaining = (
                0 if remaining / speed <= stop - t else remaining - speed * (end - t)
            )
            t = end
        return t, spans

    def phases(self, e):
        from collections import Counter

        f = self.fabric
        if "stage_bytes" in e:
            meta = dict(
                e,
                source_dp=e["src_replica"],
                destination_dp=e["dst_replica"],
                source=e["src_rank"],
                destination=e["dst_rank"],
            )
            for _, duration, use, _ in f.phases(meta):
                yield duration, use
            return
        read, write, link = Counter(), Counter(), Counter()
        for flow in e["flows"]:
            src = flow["src"]
            dst = flow["dst"] - e["target_offset"]
            n = flow["bytes"]
            read[f"hbm/external/{src}"] += n
            write[f"hbm/{dst}"] += n
            link[f"external-tx/{src}"] += n / max(
                1, e["max_send_bytes"], e["max_receive_bytes"]
            )
            for key, ratio in f.port(dst, e["inter_node"], "rx").items():
                link[key] += (
                    ratio * n / max(1, e["max_send_bytes"], e["max_receive_bytes"])
                )
        yield e["startup_ms"], {}
        yield e["read_ms"], {k: n / e["max_send_bytes"] for k, n in read.items()}
        yield e["link_ms"], {**{k: v*e.get("port_share", 1.) for k, v in link.items()}, **e.get("path_load", {})}
        yield e["write_ms"], {k: n / e["max_receive_bytes"] for k, n in write.items()}

    def stage(self, d, stage, start, duration, traffic):
        return self.price(start, duration, self.demand(d, stage, duration, traffic))

    def demand(self, d, stage, duration, traffic):
        f = self.fabric
        use = {}
        for rank, row in enumerate(traffic):
            gpu = f.group(d, rank, stage)
            hbm, local, remote = row[stage]
            if duration:
                use[f"hbm/{gpu}"] = 1000 * hbm / (duration * f.hw.hbm)
                for cross, n in [(False, local), (True, remote)]:
                    if not n:
                        continue
                    bw = (
                        f.topology.network_rate(f.p)
                        if cross and f.topology
                        else f.hw.link
                    )
                    for direction in ("tx", "rx"):
                        for key, ratio in f.port(gpu, cross, direction).items():
                            use[key] = 1000 * n * ratio / (duration * bw)
        return {
            k: min(1, v)
            for k, v in use.items()
            if v > 0 and (self.mode == "full" or k.startswith("hbm/"))
        }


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
        "resource_wait_ms": sum(e["resource_wait_ms"] for e in events),
    }
