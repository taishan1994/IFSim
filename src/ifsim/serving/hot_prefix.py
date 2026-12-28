"""A page-aligned radix tree per DP/EP endpoint with pinned admission reads."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import replace
from ifsim.execution_engine.cuda import Kernel


class PrefixPool:
    def __init__(self, cfg, arrivals, span, window, recurrent=False):
        from .snapshots import Layout, identity
        self.layout = Layout(span, span, recurrent)
        self.slots = cfg.pages // self.layout.pages
        self.written = Counter()
        span = self.layout.width
        self.cfg = cfg
        self.span = span
        self.trees = defaultdict(OrderedDict)
        self.keys = {}
        self.eligible = {}
        self.pins = Counter()
        self.pending = {}
        self.read = {}
        self.committed = set()
        self.hits = {}
        self.fills = Counter()
        self.summary = Counter(evictions=0, invalidated=0, skipped_writes=0)
        self.geometry = ()
        serial = Counter()
        for t, r in arrivals:
            namespace = self.layout.key(identity(t, r.cache_namespace, cfg.sharing))
            variant = serial[namespace] % cfg.variants
            serial[namespace] += 1
            length = min(cfg.tokens, window or cfg.tokens, r.prompt - 1, int(r.prompt*cfg.reuse_fraction)) // span
            self.eligible[r.id] = length * span
            self.keys[r.id] = tuple(
                (namespace, None if i < cfg.common_tokens // span else variant, i)
                for i in range(min(length, self.slots))
            )

    def match(self, k, d, i):
        tree = self.trees[d, i]
        for n, key in enumerate(self.keys[k]):
            if key not in tree:
                return n
        return len(self.keys[k])

    def admit(self, j):
        d, i = j.replica, j.source
        k = j.request.id
        n = self.match(k, d, i)
        self.hits[k] = n * self.span
        self.read[k] = n
        j.cached = n * self.span
        self.pending[k] = (d, i)
        for key in self.keys[k][:n]:
            self.trees[d, i].move_to_end(key)
            self.pins[d, i, key] += 1

    def bound(self, job, width):
        start = job.context or job.cached
        if self.layout.capture and start < len(self.keys[job.request.id]) * self.span:
            return min(width, self.span-start % self.span)
        return width

    def through(self, lane):
        if self.layout.capture:
            return min(len(self.keys[lane.id]), (lane.history + lane.query)//self.span)
        return len(self.keys[lane.id]) if lane.emit else 0

    def unpin(self, k):
        if k in self.pending:
            d, i = self.pending.pop(k)
            for key in self.keys[k][: self.read[k]]:
                self.pins[d, i, key] -= 1
                if not self.pins[d, i, key]:
                    del self.pins[d, i, key]
    def finish(self, j, lane):
        k = lane.id
        self.unpin(k)
        if k in self.committed:
            return
        stop = self.through(lane)
        if lane.emit:
            self.committed.add(k)
        if not stop or self.written[k] >= stop:
            return
        self.written[k] = stop
        d, i = j.replica, j.source
        tree = self.trees[d, i]
        for n, key in enumerate(self.keys[k][:stop]):
            if key in tree:
                tree.move_to_end(key)
                continue
            if self.layout.capture and n < max(self.read[k], stop-1):
                # Never reconstruct an old recurrent image from the newest state.
                self.summary["skipped_writes"] += 1
                break
            if len(tree) == self.slots:
                ancestors = set(tree.values())
                victim = next(
                    (
                        x
                        for x in tree
                        if x not in ancestors
                        and not self.pins[d, i, x]
                        and x not in self.keys[k][:n]
                    ),
                    None,
                )
                if victim is None:
                    self.summary["skipped_writes"] += len(self.keys[k]) - n
                    break
                del tree[victim]
                self.summary["evictions"] += 1
            tree[key] = self.keys[k][n - 1] if n else None
            self.fills[k] += 1

    def clear(self, d):
        if any(a == d for a, _, _ in self.pins):
            raise RuntimeError("attempt to reclaim a live prefix extent")
        for key in [key for key in self.trees if key[0] == d]:
            self.summary["invalidated"] += len(self.trees.pop(key))

    def report(self, rows):
        scoped = [r for r in rows if r["id"] in self.hits]
        hits = sum(self.hits[r["id"]] for r in scoped)
        denominator = sum(self.eligible[r["id"]] for r in scoped)
        return dict(
            self.summary,
            hit_tokens=hits,
            eligible_tokens=denominator,
            hit_rate=hits / denominator if denominator else 0,
            fills=sum(self.fills.values())*self.layout.pages,
            pool_pages=self.cfg.pages,
            page_span=self.layout.page,
            resident_bytes_per_stage=[g * self.slots for g in self.geometry],
            peak_possible_tokens=self.span * self.slots,
            final_pages=sum(map(len, self.trees.values()))*self.layout.pages,
            **({"layout": self.layout.report(), "active_pins": sum(self.pins.values())}
               if self.layout.cfg else {}),
        )

    def price(self, program, lanes, work, times, local, bw, policy):
        # Each private copy requires one HBM read and one write. First-emission
        # publication reserves the entire candidate image even on a concurrent miss.
        read = sum(self.read.get(l.id, 0) for l in lanes if l.id in self.pending)
        fill = sum(
            max(0, self.through(l) - max(self.written[l.id], self.read.get(l.id, 0)))
            for l in lanes if l.id not in self.committed
        )
        local = [
            replace(m, cache=m.cache + self.slots * stride)
            for m, stride in zip(local, self.geometry)
        ]
        if not (read or fill):
            return local
        rows = defaultdict(list)
        for x in program.settled:
            rows[x[0]].append(x)
        program.settled = []
        trace = []
        by_stage = defaultdict(list)
        if program.breakdown:
            for t in program.breakdown["kernels"]:
                by_stage[t["stage"]].append(t)
        for stage, stride in enumerate(self.geometry):
            for name, pages in [
                ("prefix_read", read),
                ("model", 0),
                ("prefix_fill", fill),
            ]:
                if name == "model":
                    program.settled.extend(rows[stage])
                    trace.extend(by_stage[stage])
                elif pages and stride:
                    traffic = 2 * pages * stride
                    ms = 1000 * traffic / bw + policy.kernel_us / 1000
                    k = Kernel(name, ms, traffic, 0, 0, ())
                    program.settled.append((stage, -1, k))
                    times[name] = times.get(name, 0) + ms
                    work.update(
                        {
                            name + "_bytes": traffic,
                            "integrated_setup_ms": policy.kernel_us / 1000,
                            "integrated_hbm_bytes": traffic,
                            "integrated_ms": ms,
                            "integrated_delta_ms": ms,
                            "integrated_prefix_delta_ms": 1000 * traffic / bw,
                            "integrated_kernels": 1,
                            "local_ms": ms,
                        }
                    )
                    if program.breakdown:
                        trace.append(
                            dict(
                                stage=stage,
                                layer=-1,
                                name=name,
                                ms=ms,
                                hbm_bytes=traffic,
                                local_bytes=0,
                                remote_bytes=0,
                                origin=(name,),
                                pages=pages*self.layout.pages,
                            )
                        )
        if program.breakdown:
            program.breakdown["kernels"] = trace
            for field in ("hbm_bytes", "ms", "delta_ms", "kernels", "setup_ms", "prefix_delta_ms"):
                program.breakdown["summary"][field] = work["integrated_" + field]
        return local
