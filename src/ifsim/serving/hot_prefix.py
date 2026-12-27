"""A page-aligned radix tree per DP/EP endpoint with pinned admission reads."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import replace
from ifsim.execution_engine.cuda import Kernel


class PrefixPool:
    def __init__(self, cfg, arrivals, span, window):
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
            namespace = (
                ("group", t.prefix_group)
                if cfg.sharing and t.prefix_group
                else ("tenant", t.name)
            )
            variant = serial[namespace] % cfg.variants
            serial[namespace] += 1
            length = min(cfg.tokens, window or cfg.tokens, r.prompt - 1) // span
            self.eligible[r.id] = length * span
            self.keys[r.id] = tuple(
                (namespace, None if i < cfg.common_tokens // span else variant, i)
                for i in range(min(length, cfg.pages))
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

    def finish(self, j, lane):
        k = lane.id
        if k in self.pending:
            d, i = self.pending.pop(k)
            for key in self.keys[k][: self.read[k]]:
                self.pins[d, i, key] -= 1
                if not self.pins[d, i, key]:
                    del self.pins[d, i, key]
        if not lane.emit or k in self.committed:
            return
        self.committed.add(k)
        d, i = j.replica, j.source
        tree = self.trees[d, i]
        for n, key in enumerate(self.keys[k]):
            if key in tree:
                tree.move_to_end(key)
                continue
            if len(tree) == self.cfg.pages:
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
            fills=sum(self.fills.values()),
            pool_pages=self.cfg.pages,
            page_span=self.span,
            resident_bytes_per_stage=[g * self.cfg.pages for g in self.geometry],
            peak_possible_tokens=self.span * self.cfg.pages,
            final_pages=sum(map(len, self.trees.values())),
        )

    def price(self, program, lanes, work, times, local, bw, policy):
        # Each private copy requires one HBM read and one write. First-emission
        # publication reserves the entire candidate image even on a concurrent miss.
        read = sum(self.read.get(l.id, 0) for l in lanes if l.id in self.pending)
        fill = sum(
            len(self.keys[l.id]) - self.read.get(l.id, 0)
            for l in lanes
            if l.emit and l.id not in self.committed
        )
        local = [
            replace(m, cache=m.cache + self.cfg.pages * stride)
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
                                pages=pages,
                            )
                        )
        if program.breakdown:
            program.breakdown["kernels"] = trace
            for field in ("hbm_bytes", "ms", "delta_ms", "kernels", "setup_ms"):
                program.breakdown["summary"][field] = work["integrated_" + field]
        return local
