"""Topology-aware prefix reuse, turn dependencies and speculative copies."""

from collections import Counter, defaultdict, deque
from dataclasses import replace
from functools import lru_cache
from math import ceil, inf

from .continuous import Lane
from .prefix_cache import TIERS, Entry, PrefixStore
from .reshard import reshard_kv


def expand_turns(trace):
    """Child prompts contain only the new user or tool input on entry."""
    children = defaultdict(list)
    roots = []
    for r in trace:
        if r.parent_id is None:
            roots.append(r)
        else:
            children[r.parent_id].append(r)
    queue = deque(roots)
    expanded = []
    successors = defaultdict(list)
    while queue:
        r = queue.popleft()
        expanded.append(r)
        for child in children[r.id]:
            if child.cache_namespace != r.cache_namespace:
                raise ValueError("parent and child must share a cache namespace")
            if not r.token_ids or len(r.token_ids) != r.prompt or r.generated_ids is None:
                raise ValueError("turn parents require complete token_ids and generated_ids")
            ids = r.token_ids + r.generated_ids
            nxt = replace(child, prompt=len(ids) + child.prompt, token_ids=ids + (child.token_ids or ()))
            successors[r.id].append(nxt)
            queue.append(nxt)
    if len(expanded) != len(trace):
        raise ValueError("cyclic or missing turn parent")
    return expanded, roots, successors


def unfinished(tasks):
    return {t for t in tasks if t.end is None}


class JointStore(PrefixStore):
    def __init__(self, cfg, model, plan, device, options, trace, timeline, *, fabric, workers, cap, target):
        super().__init__(cfg, model, plan, device, options, trace, timeline)
        self.fabric = f = fabric
        self.model, self.options = model, options
        self.ep = f.p.plan.ep
        self.locations = [(i, k) for i in range(workers) for k in range(self.ep)]
        self.cap, self.target = cap, target
        self.pending = {}
        self.readers = {}
        self.replicas = {}
        self.held = defaultdict(set)
        self.returning = defaultdict(set)
        self.hot = Counter()
        self.weights = {}
        self.decisions = {}
        for req in trace:
            if req.generated_ids and req.token_ids and len(req.token_ids) == req.prompt:
                self.paths[req.id] = self.tree.path(
                    req.token_ids + req.generated_ids[:-1], req.cache_namespace
                )
        for rank in range(self.ep):
            info = self.volume(f.p.plan, 0, rank)
            weights = Counter()
            for flow in info["flows"]:
                weights[flow["dst"] - info["target_offset"]] += flow["bytes"] / self.size
            self.weights[rank] = weights
        self.suffix = lru_cache(maxsize=2048)(self._suffix)

    def volume(self, source, sr, dr):
        return reshard_kv(
            self.model,
            source,
            self.fabric.p.plan,
            self.width,
            kv_dtype=self.options.get("kv_dtype", "bf16"),
            kv_group_size=self.options.get("kv_group_size"),
            routes=[(sr, dr, 1)],
        )

    def _suffix(self, length, start, known):
        p = self.fabric.p
        span = self.options.get("block", 1) * p.plan.kv_ranks
        pages = ceil(min(length, self.model.window or length) / span)
        total = 0.0
        while start < length:
            q = min(length - start, self.cap)
            if self.model.gdn_layers and any(self.limit) and start < known:
                q = min(q, self.width - start % self.width)
            lane = Lane("forecast", start, q, False, start + q == length, 0)
            bill = p.evaluate([([lane], pages, 0)] + [([], 0, 0)] * (self.ep - 1), 1, p.algorithm)
            if bill is None:
                return inf
            total += bill["ms"]
            start += q
        return total

    def stages(self, site, a, b):
        levels = range(a + 1, b + 1) if a < b else range(a, b, -1)
        return [self.fabric.host(site, self.weights[site[1]], level) for level in levels]

    def peer(self, src, dst):
        return self.fabric.peer(src, dst, self.weights[src[1]], self.weights[dst[1]])

    def choices(self, req, site, now, arrival):
        path = self.paths[req.id][: (req.prompt - 1) // self.width]
        hits = []
        fetch = [0.0]
        snapshot = self.fabric.forecast(now)
        for node in path:
            opts = []
            for origin, blocks in self.sites.items():
                e = blocks.get(node)
                if not e or (origin != site and (not self.cfg.sharing or e.tier)):
                    continue
                kind = TIERS[e.tier] if site == origin else "peer"
                stages = [self.peer(origin, site)] if kind == "peer" else self.stages(site, e.tier, 0)
                wait = self.fabric.estimate(snapshot, fetch[-1], self.pending.get(e, ()), stages, self.size)
                opts.append((wait, kind, e, stages))
            if not opts:
                break
            delay, kind, e, stages = min(opts, key=lambda x: (x[0], x[1] != "hbm"))
            hits.append((e, kind, stages))
            fetch.append(delay)
        full = len(hits)
        budget = min(req.ttft_budget_ms or inf, self.target or inf)
        slack = arrival + budget - now

        # Exact isolated suffix estimates at the viable block boundaries.
        def estimate(n):
            return fetch[n] + self.suffix(req.prompt, n * self.width, len(self.paths[req.id]) * self.width)

        n = full
        if full and self.cfg.read_policy != "reuse":
            candidates = [i for i in range(full) if fetch[i + 1] > fetch[i]] + [full]
            feasible = [i for i in candidates if estimate(i) <= slack]
            if self.cfg.read_policy == "deadline" and feasible:
                n = max(feasible)
            else:
                n = min(candidates, key=lambda i: (estimate(i), -i))
        return hits[:n], fetch[n], full, slack

    def lookup(self, req, site, now, arrival=None):
        hits, wait, _, _ = self.choices(req, site, now, now if arrival is None else arrival)
        return hits, now + wait

    def admit(self, job, now):
        site = (job.p, job.pr)
        hits, delay, full, slack = self.choices(job.req, site, now, job.arrival)
        job.history = job.hit = len(hits) * self.width
        job.hit_tiers, job.pinned = Counter(), []
        job.cache_ready = now
        chosen = (
            self.suffix(job.req.prompt, job.hit, len(self.paths[job.req.id]) * self.width)
            if (self.cfg.prefetch_policy == "slack" or self.cfg.read_policy != "reuse")
            else None
        )
        if chosen == inf:
            chosen = None  # Actual launch accounts for shared pages and checks capacity.
        priority = now + slack - (chosen or 0.0) - delay
        deps, pins = set(), []
        for e, kind, stages in hits:
            self.clock += 1
            e.stamp, e.uses = self.clock, e.uses + 1
            e.pins += 1
            job.hit_tiers[kind] += self.width
            self.stats[kind + "_tokens"] += self.width
            before = unfinished(self.pending.get(e, ()))
            if kind == "hbm":
                for task in before:
                    task.deadline = min(task.deadline, priority)
                job.pinned.append(e)
                deps.update(before)
            else:
                pins.append(e)
                action = "peer" if kind == "peer" else "reload"
                deps.update(self.fabric.submit(job, action, e.node, self.size, stages, before, now, priority))
            self.hot[e.node] += 1
        if deps:
            self.readers[job] = (deps, pins)
            job.cache_ready = inf
        self.stats["hit_tokens"] += job.hit
        self.stats["hit_requests"] += int(bool(job.hit))
        skipped = (full - len(hits)) * self.width
        self.stats["recomputed_tokens"] += skipped
        self.decisions[job.req.id] = {
            "available_tokens": full * self.width,
            "recomputed_tokens": skipped,
            "predicted_fetch_ms": delay,
            "suffix_ms": chosen,
            "slack_ms": None if slack == inf else slack,
            "latest_start_ms": None if priority == inf else priority,
        }
        if self.cfg.replicate_after:
            for e, kind, _ in hits:
                if self.hot[e.node] >= self.cfg.replicate_after:
                    self.replicate(e, site, job, now, kind, deps)

    def replicate(self, e, site, job, now, kind, reads):
        if sum(e.node in b and b[e.node].tier == 0 for b in self.sites.values()) >= self.cfg.max_replicas:
            return
        parent = self.tree.parent[e.node]
        for target in self.locations:
            blocks = self.sites[target]
            if e.node in blocks or (isinstance(parent, int) and parent not in blocks):
                continue
            if sum(v.tier == 0 for v in blocks.values()) >= self.limit[0]:
                continue
            copy = Entry(e.node, 0, self.clock, e.cost)
            blocks[e.node] = copy
            # Cold hits first reach the requesting worker, then fan out from its staging pages.
            deps = unfinished(self.pending.get(e, ())) if kind == "hbm" else set(reads)
            (task,) = self.fabric.submit(
                job, "replica", e.node, self.size, [self.peer(site, target)], deps, now
            )
            if kind != "hbm":
                self.held[job].add(task)
            self.pending[copy] = {task}
            e.pins += 1
            self.replicas[task] = e
            self.peaks["hbm"] = max(self.peaks["hbm"], sum(v.tier == 0 for v in blocks.values()))
            self.stats["replica_blocks"] += 1
            return

    def settle(self, now, p_live, d_live):
        for task, e in list(self.replicas.items()):
            if task.end is not None:
                e.pins -= 1
                del self.replicas[task]
        for job, (deps, pins) in list(self.readers.items()):
            if not unfinished(deps):
                job.cache_ready = now
                self.stats["fetch_wait_ms"] += now - job.start
                for e in pins:
                    e.pins -= 1
                del self.readers[job]
        for job, deps in list(self.held.items()):
            if not unfinished(deps):
                if job.ready is not None and job in p_live[job.p]:
                    p_live[job.p].remove(job)
                del self.held[job]
        for job, deps in list(self.returning.items()):
            if not unfinished(deps):
                if job.generated == job.req.output and job in d_live[job.d]:
                    d_live[job.d].remove(job)
                del self.returning[job]

    def install(self, site, e, tier, deps, job, now):
        blocks = self.sites[site]
        deps.update(unfinished(self.pending.pop(e, ())))
        while tier < 3 and not self.limit[tier]:
            tier += 1
        if tier == 3:
            self.stats["evicted_blocks"] += 1
            return deps
        resident = [x for x in blocks.values() if x.tier == tier]
        if len(resident) >= self.limit[tier]:
            candidates = [v for v in resident if not v.pins]
            if not candidates:
                return self.install(site, e, tier + 1, deps, job, now)
            leaves = [
                v
                for v in candidates
                if not any(
                    c in blocks and blocks[c].tier == tier
                    for c in self.tree.children.get(v.node, {}).values()
                )
            ]
            victim = self.victim(leaves or candidates)
            del blocks[victim.node]
            deps = self.install(site, victim, tier + 1, deps, job, now)
        if tier > e.tier:
            deps = self.fabric.submit(
                job, "offload", e.node, self.size, self.stages(site, e.tier, tier), deps, now
            )
        e.tier = tier
        blocks[e.node] = e
        self.pending[e] = set(deps)
        self.peaks[TIERS[tier]] = max(self.peaks[TIERS[tier]], min(len(resident) + 1, self.limit[tier]))
        return deps

    def publish(self, job, now, cost_ms, decoded=False):
        site = (job.p, job.pr)
        blocks = self.sites[site]
        path = self.paths[job.req.id]
        stop = min(len(path), job.history // self.width)
        for i in range(job.published, stop):
            node = path[i]
            if i and path[i - 1] not in blocks:
                self.stats["rejected_blocks"] += stop - i
                break
            deps = set()
            if node in blocks:
                e = blocks[node]
                if (
                    i * self.width >= job.hit
                    or not e.tier
                    or not self.limit[0]
                    or e.pins
                    or unfinished(self.pending.get(e, ()))
                    or sum(x.pins > 0 and x.tier == 0 for x in blocks.values()) >= self.limit[0]
                ):
                    continue
                del blocks[node]
                e.tier = 0
                self.stats["promotions"] += 1
            else:
                before = set(blocks.values()) if len(blocks) >= sum(self.limit) else set()
                if self.reserve(site, node, now) is None:
                    self.stats["rejected_blocks"] += stop - i
                    break
                for old in before - set(blocks.values()):
                    deps.update(unfinished(self.pending.pop(old, ())))
                self.clock += 1
                e = Entry(node, 0, self.clock, cost_ms)
                if decoded and self.fabric.p is not self.fabric.d:
                    info = self.volume(self.fabric.d.plan, job.dr, job.pr)
                    demand = {"fabric": 1.0}
                    for flow in info["flows"]:
                        src = ("write", job.d, flow["src"])
                        dst = ("read", job.p, flow["dst"] - info["target_offset"])
                        fraction = flow["bytes"] / self.size
                        self.fabric.memory(demand, src, fraction)
                        self.fabric.memory(demand, dst, fraction)
                        self.fabric.connect(demand, src, dst, fraction)
                    deps = self.fabric.submit(job, "return", node, self.size, [demand], deps, now)
                if decoded:
                    self.stats["decoded_blocks"] += 1
            deps = self.install(site, e, 0, deps, job, now)
            if deps:
                if decoded:
                    self.returning[job].update(deps)
                else:
                    self.held[job].update(deps)
        job.published = job.history // self.width

    def report(self):
        self.stats.update(self.fabric.stats)
        result = super().report()
        result.update(
            {
                k: self.stats[k]
                for k in (
                    "decoded_blocks",
                    "recomputed_tokens",
                    "replica_blocks",
                    "replica_bytes",
                    "return_bytes",
                    "pd_overlap_ms",
                    "kernel_overlap_ms",
                )
            }
        )
        result.update(link_bytes=dict(self.fabric.bytes), peak_engines=self.fabric.peak)
        return result
