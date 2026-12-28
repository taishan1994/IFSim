"""Topology-aware prefix reuse, turn dependencies and speculative copies."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import ceil, inf

from ifsim.serving.continuous import Lane
from ifsim.serving.prefix_cache import TIERS, Entry, PrefixStore
from ifsim.distributed.reshard import reshard_kv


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
                    req.token_ids + req.generated_ids[:-1], self.layout.key(req.cache_namespace)
                )
        for rank in range(self.ep):
            info = self.volume(f.p.plan, 0, rank)
            weights = Counter()
            for flow in info["flows"]:
                weights[flow["dst"] - info["target_offset"]] += flow["bytes"] / self.size
            self.weights[rank] = weights
        self.suffix = lru_cache(maxsize=2048)(self._suffix)
        self.future = Counter()
        self.online = "online" in (cfg.policy, cfg.prefetch_policy)
        self.history = {}
        self.observed = 0
        self.warming = {}
        if cfg.policy == "future" or cfg.prefetch_policy == "future":
            for r in trace:
                self.future.update(self.usable(r))

    def usable(self, r):
        return self.paths[r.id][: (r.prompt - 1) // self.width]

    def benefit(self, entry):
        if self.online:
            return self.probability(entry.node) * self.cfg.history_horizon * entry.cost
        # Offline upper bound: avoid one block of recompute per remaining reference.
        return self.future[entry.node] * entry.cost

    def probability(self, node):
        score, last = self.history.get(node, (0.0, 0))
        return score * (1 - self.cfg.history_alpha) ** (self.observed - last)

    def victim(self, entries):
        if self.cfg.policy in ("future", "online"):
            return min(entries, key=lambda e: (self.benefit(e), e.stamp))
        return super().victim(entries)

    def prefetch_turn(self, job, now, parent=None):
        """Spend known tool slack warming one site's contiguous prefix before admission."""
        if not self.limit[0]:
            return
        if self.online:
            # Only the observed parent prefix and declared post-tool think time are known.
            path = self.usable(parent)
            window = job.req.think_ms
        else:
            path = self.usable(job.req)
            window = job.arrival - now

        def matches(site):
            blocks = self.sites[site]
            return next((i for i, n in enumerate(path) if n not in blocks), len(path))

        if not self.locations:
            return
        site = max(self.locations, key=matches)
        blocks = self.sites[site]
        for node in path[: matches(site)]:
            e = blocks[node]
            if not e.tier:
                continue
            if e.pins:
                break
            stages = self.stages(site, e.tier, 0)
            prior = unfinished(self.pending.get(e, ()))
            delay = self.fabric.estimate(self.fabric.forecast(now), 0.0, prior, stages, self.size)
            # Hide at most the remaining tool interval. Do not warm a net loss.
            gain = self.benefit(e) - max(0.0, delay - window)
            if gain <= 0:
                break
            hot = [v for v in blocks.values() if not v.tier]
            victim = None
            if len(hot) >= self.limit[0]:
                candidates = [
                    v
                    for v in hot
                    if not v.pins and v.node not in path and not unfinished(self.pending.get(v, ()))
                ]
                if not candidates:
                    break
                victim = min(candidates, key=lambda v: (self.benefit(v), v.stamp))
                delay = self.fabric.estimate(
                    self.fabric.forecast(now), delay, (), self.stages(site, 0, e.tier), self.size
                )
                gain = self.benefit(e) - max(0.0, delay - window)
                if self.benefit(victim) >= gain:
                    break
            tier = e.tier
            ready = self.fabric.submit(
                job, "prefetch", node, self.size, stages, prior, now, now + window - delay
            )
            e.tier = 0
            e.pins += 1
            self.pending[e] = ready
            self.warming[e] = ready
            self.stats["prefetch_blocks"] += 1
            self.stats["prefetch_gain_ms"] += gain - (self.benefit(victim) if victim else 0)
            self.peaks["hbm"] = max(self.peaks["hbm"], len(hot) + int(victim is None))
            if victim:
                # Stage the fetched block, write the displaced block to its old slot,
                # then expose the hot block. Both entries stay pinned through the swap.
                done = self.fabric.submit(
                    job,
                    "offload",
                    victim.node,
                    self.size,
                    self.stages(site, 0, tier),
                    ready,
                    now,
                    now + window - delay,
                )
                victim.tier = tier
                victim.pins += 1
                self.pending[victim] = self.pending[e] = done
                self.warming[victim] = self.warming[e] = done

    def volume(self, source, sr, dr):
        return reshard_kv(
            self.model,
            source,
            self.fabric.p.plan,
            self.width,
            custom=self.custom,
            kv_dtype=self.options.get("kv_dtype", "bf16"),
            kv_group_size=self.options.get("kv_group_size"),
            routes=[(sr, dr, 1)],
        )

    def _suffix(self, length, start, known):
        p = self.fabric.p
        span = self.options.get("block", 1) * p.plan.kv_ranks
        pages = ceil(min(length, self.model.window or length) / span)
        copy = (2*self.state_local/(p.hbm_gbs*1e6) if self.layout.capture and any(self.limit) else 0.)
        total = copy if start else 0.
        while start < length:
            q = min(length - start, self.cap)
            if self.state and any(self.limit) and start < known:
                q = min(q, self.width - start % self.width)
            lane = Lane("forecast", start, q, False, start + q == length, 0)
            bill = p.evaluate([([lane], pages, 0)] + [([], 0, 0)] * (self.ep - 1), 1, p.algorithm)
            if bill is None:
                return inf
            total += bill["ms"]
            start += q
            if start <= known and not start % self.width:
                total += copy
        return total

    def stages(self, site, a, b):
        levels = range(a + 1, b + 1) if a < b else range(a, b, -1)
        return [self.fabric.host(site, self.weights[site[1]], level, "offload" if a < b else "prefetch") for level in levels]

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
                if origin not in self.locations:
                    continue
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
            if self.layout.capture:
                candidates = list(range(full+1))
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
        if self.online:
            self.observed += 1
            for node in self.usable(job.req):
                self.history[node] = (self.probability(node) + self.cfg.history_alpha, self.observed)
        if self.future:
            self.future.subtract(self.usable(job.req))
        site = (job.p, job.pr)
        hits, delay, full, slack = self.choices(job.req, site, now, job.arrival)
        job.history = job.hit = len(hits) * self.width
        job.hit_tiers, job.pinned = Counter(), []
        job.cache_ready = now
        chosen = (
            self.suffix(job.req.prompt, job.hit, len(self.paths[job.req.id]) * self.width)
            if (self.cfg.prefetch_policy in ("slack", "future", "online") or self.cfg.read_policy != "reuse")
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
        if self.layout.capture and self.cfg.read_policy != "reuse":
            known = len(self.paths[job.req.id]) * self.width
            self.decisions[job.req.id].update(
                cold_ms=self.suffix(job.req.prompt, 0, known),
                chosen_ms=delay+chosen, restored_tokens=job.hit)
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
        for e, deps in list(self.warming.items()):
            if not unfinished(deps):
                e.pins -= 1
                del self.warming[e]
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
                incoming = (
                    Entry(node, 0, self.clock + 1, cost_ms)
                    if self.cfg.policy in ("future", "online")
                    else None
                )
                if self.reserve(site, node, now, incoming) is None:
                    self.stats["rejected_blocks"] += stop - i
                    break
                for old in before - set(blocks.values()):
                    deps.update(unfinished(self.pending.pop(old, ())))
                self.clock += 1
                e = Entry(node, 0, self.clock, cost_ms)
                if decoded and not job.local and self.fabric.p is not self.fabric.d:
                    info = self.volume(self.fabric.d.plan, job.dr, job.pr)
                    demand = {"fabric": 1.0}
                    for flow in info["flows"]:
                        src = ("write", job.d, flow["src"])
                        dst = ("read", job.p, flow["dst"] - info["target_offset"])
                        fraction = flow["bytes"] / self.size
                        self.fabric.memory(demand, src, fraction)
                        self.fabric.memory(demand, dst, fraction)
                        self.fabric.connect(demand, src, dst, fraction)
                        from ifsim.distributed.paths import demand as extend
                        extend(self.fabric.p.network, "return", job.d*self.fabric.d.plan.cards + src[2],
                               job.p*self.fabric.p.plan.cards + dst[2], fraction, demand, self.fabric.cap)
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
        if self.online:
            result.update(history_requests=self.observed, history_blocks=len(self.history))
        result.update(
            {
                k: self.stats[k]
                for k in (
                    "decoded_blocks",
                    "prefetch_blocks",
                    "prefetch_bytes",
                    "prefetch_gain_ms",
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
