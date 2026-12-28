"""Block radix index and deterministic, finite prefix stores for event replay."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import isfinite

from ifsim.hardware.core import dimensions, positive
from ifsim.distributed.cache_fabric import CacheTopology
from ifsim.distributed.reshard import reshard_kv
from ifsim.serving.schedule import Incompatible


@dataclass(frozen=True)
class PrefixCacheConfig:
    block_tokens: int = 16
    hbm_bytes: int = 0                   # reserved per GPU
    dram_bytes: int = 0                  # aggregate per replica/EP lane
    nvme_bytes: int = 0
    dram_gbs: float = 32.
    nvme_gbs: float = 7.
    peer_gbs: float = 50.
    startup_us: float = 0.
    policy: str = "lru"
    sharing: bool = True
    prefetch: bool = True
    shared_tokens: int = 0
    route_policy: str = "cache_aware"
    trace: bool = False
    topology: CacheTopology | None = None
    read_policy: str = "reuse"
    prefetch_policy: str = "fifo"
    replicate_after: int | None = None
    max_replicas: int = 2
    gpu_hourly: float = 0.
    history_alpha: float = 0.25
    history_horizon: int = 8

    def __post_init__(self):
        dimensions(block_tokens=self.block_tokens, max_replicas=self.max_replicas)
        if isinstance(self.topology, dict):
            object.__setattr__(self, "topology", CacheTopology(**self.topology))
        if self.topology is not None and not isinstance(self.topology, CacheTopology):
            raise ValueError("invalid cache topology")
        if self.replicate_after is not None:
            dimensions(replicate_after=self.replicate_after)
            if not self.sharing:
                raise ValueError("replication requires sharing")
        if self.read_policy not in ("reuse", "fastest", "deadline") or self.prefetch_policy not in ("fifo", "slack", "future", "online"):
            raise ValueError("invalid cache schedule")
        if self.topology is None and (self.policy in ("online","future") or self.replicate_after or self.read_policy != "reuse"
                                      or self.prefetch_policy != "fifo"):
            raise ValueError("joint cache policies require topology")
        for n in (self.hbm_bytes, self.dram_bytes, self.nvme_bytes, self.shared_tokens):
            if type(n) is not int or n < 0:
                raise ValueError("cache sizes and shared_tokens must be nonnegative integers")
        positive(dram_gbs=self.dram_gbs, nvme_gbs=self.nvme_gbs, peer_gbs=self.peer_gbs)
        if not isfinite(self.startup_us) or self.startup_us < 0:
            raise ValueError("invalid cache startup")
        if self.route_policy not in ("least_loaded", "round_robin", "cache_aware"):
            raise ValueError("invalid single-pool cache route policy")
        dimensions(history_horizon=self.history_horizon)
        if not 0 < self.history_alpha <= 1:
            raise ValueError("invalid history_alpha")
        if {self.policy,self.prefetch_policy} == {"online","future"}:
            raise ValueError("online and offline lookahead cannot be combined")
        if self.prefetch_policy in ("online","future") and not self.prefetch:
            raise ValueError("future prefetch requires prefetch=True")
        if not isfinite(self.gpu_hourly) or self.gpu_hourly < 0:
            raise ValueError("invalid GPU hourly cost")
        if self.policy not in ("lru", "lfu", "cost", "future","online"):
            raise ValueError("cache policy must be lru, lfu, cost, online or future")
        if any(type(flag) is not bool for flag in (self.sharing, self.prefetch, self.trace)):
            raise ValueError("cache flags must be boolean")


class RadixTree:
    """One edge per full token block. Parent identity prevents suffix aliasing."""
    def __init__(self, width):
        dimensions(width=width)
        self.width = width
        self.children = defaultdict(dict)
        self.depth = {}
        self.parent = {}

    def path(self, tokens, namespace="default"):
        parent = namespace
        path = []
        for start in range(0, len(tokens)-self.width+1, self.width):
            edge = tuple(tokens[start:start+self.width])
            children = self.children[parent]
            if edge not in children:
                children[edge] = len(self.depth)+1
                self.depth[children[edge]] = len(path)+1
                self.parent[children[edge]] = parent
            parent = children[edge]
            path.append(parent)
        return tuple(path)


@dataclass(eq=False)
class Entry:
    node: int
    tier: int
    stamp: int
    cost: float
    uses: int = 1
    pins: int = 0
    ready: float = 0.
    reading: float = 0.


TIERS = ("hbm", "dram", "nvme")


class PrefixStore:
    def __init__(self, cfg, model, plan, device, options, trace, timeline):
        self.cfg = cfg
        self.width = cfg.block_tokens
        span = options.get("block", 1)*plan.kv_ranks
        if self.width % span or self.width > model.context:
            raise Incompatible("cache block_tokens must align with the physical KV page span and fit context")
        if model.window and self.width > model.window:
            raise Incompatible("cache block exceeds sliding window")
        from ifsim.model.architecture import serving_layers
        from .snapshots import Layout
        self.custom = serving_layers(model,plan,options)
        recurrent = any(tag=="linear_attention" for _,tag in self.custom) if self.custom else model.gdn_layers
        self.layout = Layout(span, self.width, recurrent)
        self.width = self.layout.width
        if self.width > min(model.context, model.window or model.context):
            raise Incompatible("snapshot extent exceeds cacheable context")
        volume = reshard_kv(model, plan, plan, self.width, device=device, custom=self.custom,
                            kv_dtype=options.get("kv_dtype", "bf16"),
                            kv_group_size=options.get("kv_group_size"), routes=[(0, 0, 1)])
        self.size, self.local = volume["bytes"], volume["max_receive_bytes"]
        self.state = volume["state_bytes"]
        self.state_local = self.state // (plan.tp * plan.prefill_ranks)
        self.limit = (cfg.hbm_bytes//self.local, cfg.dram_bytes//self.size, cfg.nvme_bytes//self.size)
        self.tree = RadixTree(self.width)
        self.paths = {}
        self.timeline = timeline
        self.clock = 0
        self.sites = defaultdict(dict)
        self.ports = {}
        self.stats = Counter()
        self.peaks = Counter()
        self.total = sum(r.prompt for r in trace)
        for req in trace:
            if req.token_ids is not None and cfg.shared_tokens:
                raise ValueError("choose explicit token_ids or synthetic shared_tokens")
            if cfg.shared_tokens > req.prompt:
                raise ValueError("shared_tokens exceeds a prompt length")
            tokens = req.token_ids if req.token_ids is not None else range(cfg.shared_tokens)
            self.paths[req.id] = self.tree.path(tokens, self.layout.key(req.cache_namespace))

    def move(self, ports, src, dst, begin, action, node, request):
        # One FIFO per lane and medium. NVMe uses a sequential host staging hop.
        links = []
        if action == "peer":
            links.append((("peer",), self.cfg.peer_gbs))
        else:
            site = src[0]
            for level in (range(src[1]+1, dst[1]+1) if src[1] < dst[1]
                          else range(src[1], dst[1], -1)):
                links.append(((site, level), self.cfg.dram_gbs if level == 1 else self.cfg.nvme_gbs))
        t = begin
        for port, rate in links:
            start = max(t, ports.get(port, 0.))
            t = start+self.cfg.startup_us/1000+self.size/(rate*1e6)
            ports[port] = t
            if ports is self.ports:
                self.stats[action+"_bytes"] += self.size
                self.stats[action+"_ms"] += t-start
                if self.timeline is not None:
                    self.timeline.append(dict(kind="cache_"+action, id=request, node=node, src=src, dst=dst,
                                              port=port, start_ms=start, end_ms=t, bytes=self.size))
        return t

    def lookup(self, req, site, now):
        # Dry-run queue reservations so probing candidate routes cannot mutate the cache.
        ports = self.ports.copy()
        path = self.paths[req.id][:(req.prompt-1)//self.width]
        result, ready = [], now
        for node in path:
            choices = []
            for origin, blocks in self.sites.items():
                e = blocks.get(node)
                if not e or (origin != site and (not self.cfg.sharing or e.tier)):
                    continue
                kind = TIERS[e.tier] if origin == site else "peer"
                candidate = ports.copy()
                end = max(now, e.ready)
                if kind != "hbm":
                    end = self.move(candidate, (origin, e.tier), (site, 0), end,
                                    "peer" if kind == "peer" else "reload", node, req.id)
                choices.append((end, kind, origin, e, candidate))
            if not choices:
                break
            end, kind, origin, e, ports = min(choices, key=lambda x: (x[0], x[1] != "hbm"))
            result.append((origin, e, kind))
            ready = max(ready, end)
        return result, ready

    def admit(self, job, now):
        site = (job.p, job.pr)
        hits, ready = self.lookup(job.req, site, now)
        job.cache_ready = ready
        job.history = job.hit = len(hits)*self.width
        job.pinned = []
        job.hit_tiers = Counter()
        for origin, e, kind in hits:
            self.clock += 1
            e.uses += 1
            e.stamp = self.clock
            job.hit_tiers[kind] += self.width
            self.stats[kind+"_tokens"] += self.width
            if kind == "hbm":
                e.pins += 1
                job.pinned.append(e)
            else:
                done = self.move(self.ports, (origin, e.tier), (site, 0), max(now, e.ready),
                                 "peer" if kind == "peer" else "reload", e.node, job.req.id)
                e.reading = max(e.reading, done)
        self.stats["hit_tokens"] += job.hit
        self.stats["hit_requests"] += int(bool(job.hit))
        self.stats["fetch_wait_ms"] += ready-now

    def victim(self, entries):
        def key(e):
            if self.cfg.policy == "cost":
                return e.cost*e.uses, e.stamp
            return (e.uses if self.cfg.policy == "lfu" else 0), e.stamp
        return min(entries, key=key)

    def place(self, site, e, tier, begin, request):
        blocks = self.sites[site]
        while tier < 3 and not self.limit[tier]:
            tier += 1
        if tier == 3:
            self.stats["evicted_blocks"] += 1
            return begin
        resident = [v for v in blocks.values() if v.tier == tier]
        if len(resident) >= self.limit[tier]:
            candidates = [v for v in resident if not v.pins]
            if not candidates:
                return self.place(site, e, tier+1, begin, request)
            # Keep parents where possible. A missing parent always stops a lookup.
            leaves = [v for v in candidates if not any(
                child in blocks and blocks[child].tier == tier
                for child in self.tree.children.get(v.node, {}).values())]
            victim = self.victim(leaves or candidates)
            del blocks[victim.node]
            begin = self.place(site, victim, tier+1, max(begin, victim.ready, victim.reading), request)
        if tier:
            begin = self.move(self.ports, (site, e.tier), (site, tier), begin, "offload", e.node, request)
        e.tier, e.ready = tier, begin
        blocks[e.node] = e
        self.peaks[TIERS[tier]] = max(self.peaks[TIERS[tier]], min(len(resident)+1, self.limit[tier]))
        return begin

    def reserve(self, site, node, now, incoming=None):
        """Make space without cutting the only stored path to another block."""
        blocks = self.sites[site]
        if len(blocks) < sum(self.limit):
            return now
        parent = self.tree.parent[node]
        candidates = [e for e in blocks.values() if not e.pins and e.node != parent
                      and not any(c in blocks for c in self.tree.children.get(e.node, {}).values())]
        if not candidates:
            return None
        v = self.victim(candidates)
        if incoming is not None and self.victim([v, incoming]) is incoming:
            return None
        self.stats["evicted_blocks"] += 1
        del blocks[v.node]
        self.stats["victims_"+TIERS[v.tier]] += 1
        if self.timeline is not None:
            self.timeline.append(dict(kind="cache_evict", site=site, node=v.node,
                                      tier=TIERS[v.tier], policy=self.cfg.policy, start_ms=now))
        return max(now, v.reading, v.ready)

    def publish(self, job, now, cost_ms):
        site = (job.p, job.pr)
        path = self.paths[job.req.id]
        # Completed blocks only. The active request keeps its own suffix pages.
        stop = min(len(path), job.history//self.width)
        for i in range(job.published, stop):
            node = path[i]
            blocks = self.sites[site]
            if node in blocks:
                e = blocks[node]
                if (i*self.width >= job.hit or not e.tier or not self.limit[0]
                        or e.reading > now+1e-10 or e.ready > now+1e-10
                        or len(job.pinned) >= self.limit[0]):
                    continue
                if sum(x.pins > 0 for x in blocks.values()) >= self.limit[0]:
                    continue
                del blocks[node]
                self.stats["promotions"] += 1
                e.tier = 0
                begin = now
            else:
                begin = None if i and path[i-1] not in blocks else self.reserve(site, node, now)
                if begin is None:
                    self.stats["rejected_blocks"] += stop-i
                    break
                self.clock += 1
                e = Entry(node, 0, self.clock, cost_ms)
            job.write_end = max(job.write_end, self.place(site, e, 0, begin, job.req.id))
        job.published = job.history//self.width

    def report(self):
        return dict(config=asdict(self.cfg), **({"layout": dict(self.layout.report(), state_bytes=self.state,
                    kv_bytes=self.size-self.state, save_bytes=self.stats["snapshot_save_bytes"],
                    restore_bytes=self.stats["snapshot_restore_bytes"],
                    active_pins=sum(e.pins for site in self.sites.values() for e in site.values()))}
                    if self.layout.cfg else {}), block_bytes=self.size, per_gpu_block_bytes=self.local,
                    capacity_blocks=dict(zip(TIERS, self.limit)), peak_blocks=dict(self.peaks),
                    radix_nodes=len(self.tree.depth), prompt_tokens=self.total,
                    hit_rate=self.stats["hit_tokens"]/self.total,
                    request_hit_rate=self.stats["hit_requests"]/len(self.paths),
                    computed_tokens=self.total-self.stats["hit_tokens"],
                    **{key: self.stats[key] for key in (
                        "hit_tokens", "hit_requests", "hbm_tokens", "dram_tokens", "nvme_tokens",
                        "peer_tokens", "evicted_blocks", "rejected_blocks", "offload_bytes", "offload_ms",
                        "reload_bytes", "reload_ms", "peer_bytes", "peer_ms", "fetch_wait_ms", "overlap_request_ms", "promotions")})


def search_cache(prefix_cache, cache_configs, min_cache_hit_rate, max_cache_hbm_bytes, objective, **options):
    from ifsim.serving.pd import search_pd
    from ifsim.serving.stochastic import AgentConfig
    tasks = objective in ("task_goodput", "task_cost", "task_latency", "task_concurrency")
    args = options["kwargs"] = dict(options["kwargs"])
    sweep = args.pop("task_concurrencies", None)
    tail = args.pop("task_tail_bound", "estimate")
    agent = args.get("agent")
    if isinstance(agent,dict):
        agent = AgentConfig(**agent)
    if agent is not None and (not tasks or not isinstance(agent, AgentConfig)):
        raise ValueError("agent search requires a task objective and AgentConfig")
    if (objective=="task_concurrency" or sweep is not None) and agent is None:
        raise ValueError("task concurrency requires agent")
    if tail not in ("estimate", "upper95") or (tail == "upper95" and
            (agent is None or len(agent.seeds)<2 or agent.bootstrap_samples<40)):
        raise ValueError("upper95 requires multiple Agent seeds and at least 40 bootstrap samples")
    if sweep is not None and not sweep:
        raise ValueError("empty task concurrency sweep")
    for c in sweep or ():
        dimensions(concurrency=c)
    variants = [replace(agent, concurrency=c) for c in dict.fromkeys(sweep)] if sweep else [agent]
    limits = {k: args.pop(k, None) for k in ("max_task_ms", "max_cost_per_task", "min_task_goodput",
                                              "max_task_p95_ms", "max_task_p99_ms","min_task_success")}
    if limits["min_task_success"] is not None and limits["min_task_success"]>1:
        raise ValueError("invalid success target")
    for value in limits.values():
        if value is not None:
            positive(limit=value)
            if not tasks:
                raise ValueError("task bounds require a task objective")
    if not tasks and objective not in ("throughput", "latency", "goodput"):
        raise ValueError("unknown cache search objective")
    if min_cache_hit_rate is not None and not 0 <= min_cache_hit_rate <= 1:
        raise ValueError("min_cache_hit_rate must be between zero and one")
    if max_cache_hbm_bytes is not None and (type(max_cache_hbm_bytes) is not int or max_cache_hbm_bytes < 0):
        raise ValueError("max_cache_hbm_bytes must be a nonnegative integer")
    if cache_configs is not None and (prefix_cache is not None or not cache_configs):
        raise ValueError("choose a fixed prefix_cache or nonempty cache_configs")
    configs = [PrefixCacheConfig(**x) if isinstance(x, dict) else x
               for x in (cache_configs or [prefix_cache])]
    if not all(isinstance(c, PrefixCacheConfig) for c in configs):
        raise ValueError("expected PrefixCacheConfig candidates")
    if tasks and any(not c.topology for c in configs):
        raise ValueError("task search requires topology")
    if len({c.shared_tokens for c in configs}) > 1:
        raise ValueError("compare cache candidates on the same prefix workload")
    rows = []
    for cfg, variant in product(dict.fromkeys(configs), variants):
        if variant is not None:
            args["agent"] = variant
        if max_cache_hbm_bytes is not None and cfg.hbm_bytes > max_cache_hbm_bytes:
            continue
        for r in search_pd(prefix_cache=cfg, objective=objective, **options):
            m = r.metrics.get("monte_carlo",r.metrics)
            if tasks:
                if (objective == "task_cost" or limits["max_cost_per_task"]) and not r.metrics["hourly_cost"]:
                    raise ValueError("task cost search requires GPU pricing")
                p95, p99 = (m["ci95"][q+"_ms"][1] if tail == "upper95" else m["task_latency_ms"][q]
                            for q in ("p95","p99"))
                r.metrics["search_options"].update(task_tail_bound=tail,checked_p95_ms=p95,checked_p99_ms=p99)
                if (limits["max_task_p95_ms"] and p95>limits["max_task_p95_ms"]
                        or limits["max_task_p99_ms"] and p99>limits["max_task_p99_ms"]
                        or m["good_tasks"]/m["task_count"] < (limits["min_task_success"] or 0)
                        or limits["max_task_ms"] and m["task_latency_ms"]["max"] > limits["max_task_ms"]
                        or limits["max_cost_per_task"] and m["cost_per_good_task"] > limits["max_cost_per_task"]
                        or m["task_goodput_rps"] < (limits["min_task_goodput"] or 0)):
                    continue
            if m.get("hit_rate",r.metrics["prefix_cache"]["hit_rate"]) >= (min_cache_hit_rate or 0):
                rows.append(r)

    def rank(r):
        if tasks:
            m = r.metrics.get("monte_carlo",r.metrics)
            rate, cost, latency = -m["task_goodput_rps"], m["cost_per_good_task"], m["task_latency_ms"]["p95"]
            if objective == "task_concurrency":
                return -m["concurrency"],rate,cost,latency
            if objective == "task_cost":
                return cost, rate, latency
            if objective == "task_latency":
                return latency, rate, cost
            return rate, cost, latency
        if objective == "latency":
            return r.metrics["latency_ms"]["mean"], -r.output_tps
        if objective == "goodput":
            return (-r.metrics["goodput_tps"], r.metrics["hourly_cost"], r.cards,
                    r.metrics["prefix_cache"]["config"]["hbm_bytes"], r.ttft_ms)
        return -r.output_tps, r.ttft_ms
    return sorted(rows, key=rank)
