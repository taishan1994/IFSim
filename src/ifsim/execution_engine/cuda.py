"""Optional CUDA submission, stream dependencies and DMA issue queues."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

from ifsim.hardware.core import dimensions


@dataclass(frozen=True)
class CudaConfig:
    arbitration: str = "kernel"
    priority: str = "fair"
    copy_streams: int | None = None
    dma_engines: int | None = None
    cuda_graph: bool = False
    graph_scope: str = "all"
    launch_us: float = 0
    capture_us: float = 0
    replay_us: float = 0
    kernel_trace: bool = False
    cta_schedule: bool = False
    register_unit: int = 256
    shared_unit: int = 256
    attention_threads: int = 128
    attention_registers: int = 96
    sm_preemption: str = "off"
    preempt_op: str = "gate_up"
    preempt_layer: int | None = None
    preempt_phase: str = "all"
    preempt_sms: int = 1
    preempt_at_us: float = 0
    preempt_duration_us: float = 0
    switch_us: float = 0
    graph_pool: str = "off"
    pool_alignment: int = 256
    graph_extra_bytes: int = 0

    def __getattr__(self, name):
        if name == "graph_shapes":
            return ()
        raise AttributeError(name)

    @property
    def schedule_sms(self):
        return self.cta_schedule or self.sm_preemption != "off"

    def __post_init__(self):
        if self.arbitration not in ("round", "kernel"):
            raise ValueError("arbitration must be round or kernel")
        if self.graph_scope not in ("all", "decode"):
            raise ValueError("graph_scope must be all or decode")
        if self.priority not in ("fair", "compute_first", "copy_first"):
            raise ValueError("invalid CUDA resource priority")
        for name in ("copy_streams", "dma_engines"):
            if getattr(self, name) is not None:
                dimensions(**{name: getattr(self, name)})
        for name in ("cuda_graph", "kernel_trace", "cta_schedule"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.graph_pool not in ("off", "private", "shared"):
            raise ValueError("invalid graph pool")
        if type(self.graph_extra_bytes) is not int or self.graph_extra_bytes < 0:
            raise ValueError("graph_extra_bytes must be a nonnegative integer")
        if self.sm_preemption not in ("off", "drain", "suspend"):
            raise ValueError("invalid SM preemption model")
        if self.preempt_phase not in ("all", "prefill", "decode"):
            raise ValueError("preempt_phase must be all, prefill or decode")
        if self.preempt_layer is not None and (
            type(self.preempt_layer) is not int or self.preempt_layer < 0
        ):
            raise ValueError("preempt_layer must be a nonnegative integer")
        if not isinstance(self.preempt_op, str) or not self.preempt_op.strip():
            raise ValueError("expected a nonempty preempt_op")
        for name in (
            "register_unit",
            "shared_unit",
            "attention_threads",
            "attention_registers",
            "preempt_sms",
            "pool_alignment",
        ):
            dimensions(**{name: getattr(self, name)})
        for value in (
            self.launch_us,
            self.capture_us,
            self.replay_us,
            self.preempt_at_us,
            self.preempt_duration_us,
            self.switch_us,
        ):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("CUDA overheads must be finite and nonnegative")
        if self.sm_preemption != "off" and not self.preempt_duration_us:
            raise ValueError("set a positive preempt_duration_us for SM preemption")
        if self.kernel_trace and self.arbitration != "kernel":
            raise ValueError("kernel_trace requires kernel arbitration")


def as_cuda_config(value):
    """Build a config while keeping the legacy CudaConfig signature stable."""
    if isinstance(value, CudaConfig):
        return value
    data = dict(value or {})
    shapes = data.pop("graph_shapes", data.pop("captured_shapes", ()))
    if not isinstance(shapes, (tuple, list)):
        raise ValueError("graph_shapes must be a sequence")
    cfg = CudaConfig(**data)
    object.__setattr__(cfg, "graph_shapes", tuple(shapes))
    return cfg


class Kernel(NamedTuple):
    name: str
    ms: float
    hbm: float
    local: float
    remote: float
    shape: tuple
    cta: dict | None = None


class Program:
    """Store one priced template per layer type, expand in actual model order."""

    def __init__(self):
        self.blocks = defaultdict(list)
        self.key = "input"
        self.demands = {}
        self.rings = {}
        self.exchanges = {}
        self.cache = None
        self.routes = []
        self.capture_hidden = False
        self.settled = self.breakdown = None

    def add(
        self, name, ms, hbm=0, local=0, remote=0, shape=(), cta=None, exchange=None
    ):
        if (
            ms > 0
            or self.capture_hidden
            and (exchange or name == "cp_ring_kv" and (local or remote))
        ):
            kernel = Kernel(name, ms, hbm, local, remote, shape, cta)
            self.blocks[self.key].append(kernel)
            if exchange:
                self.exchanges[id(kernel)] = exchange

    def expand(self, keys, pp, depths=None):
        if self.settled is not None:
            return self.settled
        sequence = [(0, -1, op) for op in self.blocks["input"]]
        index = 0
        for stage in range(pp):
            depth = (
                depths[stage]
                if depths is not None
                else len(keys) // pp + int(stage < len(keys) % pp)
            )
            for _ in range(depth):
                sequence.extend((stage, index, op) for op in self.blocks[keys[index]])
                index += 1
            if stage + 1 < pp:
                sequence.extend(
                    (stage, index - 1, op) for op in self.blocks["pipeline"]
                )
        sequence.extend((pp - 1, index, op) for op in self.blocks["head"])
        return sequence


def ordered(ops):
    """packed_layer appends lane-local ops for accounting. Restore dependencies."""
    order = (
        "index_score",
        "index_topk",
        "cache_store",
        "latent_read",
        "kv_up",
        "absorb_q",
        "mla_prefill",
        "mla_decode",
        "expand_v",
        "attention",
        "conv1d",
        "gdn_gate",
        "qk_l2",
        "delta_chunk",
        "delta_step",
    )
    local = [op for op in ops if op.name in order]
    rest = [op for op in ops if op.name not in order]
    pos = next(
        i
        for i, op in enumerate(rest)
        if op.name in ("gated_norm", "sigmoid_mul", "out")
    )
    return rest[:pos] + sorted(local, key=lambda op: order.index(op.name)) + rest[pos:]


def signature(program, batch):
    # Metadata pointers and history values can change. A different launch
    # topology or projection shape requires a new graph.
    return batch, tuple(
        (op.name, op.shape, op.cta["tile_signature"])
        if op.cta and "tile_signature" in op.cta
        else (op.name, op.shape)
        for _, _, op in program
    )


def submission(cfg, count, cold, decode, weight=1):
    graph = cfg.cuda_graph and (cfg.graph_scope == "all" or decode)
    capture = cfg.capture_us / weight if graph and cold else 0
    submit = cfg.replay_us if graph else count * cfg.launch_us
    return dict(
        kernels=count,
        captured=bool(graph and cold),
        mode="graph" if graph else "eager",
        capture_ms=capture / 1000,
        submit_ms=submit / 1000,
        overhead_ms=(capture + submit) / 1000,
    )


def price_round(cfg, cost, parts, seen):
    program = cost["_program"]
    batch = tuple(
        tuple((x.query, x.decode, x.emit) for x in lanes) for lanes, _, _ in parts
    )
    if "cp_layout" in cost:
        batch = (cost["cp_layout"], batch)
    key = signature(program, batch) if cfg.cuda_graph else None
    decode = all(x.decode for lanes, _, _ in parts for x in lanes)
    bill = submission(cfg, len(program), key not in seen, decode)
    cost["cuda"] = bill
    cost["_graph_key"] = key if bill["mode"] == "graph" else None
    cost["ms"] += bill["overhead_ms"]
    cost["ops_ms"]["cuda_submit"] = bill["overhead_ms"]
    return cost


def commands(cost, cfg):
    """Compute and collective streams synchronize at model dependencies."""
    if cost.get("reshard"):
        yield -1, -1, "copy", Kernel("kv_reshard", cost["reshard"]["ms"], 0, 0, 0, ())
    if cost["ops_ms"].get("kv_migration"):
        yield (
            -1,
            -1,
            "copy",
            Kernel("ep_copy", cost["ops_ms"]["kv_migration"], 0, 0, 0, ()),
        )
    graph = cost["cuda"]["mode"] == "graph"
    if graph and cost["cuda"]["overhead_ms"]:
        yield (
            -1,
            -1,
            "host",
            Kernel("graph_submit", cost["cuda"]["overhead_ms"], 0, 0, 0, ()),
        )
    for stage, layer, op in cost["_program"]:
        if not graph and cfg.launch_us:
            yield (
                stage,
                layer,
                "host",
                Kernel("launch", cfg.launch_us / 1000, 0, 0, 0, ()),
            )
        yield stage, layer, "comm" if op.local or op.remote else "compute", op


def record(cost, cfg, stage, layer, stream, op, start, end, stall):
    if cfg.kernel_trace:
        cost.setdefault("stream_trace", []).append(
            dict(
                stage=stage,
                layer=layer,
                stream=stream,
                op=op.name,
                start_ms=start,
                end_ms=end,
                isolated_ms=op.ms,
                stall_ms=stall,
                **({"cta": op.cta} if op.cta else {}),
            )
        )
    if stall:
        waits = cost["cuda"].setdefault("stall_by_op_ms", {})
        waits[op.name] = waits.get(op.name, 0) + stall


class CopyQueues:
    """FIFO per source stream, atomic endpoint reservations, oldest ready first."""

    def __init__(self, cfg):
        self.streams = cfg.copy_streams if cfg else None
        self.engines = cfg.dma_engines if cfg else None
        self.count = Counter()
        self.peak = 0

    def forecast(self, e, flights):
        """Estimate earliest issue with current FIFO predecessors at isolated rates."""
        if not flights or not (self.engines or self.streams):
            return 0.0, flights
        streams = Counter()
        slots = defaultdict(
            lambda: [0.0] * min(self.engines or len(flights) + 1, len(flights) + 1)
        )
        ends = []
        for flight in flights:
            prior = flight.event
            src = prior["source_dp"], prior["source"]
            dst = prior["destination_dp"], prior["destination"]
            key = src, prior["copy_stream"]
            a, b = slots[src], slots[dst]
            start = max(streams[key], min(a), min(b))
            end = start + flight.remaining + sum(x[1] for x in flight.phases[1:])
            a[a.index(min(a))] = b[b.index(min(b))] = streams[key] = end
            ends.append(end)
        src = e["source_dp"], e["source"]
        dst = e["destination_dp"], e["destination"]
        wait = max(min(slots[src]), min(slots[dst]))
        if self.streams:
            wait = max(wait, streams[src, self.count[src] % self.streams])
        return wait, [f for f, end in zip(flights, ends) if end > wait]

    def enqueue(self, e):
        src = (e["source_dp"], e["source"])
        index = self.count[src]
        self.count[src] += 1
        e.update(
            copy_stream=index % self.streams if self.streams else index,
            stream_wait_ms=0.0,
            engine_wait_ms=0.0,
            dma_start_ms=None,
        )

    def issue(self, flights, now):
        occupied = defaultdict(set)
        streams = set()
        ready = []
        for f in flights:
            e = f.event
            if e["dma_start_ms"] is not None:
                for side in ("source", "destination"):
                    occupied[e[side + "_dp"], e[side]].add(e[side + "_engine"])
        for f in flights:
            e = f.event
            src = e["source_dp"], e["source"]
            dst = e["destination_dp"], e["destination"]
            stream = src, e["copy_stream"]
            if stream in streams:
                f.wait = "stream_wait_ms"
                continue
            streams.add(stream)
            if e["dma_start_ms"] is None:
                limit = self.engines or len(flights)
                if max(len(occupied[src]), len(occupied[dst])) >= limit:
                    f.wait = "engine_wait_ms"
                    continue
                for side, endpoint in (("source", src), ("destination", dst)):
                    slot = next(i for i in range(limit) if i not in occupied[endpoint])
                    occupied[endpoint].add(slot)
                    e[side + "_engine"] = slot
                e["dma_start_ms"] = now
            f.wait = None
            ready.append(f)
        self.peak = max(self.peak, len(ready))
        return ready
