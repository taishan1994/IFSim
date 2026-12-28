"""One isolated pricing policy for a complete prediction or candidate search.

The wrapper consumes the optional keyword before the legacy signature is bound.
Only immutable assumptions cross nested calls. Every phase owns its own clock.
"""

from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
from math import isfinite
from ifsim.hardware.core import dimensions


def nonnegative(**values):
    for name, value in values.items():
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


def section(cfg, name, kind, automatic):
    value = getattr(cfg, name)
    if value is None:
        value = automatic
    if value is True:
        value = kind()
    elif value is False:
        value = None
    elif isinstance(value, dict):
        value = kind(**value)
    elif not isinstance(value, kind):
        raise ValueError(f"{name} requires a boolean or mapping")
    object.__setattr__(cfg, name, value)


@dataclass(frozen=True)
class Fusion:
    registers: int = 255
    smem: int = 227 * 1024
    extra_registers: int = 8
    extra_smem: int = 0
    recompute: bool = False
    convert: bool = False
    joint: bool = False
    multi_consumer: bool = False
    replay_top: int = 1

    def __post_init__(self):
        dimensions(registers=self.registers, smem=self.smem)
        nonnegative(extra_registers=self.extra_registers, extra_smem=self.extra_smem)
        if any(
            type(v) is not bool
            for v in (self.recompute, self.convert, self.joint, self.multi_consumer)
        ):
            raise ValueError("fusion options require booleans")
        dimensions(replay_top=self.replay_top)
        if self.multi_consumer or self.replay_top > 1:
            object.__setattr__(self, "joint", True)


@dataclass(frozen=True)
class Transactions:
    sector: int = 32
    offset: int = 0
    row_padding: int = 0
    l2_bytes: int = 0
    l2_gbs: float | None = None
    warm_weights: bool = False
    state: str = "phase"
    namespace: str = "model"
    initial: tuple = ()
    write_back: bool = False
    history_page_bytes: int = 0
    sets: int = 1
    ways: int | None = None

    def __post_init__(self):
        from ifsim.hardware.cache_state import Line

        dimensions(sector=self.sector, sets=self.sets)
        if self.ways is not None:
            dimensions(ways=self.ways)
        if (self.sets > 1 or self.ways) and (
            self.state == "phase" or self.l2_bytes % self.sets
        ):
            raise ValueError("cache sets need state and divisible capacity")
        if type(self.history_page_bytes) is not int or self.history_page_bytes < 0:
            raise ValueError("history_page_bytes must be nonnegative")
        if self.state not in ("phase", "cold", "steady", "snapshot"):
            raise ValueError("unknown cache initial state")
        if (
            not isinstance(self.namespace, str)
            or not self.namespace
            or type(self.write_back) is not bool
        ):
            raise ValueError("invalid cache namespace or write policy")
        if self.state != "phase" and (not self.l2_bytes or self.warm_weights):
            raise ValueError(
                "committed cache requires capacity and replaces warm_weights"
            )
        if self.state == "phase" and self.write_back:
            raise ValueError("write-back requires committed cache")
        if self.initial and self.state != "snapshot":
            raise ValueError("initial L2 entries require snapshot mode")
        object.__setattr__(
            self,
            "initial",
            tuple(Line(**v) if isinstance(v, dict) else v for v in self.initial),
        )
        if not all(isinstance(v, Line) for v in self.initial):
            raise ValueError("invalid snapshot entry")
        for n in (self.offset, self.row_padding, self.l2_bytes):
            if type(n) is not int or n < 0:
                raise ValueError("invalid transaction geometry")
        if self.l2_gbs is not None:
            from ifsim.hardware.core import positive

            positive(l2_gbs=self.l2_gbs)
        if (
            type(self.warm_weights) is not bool
            or self.warm_weights
            and not self.l2_bytes
        ):
            raise ValueError("cyclic weights require nonzero L2 capacity")


@dataclass(frozen=True)
class Buffering:
    tile_k: int | None = None
    buffers: int | None = None
    issue_gops: float | None = None
    latency_us: float = 0
    bank_conflict: int = 1
    smem_bytes: int | None = None
    loader_fraction: float | None = None
    staged: bool = False
    queue_depth: int | None = None
    conversion_gops: float | None = None
    vector_gops: float | None = None
    sfu_gops: float | None = None
    tail: str = "actual"
    keep_steps: bool = False

    def __post_init__(self):
        from ifsim.hardware.core import positive

        dimensions(bank_conflict=self.bank_conflict)
        if (
            self.tail not in ("actual", "equal")
            or type(self.staged) is not bool
            or type(self.keep_steps) is not bool
        ):
            raise ValueError("invalid inner pipeline options")
        for rate in (self.conversion_gops, self.vector_gops, self.sfu_gops):
            if rate is not None:
                positive(gops=rate)
        if (
            self.queue_depth
            or self.keep_steps
            or self.tail != "actual"
            or any(
                x is not None
                for x in (self.conversion_gops, self.vector_gops, self.sfu_gops)
            )
        ):
            object.__setattr__(self, "staged", True)
        for k in ("buffers", "tile_k", "smem_bytes", "queue_depth"):
            v = getattr(self, k)
            if v is not None:
                dimensions(**{k: v})
        nonnegative(latency_us=self.latency_us)
        if self.issue_gops is not None:
            positive(issue_gops=self.issue_gops)
        if self.loader_fraction is not None and not 0 < self.loader_fraction < 1:
            raise ValueError("loader_fraction must be in (0,1)")


@dataclass(frozen=True)
class EventSchedule:
    streams: int = 4
    hbm_reserved: float = 0
    compute_reserved: float = 0

    def __post_init__(self):
        dimensions(streams=self.streams)
        for v in (self.hbm_reserved, self.compute_reserved):
            nonnegative(reserved=v)
            if v >= 1:
                raise ValueError("reserved fraction must be below one")


@dataclass(frozen=True)
class Network:
    algorithm: str = "auto"
    startup_us: float = 0
    link_reserved: float = 0
    nic_reserved: float = 0
    dma_share: float | None = 0.5
    store_forward: bool = False
    links: tuple = ()
    paths: tuple = ()

    def __post_init__(self):
        from ifsim.distributed.paths import configure

        configure(self)
        if self.algorithm not in ("auto", "ring", "tree", "hierarchical"):
            raise ValueError("unknown all-reduce algorithm")
        if self.dma_share is not None:
            nonnegative(dma_share=self.dma_share)
            if not 0 < self.dma_share < 1:
                raise ValueError("dma_share must be between zero and one")
        nonnegative(
            startup_us=self.startup_us,
            link_reserved=self.link_reserved,
            nic_reserved=self.nic_reserved,
        )
        if (
            max(self.link_reserved, self.nic_reserved) >= 1
            or type(self.store_forward) is not bool
        ):
            raise ValueError("invalid network assumptions")


@dataclass(frozen=True)
class Allocation:
    bytes: int
    start: float
    end: float
    storage: str | None = None
    stage: int | None = None
    page: int | None = None
    delay_ms: float = 0
    cancel_ms: float | None = None

    def __post_init__(self):
        dimensions(size=self.bytes)
        if self.page is not None:
            dimensions(page=self.page)
        nonnegative(start=self.start, end=self.end, delay_ms=self.delay_ms)
        if self.cancel_ms is not None:
            nonnegative(cancel_ms=self.cancel_ms)
            object.__setattr__(self, "end", min(self.end, self.cancel_ms))
        if (
            self.end <= self.start
            or self.storage is not None
            and (not isinstance(self.storage, str) or not self.storage)
        ):
            raise ValueError("invalid arena lifetime or storage")
        if self.stage is not None and (type(self.stage) is not int or self.stage < 0):
            raise ValueError("invalid stage index")


@dataclass(frozen=True)
class Arena:
    page: int = 256
    capacity_bytes: int | None = None
    allocations: tuple = ()
    mode: str = "legacy"
    release_us: float = 0.0
    leases: tuple = ()
    retire_us: float = 0.0

    def __post_init__(self):
        dimensions(page=self.page)
        if self.capacity_bytes is not None:
            dimensions(capacity_bytes=self.capacity_bytes)
        blocks = tuple(
            a if isinstance(a, Allocation) else Allocation(**a)
            for a in self.allocations
        )
        object.__setattr__(self, "allocations", blocks)
        if self.mode not in ("legacy", "reserved", "simultaneous"):
            raise ValueError("invalid arena mode")
        nonnegative(release_us=self.release_us)
        nonnegative(retire_us=self.retire_us)
        if self.mode == "legacy" and (self.release_us or self.leases or self.retire_us):
            raise ValueError("asynchronous leases require lifecycle mode")
        leases = tuple(
            v if isinstance(v, Allocation) else Allocation(**v) for v in self.leases
        )
        object.__setattr__(self, "leases", leases)


@dataclass(frozen=True)
class Host:
    workers: int = 1
    output_workers: int = 1
    tokenize_us: float = 0
    schedule_us: float = 0
    sample_us: float = 0
    feedback: str = "async"
    top_k: int = 1
    top_p: float = 1.0
    temperature: bool = False
    penalties: bool = False
    stream_tokens: int = 1
    max_pending_tokens: int | None = None
    cancel_after_ms: float | None = None
    detokenize_us: float = 0
    inbound_ms: float = 0
    outbound_ms: float = 0
    bytes_per_token: float = 0
    mbps: float | None = None

    def __post_init__(self):
        from ifsim.hardware.core import positive

        dimensions(
            workers=self.workers,
            output_workers=self.output_workers,
            top_k=self.top_k,
            stream_tokens=self.stream_tokens,
        )
        positive(top_p=self.top_p)
        if (
            self.feedback not in ("sync", "async")
            or self.top_p > 1
            or any(type(x) is not bool for x in (self.temperature, self.penalties))
        ):
            raise ValueError("invalid token feedback configuration")
        if self.feedback == "async" and (
            self.top_k != 1 or self.top_p != 1 or self.temperature or self.penalties
        ):
            raise ValueError("GPU selection requires sync feedback")
        if self.max_pending_tokens is not None:
            dimensions(pending=self.max_pending_tokens)
            if self.max_pending_tokens < self.stream_tokens:
                raise ValueError("buffer smaller than one packet")
        if self.cancel_after_ms is not None:
            positive(cancel_after_ms=self.cancel_after_ms)
        for name in (
            "tokenize_us",
            "schedule_us",
            "sample_us",
            "detokenize_us",
            "inbound_ms",
            "outbound_ms",
            "bytes_per_token",
        ):
            nonnegative(**{name: getattr(self, name)})
        if self.mbps is not None:
            positive(mbps=self.mbps)
        elif self.bytes_per_token:
            raise ValueError("bytes_per_token requires mbps")

    @property
    def output_ms(self):
        return (
            self.detokenize_us + (self.sample_us if self.feedback == "async" else 0.0)
        ) / 1000

    @property
    def flow_control(self):
        return bool(self.max_pending_tokens or self.cancel_after_ms)

    @property
    def wire(self):
        return (
            8 * self.bytes_per_token / (1000 * self.mbps) if self.bytes_per_token else 0
        )


@dataclass(frozen=True)
class Elastic:
    microbatch_size: int | None = None
    timeout_ms: float | None = None

    def __post_init__(self):
        from ifsim.hardware.core import positive

        if self.microbatch_size is not None:
            dimensions(microbatch_size=self.microbatch_size)
        if self.timeout_ms is not None:
            positive(timeout_ms=self.timeout_ms)


@dataclass(frozen=True)
class Prefix:
    tokens: int
    pages: int
    common_tokens: int = 0
    variants: int = 1
    sharing: bool = False
    routing: bool = True
    reuse_fraction: float = 1.0

    def __post_init__(self):
        if (
            type(self.reuse_fraction) not in (float, int)
            or not 0 <= self.reuse_fraction <= 1
        ):
            raise ValueError("prefix reuse fraction outside [0,1]")
        dimensions(tokens=self.tokens, pages=self.pages, variants=self.variants)
        if (
            type(self.common_tokens) is not int
            or not 0 <= self.common_tokens <= self.tokens
        ):
            raise ValueError("invalid common prefix")
        if type(self.sharing) is not bool or type(self.routing) is not bool:
            raise ValueError("sharing and routing must be booleans")


@dataclass(frozen=True)
class Access:
    page_map: tuple = ()
    accumulator_splits: int = 1
    accumulator_bytes: int = 4
    selected_positions: tuple = ()
    rank_pages: bool = False

    def __post_init__(self):
        dimensions(
            splits=self.accumulator_splits, accumulator_bytes=self.accumulator_bytes
        )
        positions = tuple(self.selected_positions)
        if any(type(x) is not int or x < 0 for x in positions) or list(
            positions
        ) != sorted(set(positions)):
            raise ValueError(
                "selected_positions needs sorted distinct absolute positions"
            )
        if type(self.rank_pages) is not bool:
            raise ValueError("rank_pages must be boolean")
        object.__setattr__(self, "selected_positions", positions)
        pages = tuple(self.page_map)
        if any(type(v) is not int or v < 0 for v in pages) or len(set(pages)) != len(
            pages
        ):
            raise ValueError("page_map must contain distinct nonnegative integers")
        object.__setattr__(self, "page_map", pages)


@dataclass(frozen=True)
class Operators:
    solve_gops: float | None = None
    sfu_gops: float | None = None
    reduction_ns: float = 0.0
    barrier_ns: float = 0.0
    dependency_ns: float = 0.0
    hybrid: bool = False

    def __post_init__(self):
        from ifsim.hardware.core import positive

        for rate in (self.solve_gops, self.sfu_gops):
            if rate is not None:
                positive(gops=rate)
        if type(self.hybrid) is not bool:
            raise ValueError("hybrid must be boolean")
        nonnegative(
            reduction_ns=self.reduction_ns,
            barrier_ns=self.barrier_ns,
            dependency_ns=self.dependency_ns,
        )


@dataclass(frozen=True)
class Ledger:
    mode: str = "shadow"
    launch_us: float = 0.0
    allocate_us: float = 0.0

    def __post_init__(self):
        if self.mode not in ("shadow", "charge"):
            raise ValueError("ledger mode must be shadow or charge")
        nonnegative(launch_us=self.launch_us, allocate_us=self.allocate_us)


@dataclass(frozen=True)
class TensorGraph:
    alignment: int = 256
    separate_metadata: bool = True

    def __post_init__(self):
        dimensions(alignment=self.alignment)
        if type(self.separate_metadata) is not bool:
            raise ValueError("separate_metadata requires a boolean")


@dataclass(frozen=True)
class Integration:
    auto: bool = True
    required: tuple = ()
    kernel_us: float = 0
    trace: bool = False
    prefix: object = None
    elastic: object = None
    host: object = None
    arena: object = None
    network: object = None
    events: object = None
    buffering: object = None
    transactions: object = None
    fusion: object = None
    tensors: object = None
    ledger: object = None
    operators: object = None
    access: object = None
    routing: object = None
    timeline: object = None
    inputs: object = None
    snapshots: object = None
    control: object = None
    contract: object = None
    strict_uncovered: bool = False
    sensitivity: object = None

    def __post_init__(self):
        # A later candidate/traffic patch can activate an automatic dependency.
        # Preserve explicit opt-outs without freezing a dormant section as off.
        object.__setattr__(
            self,
            "_explicit_off",
            frozenset(k for k, v in vars(self).items() if v is False),
        )
        if type(self.auto) is not bool or type(self.trace) is not bool:
            raise ValueError("auto and trace must be booleans")
        if type(self.strict_uncovered) is not bool:
            raise ValueError("strict_uncovered must be boolean")
        if self.sensitivity not in (None, False) and not isinstance(self.sensitivity, dict):
            raise ValueError("sensitivity requires a mapping")
            raise ValueError("auto and trace must be booleans")
        from .pricing import names

        object.__setattr__(self, "required", names(self.required))
        nonnegative(kernel_us=self.kernel_us)
        from ifsim.model.inputs import Inputs
        from ifsim.serving.snapshots import Snapshots
        from ifsim.serving.review import Control

        section(self, "control", Control, False)
        section(self, "snapshots", Snapshots, False)
        section(self, "inputs", Inputs, False)
        section(self, "prefix", Prefix, False)
        section(self, "host", Host, False)
        section(
            self, "elastic", Elastic, self.auto or bool(self.prefix) or bool(self.host)
        )
        if self.prefix and not self.elastic:
            raise ValueError("dynamic prefix requires elastic streaming")
        section(self, "arena", Arena, self.auto)
        section(self, "network", Network, self.auto)
        section(self, "events", EventSchedule, self.auto)
        section(self, "buffering", Buffering, self.auto)
        section(self, "transactions", Transactions, self.auto)
        section(self, "fusion", Fusion, self.auto)
        lifecycle = self.arena and self.arena.mode != "legacy"
        section(self, "tensors", TensorGraph, bool(lifecycle))
        if lifecycle and not self.tensors:
            raise ValueError("lifecycle requires tensor lifetimes")
        from ifsim.execution_engine.clock import Timeline

        section(
            self,
            "timeline",
            Timeline,
            bool(
                lifecycle
                or self.network
                and self.network.paths
                or self.host
                and self.host.flow_control
            ),
        )
        if self.host and self.host.flow_control and not self.timeline:
            raise ValueError("backpressure requires streaming timeline")
        if self.arena and self.arena.leases and not self.timeline:
            raise ValueError("leases require timeline")
        from ifsim.validation.contracts import Contract

        section(self, "contract", Contract, False)
        if self.contract:
            object.__setattr__(self, "trace", True)
            if not self.arena or self.ledger is False:
                raise ValueError("contract requires arena and event ledger")
        section(self, "ledger", Ledger, bool(self.timeline or self.contract))
        section(self, "operators", Operators, False)
        from ifsim.operators.routing import Routing

        section(self, "routing", Routing, False)
        section(self, "access", Access, False)
        if self.access and not self.transactions:
            raise ValueError("access requires transactions")
        if self.ledger and (self.ledger.launch_us and self.kernel_us):
            raise ValueError("choose kernel_us or ledger.launch_us")
        if self.ledger and self.ledger.allocate_us and not self.tensors:
            raise ValueError("allocation events require tensors")

    def describe(self):
        return asdict(self)


def parse(value):
    if value is False or value is None:
        return None
    if value is True:
        return Integration()
    if isinstance(value, Integration):
        return value
    if not isinstance(value, dict):
        raise ValueError("integrated requires a boolean or mapping")
    try:
        return Integration(**value)
    except TypeError as exc:
        raise ValueError(f"invalid integrated settings: {exc}") from exc


_policy = ContextVar("ifsim_integrated", default=None)
current = _policy.get


def scoped(fn, *, predict=False):
    @wraps(fn)
    def call(*args, **kw):
        from .pricing import observe, origin

        marker = provenance = None
        if "integrated" in kw:
            value = kw.pop("integrated")
            marker = _policy.set(parse(value))
            provenance = origin.set(
                "explicit" if value is not None else "explicit_none"
            )
        try:
            if predict:
                if "billing" in kw:
                    from .billing import measure

                    cfg = kw.pop("billing")
                    return measure(
                        lambda: observe(fn, args, kw, current(), origin.get()), kw, cfg
                    )
                return observe(fn, args, kw, current(), origin.get())
            return fn(*args, **kw)
        finally:
            if marker is not None:
                _policy.reset(marker)
                origin.reset(provenance)

    return call
