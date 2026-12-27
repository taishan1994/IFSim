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

    def __post_init__(self):
        dimensions(registers=self.registers, smem=self.smem)
        nonnegative(extra_registers=self.extra_registers, extra_smem=self.extra_smem)
        if any(type(v) is not bool for v in (self.recompute, self.convert)):
            raise ValueError("recompute and convert require booleans")


@dataclass(frozen=True)
class Transactions:
    sector: int = 32
    offset: int = 0
    row_padding: int = 0
    l2_bytes: int = 0
    l2_gbs: float | None = None
    warm_weights: bool = False

    def __post_init__(self):
        dimensions(sector=self.sector)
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
class Integration:
    auto: bool = True
    kernel_us: float = 0
    trace: bool = False
    transactions: object = None
    fusion: object = None

    def __post_init__(self):
        if type(self.auto) is not bool or type(self.trace) is not bool:
            raise ValueError("auto and trace must be booleans")
        nonnegative(kernel_us=self.kernel_us)
        section(self, "transactions", Transactions, self.auto)
        section(self, "fusion", Fusion, self.auto)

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


def scoped(fn):
    @wraps(fn)
    def call(*args, **kw):
        if "integrated" not in kw:
            return fn(*args, **kw)
        marker = _policy.set(parse(kw.pop("integrated")))
        try:
            return fn(*args, **kw)
        finally:
            _policy.reset(marker)

    return call
