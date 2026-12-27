"""One isolated pricing policy for a complete prediction or candidate search.

The wrapper consumes the optional keyword before the legacy signature is bound.
Only immutable assumptions cross nested calls. Every phase owns its own clock.
"""

from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
from math import isfinite


def nonnegative(**values):
    for name, value in values.items():
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class Integration:
    auto: bool = True
    kernel_us: float = 0
    trace: bool = False

    def __post_init__(self):
        if type(self.auto) is not bool or type(self.trace) is not bool:
            raise ValueError("auto and trace must be booleans")
        nonnegative(kernel_us=self.kernel_us)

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
