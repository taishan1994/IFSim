"""SI units throughout: operations, bytes and seconds."""
from dataclasses import dataclass
from math import isfinite


def dimensions(**values):
    for name, value in values.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def positive(**values):
    for name, value in values.items():
        if isinstance(value, bool) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class Hardware:
    tensor: float
    hbm: float
    link: float
    scalar: float

    def __post_init__(self):
        positive(**vars(self))


H100 = Hardware(tensor=989e12, hbm=3.35e12, link=450e9, scalar=67e12)


@dataclass(frozen=True)
class Estimate:
    flops: float
    hbm_bytes: float
    link_bytes: float
    compute_s: float
    memory_s: float
    link_s: float
    seconds: float

    @property
    def us(self):
        return self.seconds * 1e6

    @property
    def bottleneck(self):
        if not self.seconds:
            return "idle"
        times = dict(compute=self.compute_s, memory=self.memory_s, link=self.link_s)
        return max(times, key=times.get)


@dataclass(frozen=True)
class Work:
    flops: float = 0
    hbm_bytes: float = 0
    link_bytes: float = 0
    scalar: bool = False

    def __post_init__(self):
        for value in (self.flops, self.hbm_bytes, self.link_bytes):
            if not isfinite(value) or value < 0:
                raise ValueError("work must be finite and non-negative")

    def on(self, hw: Hardware) -> Estimate:
        c = self.flops / (hw.scalar if self.scalar else hw.tensor)
        m = self.hbm_bytes / hw.hbm
        l = self.link_bytes / hw.link
        return Estimate(self.flops, self.hbm_bytes, self.link_bytes, c, m, l, max(c, m, l))


def serial_seconds(hw: Hardware, *ops: Work) -> float:
    """Sum leaf rooflines, preserving different bottlenecks."""
    return sum(op.on(hw).seconds for op in ops)
