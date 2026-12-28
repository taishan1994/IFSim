"""Analytical runtime factors for occupancy, clocks and power states."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RuntimeFactor:
    occupancy: float = 1.0
    clock: float = 1.0
    hbm: float = 1.0
    scalar: float = 1.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if (
                type(value) not in (int, float)
                or not isfinite(value)
                or value <= 0
                or value > 1
            ):
                raise ValueError(f"{name} factor must be in (0,1]")

    def rates(self):
        return dict(
            tensor=self.occupancy * self.clock,
            scalar=self.scalar * self.clock,
            hbm=self.hbm * self.clock,
        )


def summarize(resources, factor=None):
    f = factor if isinstance(factor, RuntimeFactor) else RuntimeFactor()
    device = getattr(resources, "device", resources)
    return dict(
        device=getattr(device, "name", None),
        factors=vars(f).copy(),
        rates=f.rates(),
        source="theoretical",
    )
