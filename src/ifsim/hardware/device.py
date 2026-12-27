"""GPU inventory and precision-specific peak rates."""
from dataclasses import dataclass
from .core import Hardware, positive
from ifsim.hardware.systems import ALIASES, SYSTEMS


class UnsupportedPrecision(ValueError):
    """Known compute format missing from a device's theoretical peak table."""


@dataclass(frozen=True)
class Device:
    gib: float
    bf16: float
    bandwidth: float
    link: float
    scalar: float
    fp8: float | None = None
    fp4: float | None = None
    int8: float | None = None
    int4: float | None = None
    conversion: float | None = None

    def __post_init__(self):
        positive(gib=self.gib, bf16=self.bf16, bandwidth=self.bandwidth,
                 link=self.link, scalar=self.scalar)
        for name in ("fp8", "fp4", "int8", "int4", "conversion"):
            if getattr(self, name) is not None:
                positive(**{name: getattr(self, name)})

    def hardware(self, dtype="bf16"):
        rates = {"bf16": self.bf16, "fp16": self.bf16, "fp8": self.fp8,
                 "int4": self.bf16, "int8": self.bf16, "nvfp4": self.fp4,
                 "int8_native": self.int8, "int4_native": self.int4}
        if dtype in rates and rates[dtype] is None:
            raise UnsupportedPrecision(f"Unsupported compute precision: {dtype}")
        if not rates.get(dtype):
            raise ValueError(f"Unsupported compute precision: {dtype}")
        return Hardware(rates[dtype]*1e12, self.bandwidth*1e9,
                        self.link*1e9, self.scalar*1e12,
                        self.conversion*1e12 if self.conversion else None)


# Explicit scalar assumptions where AISim has no fp32_flops. These are not TC rates.
SCALAR_DEFAULTS = {"a100_sxm": 19.5, "a100_pcie": 19.5, "a30": 10.3,
                   "h100_pcie": 51, "l4": 30.3, "l40s": 91.6, "b60": 12.28}
DEVICES = {
    name: Device(s.gib, s.bf16, s.bandwidth, s.link, s.scalar or SCALAR_DEFAULTS[name],
                 None if name == "b60" else s.fp8, s.fp4,
                 4500 if name == "b200_sxm" else None)
    for name, s in SYSTEMS.items()
}
DEVICES.update({alias: DEVICES[name] for alias, name in ALIASES.items()})
WIDTH = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5, "nvfp4": 0.5}
