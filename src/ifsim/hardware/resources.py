"""Single deployment resource contract. Rates are SI and capacities are bytes."""

from dataclasses import dataclass
from .device import Device


@dataclass(frozen=True)
class Resources:
    device: Device
    profile: object = None
    scenario: object = None

    @classmethod
    def resolve(cls, device, mode="ideal", profile=None, scenario=None):
        from .execution import resolve_execution

        return cls(device, *resolve_execution(device, mode, profile, scenario))

    @property
    def capacity(self):
        return self.device.gib * 2**30

    def compute(self, precision="bf16"):
        return self.device.hardware(precision)

    def estimate(self, work, precision="bf16", **options):
        if self.profile is None:
            cost = work.on(self.compute(precision))
            return dict(
                us=cost.us,
                dominant=cost.bottleneck,
                hbm_bytes=work.hbm_bytes,
                resource_us=dict(
                    compute=cost.compute_s * 1e6,
                    hbm=cost.memory_s * 1e6,
                    link=cost.link_s * 1e6,
                ),
            )
        from .execution import kernel_cost

        return kernel_cost(
            work, self.compute(precision), self.profile, self.scenario, **options
        )
