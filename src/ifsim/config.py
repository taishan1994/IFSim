"""Deployment inputs. All shapes describe the unsharded model."""

from .hardware.core import dimensions, Hardware, positive
from .hardware.device import DEVICES, WIDTH, Device, SCALAR_DEFAULTS, SYSTEMS, ALIASES


from .model.schema import Model

Model.__module__ = __name__

from .distributed.plan import Plan

Plan.__module__ = __name__

# Keep legacy public annotations and pickle references stable.
Device.__module__ = __name__

__all__ = [
    "Hardware",
    "Device",
    "Model",
    "Plan",
    "positive",
    "dimensions",
    "DEVICES",
    "WIDTH",
    "SCALAR_DEFAULTS",
    "SYSTEMS",
    "ALIASES",
]
