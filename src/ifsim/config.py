"""Deployment inputs. All shapes describe the unsharded model."""
import json
from dataclasses import dataclass
from pathlib import Path

from .hardware.core import dimensions, Hardware, positive
from .hardware.device import DEVICES, WIDTH, Device, SCALAR_DEFAULTS, SYSTEMS, ALIASES


from .model.schema import Model
Model.__module__ = __name__

from .distributed.plan import Plan
Plan.__module__=__name__

# Keep legacy public annotations and pickle references stable.
Device.__module__ = __name__
