"""Deployment inputs. All shapes describe the unsharded model."""
import json
from dataclasses import dataclass
from pathlib import Path

from .hardware.core import dimensions, Hardware, positive
from .hardware.device import DEVICES, WIDTH, Device, SCALAR_DEFAULTS, SYSTEMS, ALIASES


from .model.schema import Model
Model.__module__ = __name__

@dataclass(frozen=True)
class Plan:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    batch: int = 1
    cp: int = 1
    pcp: int = 1
    dcp: int = 1

    @property
    def prefill_ranks(self):
        return self.cp*self.pcp

    @property
    def kv_ranks(self):
        return self.cp*self.dcp

    @property
    def context_parallel(self):
        return self.prefill_ranks > 1 or self.dcp > 1

    def __post_init__(self):
        dimensions(**vars(self))

    @property
    def cards(self):
        return self.tp*self.pp*self.dp*self.ep*self.prefill_ranks

    @property
    def requests(self):
        return self.batch*self.dp*self.ep


# Keep legacy public annotations and pickle references stable.
Device.__module__ = __name__
