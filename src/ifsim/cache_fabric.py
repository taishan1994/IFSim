"""Compatibility path for ifsim.distributed.cache_fabric."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.distributed.cache_fabric")
