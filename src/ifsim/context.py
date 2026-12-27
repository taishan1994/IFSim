"""Compatibility path for ifsim.distributed.context."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.distributed.context")
