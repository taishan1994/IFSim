"""Compatibility path for ifsim.planner.engine."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.planner.engine")
