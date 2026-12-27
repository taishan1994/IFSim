"""Compatibility path for ifsim.planner.frontier."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.planner.frontier")
